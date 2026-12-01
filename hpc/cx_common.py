"""Shared pieces for the complementary-experts study (hpc/cx_*.py).

Thesis aim: GAIN accuracy over the best fixed classifier (ResNet101) while cutting A40 latency and energy, by using
model strengths that are predictable from the input (not image difficulty, not 2-model cascades).

Four designs:
  (1) moe       shared MobileNetV3-Large trunk (runs once) + K branches (its last stages + head), gate on the trunk's
                pooled features, trained jointly (Gumbel-softmax straight-through, load balance). Each image goes to
                exactly one branch: output averaging cannot explain a gain.
  (2) groups    the same trunk/branch model, branch k trained on a class group (groups from the R101 / MNv3-L soft
                confusion on development data); the gate learns to predict the group.
  (3) featroute MNv3-L runs anyway; a head on its intermediate features picks which second bank model to fuse with
                it for the batch (or none).
  (4) fusion    input-dependent log-linear fusion of 2-3 cheap bank models (per-image weights from a small MLP).

Data roles (split_seed42.json): classifier_train 40k (classifier/system training), classifier_validation 5k
(checkpoint selection, as for the bank) + router_train 3k = development 8k (fits heads), router_calibration 2k (locks),
official test 10k (seen before: follow-up comparison, opened only after a lock).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

NAMES = ["resnet18", "resnet34", "resnet50", "resnet101", "mobilenetv3_small", "mobilenetv3_large",
         "efficientnet_b0", "shufflenetv2_x1_0"]
SHORT = ["R18", "R34", "R50", "R101", "MNv3-S", "MNv3-L", "EffB0", "Shuf"]
REF = NAMES.index("resnet101")
ANCHOR = NAMES.index("mobilenetv3_large")
DEV_ROLES = ("classifier_validation", "router_train")
CAL_ROLE = "router_calibration"
ROLE_CODES = {"classifier_validation": 0, "router_train": 1, "router_calibration": 2, "test": 3}
BATCHES = (8, 16, 32, 64, 128)
OBJECTIVES = {"latency": "latency_ms", "energy": "energy_mj"}
BUDGET_PP = 1.0
SIZE = 128
MAX_BATCH = 128
ANCHOR_KEEP = (2, 4)          # MNv3-L blocks whose pooled outputs are saved (40 and 112 channels) + pre-logits 1280


def require(cond, msg):
    if not cond:
        raise SystemExit(f"ERROR: {msg}")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    """Atomic JSON write (BeeGFS can fail mid-write)."""
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=1, default=_np_default))
    os.replace(tmp, path)


def _np_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def log(**row):
    print(json.dumps(dict(t=time.strftime("%H:%M:%S"), **row), default=_np_default), flush=True)


def save_npz(path, **arrays):
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


# ------------------------------------------------------------------ data

def load_split(base):
    return json.loads((Path(base) / "split_seed42.json").read_text())


def role_images(base, data, roles):
    """Raw uint8 CIFAR-100 train images (n,32,32,3), labels, role codes, indices for the given split roles."""
    from torchvision.datasets import CIFAR100
    from hpc.clean_protocol import validate_split
    split = load_split(base)
    ds = CIFAR100(str(data), train=True, download=False)
    validate_split(split, ds.targets)
    idx = np.concatenate([np.asarray(split["indices"][r], np.int64) for r in roles])
    role = np.concatenate([np.full(len(split["indices"][r]), ROLE_CODES.get(r, 9), np.int8) for r in roles])
    return np.ascontiguousarray(ds.data[idx]), np.asarray(ds.targets, np.int64)[idx], role, idx


def test_images(data):
    from torchvision.datasets import CIFAR100
    ds = CIFAR100(str(data), train=False, download=False)
    require(len(ds) == 10000, "Expected the official 10k CIFAR-100 test set")
    return np.ascontiguousarray(ds.data), np.asarray(ds.targets, np.int64)


def normalization():
    from hpc.scratch_recipes import make_plan
    plan = make_plan()
    return plan["normalization_mean"], plan["normalization_std"]


class Prep:
    """GPU preprocessing identical to the timed A40 pipeline: uint8 NHWC 32px -> bilinear (half-pixel) 128px,
    rounded to uint8 levels (mirrors PIL Resize), normalized FP32 NCHW. prep32: the router/gate input."""

    def __init__(self, device="cuda"):
        import torch
        mean, std = normalization()
        self.t = torch
        self.mu = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.sd = torch.tensor(std, device=device).view(1, 3, 1, 1)

    def p128(self, raw):
        import torch.nn.functional as F
        y = F.interpolate(raw.permute(0, 3, 1, 2).float(), size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        return (y.round_().clamp_(0, 255).div_(255) - self.mu) / self.sd

    def p32(self, raw):
        return (raw.permute(0, 3, 1, 2).float().div(255) - self.mu) / self.sd

    def augment(self, raw, gen=None):
        """Training augmentation on uint8 NHWC: zero-pad 4 + random 32px crop + horizontal flip (the bank recipe
        crops 128px with padding 16 after resizing, i.e. the same 1/8 shift)."""
        t = self.t
        n, dev = raw.shape[0], raw.device
        xp = t.nn.functional.pad(raw, (0, 0, 4, 4, 4, 4))                    # (n,40,40,3)
        dy = t.randint(0, 9, (n,), device=dev, generator=gen)
        dx = t.randint(0, 9, (n,), device=dev, generator=gen)
        ar = t.arange(32, device=dev)
        flip = t.rand(n, device=dev, generator=gen) < 0.5
        cols = t.where(flip[:, None], 31 - ar[None], ar[None]) + dx[:, None]
        rows = dy[:, None] + ar[None]
        return xp[t.arange(n, device=dev)[:, None, None], rows[:, :, None], cols[:, None, :]].contiguous()


# ------------------------------------------------------------------ verified bank checkpoints

def load_bank(base, names=None):
    """The eight 128px HPC checkpoints with the same verification as hpc/a40_engines.py (summary, hash, recipe,
    split, source hashes, best state). Returns ({name: model (eval, CPU)}, receipts)."""
    import torch
    from hpc.clean_protocol import file_hash, fingerprint
    from hpc.full_factorial_protocol import checked_plan
    from hpc.train_imagenet_comparison import CASES, SOURCE_PLAN, STUDY
    from model_pipeline.models import create_classifier
    base = Path(base)
    scratch = checked_plan(base / "scratch32_full_factorial_v1" / "plan.json")
    study = base / STUDY
    prepared = json.loads((study / "prepared.json").read_text())
    spec = prepared["spec"]
    require(scratch["sha256"] == spec["scratch_plan_sha256"] == SOURCE_PLAN, "Plan mismatch")
    require(file_hash(Path("model_pipeline/models.py")) == spec["source_hashes"]["model_pipeline/models.py"],
            "Model registry mismatch")
    require(load_split(base)["sha256"] == spec["split_sha256"], "Split differs from the training split")
    models, receipts = {}, []
    for cid in CASES:
        trial = scratch["trials"][cid]
        name = trial["architecture"]
        if names is not None and name not in names:
            continue
        d = study / f"case_{cid:04d}_{SIZE}px"
        summary = json.loads((d / "summary.json").read_text())
        recipe = summary["recipe"]
        require(summary["status"] == "complete" and summary["epochs_complete"] == 200 and recipe["trial"] == trial
                and recipe["image_size"] == SIZE and recipe["plan_sha256"] == fingerprint(prepared)
                and recipe["initial"] == prepared["weights"][str(cid)], f"Summary mismatch: {d}")
        path = d / "latest.pt"
        digest = file_hash(path)
        require(digest == summary["checkpoint_sha256"], f"Hash mismatch: {path}")
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            ck = torch.load(path, map_location="cpu", weights_only=True)
        require(ck["epoch"] == 200 and ck["recipe"] == recipe and ck["split_sha256"] == spec["split_sha256"]
                and ck["best_accuracy"] == summary["best_validation_accuracy"] and bool(ck["best_state"]),
                f"Best checkpoint mismatch: {path}")
        m = create_classifier(name, pretrained=False)
        m.load_state_dict(ck["best_state"], strict=True)
        del ck
        models[name] = m.eval()
        receipts.append(dict(case=cid, architecture=name, checkpoint=str(path), checkpoint_sha256=digest,
                             best_validation_accuracy=summary["best_validation_accuracy"]))
    require(names is None or set(names) == set(models), f"Missing bank models: {set(names or []) - set(models)}")
    return models, receipts


def load_initial(base, name):
    """The ImageNet-initialized weights the bank model `name` started from (initial_<case>.pt, 100-class head),
    hash- and state-checked against prepared.json as in hpc/train_imagenet_comparison.py."""
    import torch
    from hpc.clean_protocol import file_hash
    from hpc.full_factorial_protocol import checked_plan
    from hpc.train_full_factorial import state_fingerprint
    from hpc.train_imagenet_comparison import CASES, STUDY
    from model_pipeline.models import create_classifier
    base = Path(base)
    scratch = checked_plan(base / "scratch32_full_factorial_v1" / "plan.json")
    study = base / STUDY
    prepared = json.loads((study / "prepared.json").read_text())
    cid = next(c for c in CASES if scratch["trials"][c]["architecture"] == name)
    path = study / f"initial_{cid:04d}.pt"
    info = prepared["weights"][str(cid)]
    require(file_hash(path) == info["file_sha256"], f"Initial weight hash mismatch: {path}")
    m = create_classifier(name, pretrained=False)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    require(state_fingerprint(m.state_dict()) == info["state_sha256"], f"Initial state mismatch: {path}")
    return m.eval(), dict(case=cid, file=str(path), sha256=info["file_sha256"])


def mnv3_forward(m, x, keep=ANCHOR_KEEP):
    """timm MobileNetV3 forward that also returns pooled outputs of blocks `keep` and the 1280-d pre-logits."""
    y = m.bn1(m.conv_stem(x))
    pooled = []
    for i, b in enumerate(m.blocks):
        y = b(y)
        if i in keep:
            pooled.append(y.mean((2, 3)))
    pre = m.forward_head(y, pre_logits=True)
    return m.classifier(pre), pooled, pre


# ------------------------------------------------------------------ A40 stage A costs

def stage_a_costs(stage_a, batches=BATCHES):
    """{objective: {b: array(8)}} whole-batch latency (ms) and energy (mJ) of each bank model, TensorRT FP16,
    pipeline level (H2D + GPU resize + model + readback), from job 3 stage A (a40_engines_v1/costs_pipeline.json)."""
    rows = json.loads((Path(stage_a) / "costs_pipeline.json").read_text())["rows"]
    out = {o: {} for o in OBJECTIVES}
    for o, key in OBJECTIVES.items():
        for b in batches:
            row = {r["model"]: r[key] for r in rows if r["variant"] == "trt_fp16" and r["batch"] == b
                   and r.get(key) is not None}
            require(set(NAMES) <= set(row), f"Stage A has no trt_fp16 {o} cost for every model at B={b}")
            out[o][b] = np.array([row[n] for n in NAMES], float)
    return out


def write_md(path, lines):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, path)


def check_env():
    require(os.environ.get("SLURM_JOB_ID") or os.environ.get("CX_ALLOW_NO_SLURM") == "1",
            "Run on a Slurm allocation, not a login node (PC: set CX_ALLOW_NO_SLURM=1)")
    import torch
    require(torch.cuda.is_available(), "Needs a GPU allocation")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.cuda.get_device_name(0)


if __name__ == "__main__":
    sys.exit("library module")
