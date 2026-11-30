"""Job 4: confidence cascades on the A40, built from the bank's own outputs, locked on calibration.

The thesis design after job 3: decide AFTER a cheap bank model has run, not before. Families
(every pass paid, all eight TensorRT FP16 classifier engines from stage A resident):

  cascade        MobileNetV3-Large on the request; images with max softmax < t re-run on ResNet101
  batch-rerun    MobileNetV3-Large on the request; the whole request re-runs on ResNet101 when its
                 mean confidence is < t_B (one escalation model per request; B >= 8)
  greedy-r8      a CIFAR-native ResNet8 (84k params, trained on the 40k classifier_train images only)
                 runs first; the least-confident share f goes to ResNet101, the rest to MNv3-L
                 (B1: confidence threshold; B >= 8: the round(f*B) least confident of the request)
  two-threshold  MNv3-L first; conf < t_hard -> ResNet101; t_hard <= conf < t_mid -> a mid-cost model
                 M; plain: M answers; verify: M's answer is kept when it agrees with MNv3-L, otherwise
                 the image goes to ResNet101 (one ResNet101 call for hard + disagreements)
  jump-class     MNv3-L first; uncertain images (conf < t) jump to the cheapest bank model whose
                 per-class strength T[c, m] >= T[c, ResNet101], c = MNv3-L's predicted class.
                 T = accuracy of m on the DEVELOPMENT images MNv3-L was uncertain about and predicted
                 as c, shrunk toward m's overall uncertain-image accuracy (SHRINK pseudo-images).
                 Optional verify step as above
  fixed          each bank model alone (the fallback candidates)

Data roles (CIFAR-100 official train split, split_seed42.json):
  development  classifier_validation (5k) + router_train (3k): thresholds (confidence quantiles),
               class tables, the mid model M, batch-mean thresholds. Never accuracy-tuned on calibration.
  calibration  router_calibration (2k): picks one setting per family, batch size and objective from a
               small grid fixed in this file, with the measured A40 cost table. Rule: the cheapest
               setting whose calibration accuracy >= ResNet101's - BUDGET_PP ("budget"), and, as a
               second point, >= ResNet101's ("no-loss"); a fixed classifier is chosen (fallback) when
               it is cheaper than every eligible routed setting. Writes lock.json.
  heldout      the official 10k test set, once, only with a hash-checked lock. A follow-up comparison:
               this test set has been seen before.

A40 measurement (one request in flight unless stated; each request ends with its class IDs on the
host; latency = host wall time per request; energy = NVML total-energy counter of the UUID-matched GPU
over each window, whole GPU, per image):
  cost table   every engine on every sub-batch size 1..128 (gather from the request on the GPU,
               engine, argmax, readback, sync), dynamic profile vs padding to the next static profile;
               first-stage pipelines per B. Calibration only; feeds the lock.
  serving      fixed ResNet101, fixed MNv3-L, ResNet8 alone (router cost) and every locked policy.
  B8-B32 fixes for the cascade (same decisions, so same accuracy):
               pad          sub-batches padded to the next static profile when the cost table says it is cheaper
               two-stream   ResNet101 sub-batch of request i on a second CUDA stream, overlapping MNv3-L of
                            request i+1 (two requests in flight; latency = request start to its answer)
               pooled       escalated images are held across requests until POOL_SIZE are waiting (or
                            POOL_MAX_WAIT requests have passed); latency = request start to its last answer
Random control: the same number of images per answering model in each request (each stream for B1 and
batch-rerun), assigned at random; exact expectation. Its sub-batch sizes, so its cost, are identical.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from hpc.a40_serving import make_stream, require, sha256, summarize_times, write, log

BATCHES = (1, 8, 16, 32, 64, 128)
OBJECTIVES = ("latency", "energy")
REFERENCE = "resnet101"
FIRST = "mobilenetv3_large"
MAX_BATCH = 128
SIZE = 128
STATIC = (1, 8, 16, 32, 64, 128)
BUDGET_PP = 1.0
DEV_ROLES = ("classifier_validation", "router_train")
CAL_ROLE = "router_calibration"
SHRINK = 10.0
MID_CANDIDATES = ("resnet18", "resnet34", "resnet50", "efficientnet_b0", "shufflenetv2_x1_0", "mobilenetv3_small")
MID_REFERENCE = dict(hard=0.10, medium=0.20, verify=True)
GRID = {
    "cascade": [dict(share=s) for s in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)],
    "batch-rerun": [dict(share=s) for s in (0.10, 0.25, 0.50, 0.75)],
    "greedy-r8": [dict(share=s) for s in (0.25, 0.50, 0.75)],
    "two-threshold": [dict(hard=h, medium=m, verify=v) for h in (0.05, 0.10, 0.15) for m in (0.10, 0.20)
                      for v in (False, True)],
    "jump-class": [dict(keep=k, verify=v) for k in (0.60, 0.70, 0.75, 0.80) for v in (False, True)],
}
from hpc.router_suite import REMOVED_FAMILIES  # noqa: E402  (greedy-r8 and two-threshold: dropped from future runs)
FAMILIES = tuple(f for f in GRID if f not in REMOVED_FAMILIES) + ("fixed",)
POOL_SIZE = 32
POOL_MAX_WAIT = 16
R8_SEED = 42
R8_EPOCHS = 60


# ------------------------------------------------------------------ ResNet8 (CIFAR-native, 32 px)

def resnet8_model(classes=100):
    from torch import nn
    import torch.nn.functional as F

    class Block(nn.Module):
        def __init__(self, cin, cout, s):
            super().__init__()
            self.c1 = nn.Conv2d(cin, cout, 3, s, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
            self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
            self.sc = (nn.Sequential() if s == 1 and cin == cout else
                       nn.Sequential(nn.Conv2d(cin, cout, 1, s, bias=False), nn.BatchNorm2d(cout)))

        def forward(self, x):
            return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.sc(x))

    class CifarResNet8(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
            self.layers = nn.Sequential(Block(16, 16, 1), Block(16, 32, 2), Block(32, 64, 2))
            self.fc = nn.Linear(64, classes)

        def forward(self, x):
            return self.fc(F.adaptive_avg_pool2d(self.layers(self.stem(x)), 1).flatten(1))

    return CifarResNet8()


# ------------------------------------------------------------------ pure helpers (tested)

def threshold(conf, share):
    """Confidence cut-off: images with conf < t are `share` of `conf` (a label-free quantile)."""
    return float(np.quantile(np.asarray(conf, float), share))


def class_table(correct, pred_first, mask, shrink=SHRINK, classes=100):
    """T[c, m]: accuracy of model m on masked images the first model predicted as c, shrunk toward
    m's accuracy on all masked images with `shrink` pseudo-images. correct: m x n bool."""
    mask = np.asarray(mask, bool)
    p = np.asarray(pred_first)[mask]
    cm = np.asarray(correct, float)[:, mask]
    g = cm.mean(1)
    n_c = np.bincount(p, minlength=classes).astype(float)
    T = np.stack([(np.bincount(p, weights=cm[j], minlength=classes) + shrink * g[j]) / (n_c + shrink)
                  for j in range(cm.shape[0])], 1)
    return T, n_c


def table_choice(T, order, ref):
    """Per class: the first model in cost `order` whose strength >= the reference's."""
    return np.array([next(int(j) for j in order if T[c, j] >= T[c, ref] - 1e-12) for c in range(T.shape[0])])


def decide(pol, conf, conf8, pred, ref, first):
    """One request. conf/pred: first model's max softmax and class; conf8: ResNet8's max softmax.
    Returns (stage, groups, direct, verify): stage = model index (or "r8") that runs on the whole
    request, groups = {model: local indices} for stage-2 models other than ResNet101, direct = bool
    mask sent to ResNet101, verify = re-check the groups' answers against the first model's."""
    b = len(conf)
    fam = pol["family"]
    groups, direct = {}, np.zeros(b, bool)
    if fam == "fixed":
        return int(pol["model"]), groups, direct, False
    if fam == "greedy-r8":
        up = np.zeros(b, bool)
        if b == 1:
            up[:] = np.asarray(conf8) < pol["t"]
        else:
            k = int(round(pol["share"] * b))
            up[np.argsort(np.asarray(conf8), kind="stable")[:k]] = True
        if (~up).any():
            groups[first] = np.flatnonzero(~up)
        return "r8", groups, up, False
    conf = np.asarray(conf)
    verify = bool(pol.get("verify", False))
    if fam == "cascade":
        direct = conf < pol["t"]
    elif fam == "batch-rerun":
        direct[:] = conf.mean() < pol["t"]
    elif fam == "two-threshold":
        direct = conf < pol["t_hard"]
        med = ~direct & (conf < pol["t_mid"])
        if med.any():
            groups[int(pol["mid"])] = np.flatnonzero(med)
    elif fam == "jump-class":
        unc = conf < pol["t"]
        ch = np.asarray(pol["choice"])[np.asarray(pred)]
        direct = unc & (ch == ref)
        for m in np.unique(ch[unc]):
            if int(m) not in (first, ref):
                groups[int(m)] = np.flatnonzero(unc & (ch == m))
    else:
        raise ValueError(fam)
    return first, groups, direct, verify


def resolve(stage, groups, direct, verify, first_pred, group_preds, ref):
    """Final ResNet101 mask and the answering model of every image."""
    r = np.asarray(direct, bool).copy()
    label = np.full(len(r), -1 if stage == "r8" else stage)
    for m, idx in groups.items():
        label[idx] = m
        if verify:
            r[idx[np.asarray(group_preds[m]) != np.asarray(first_pred)[idx]]] = True
    label[r] = ref
    require((label >= 0).all(), "Every image needs an answering model")
    return r, label


def simulate(pol, bt, preds, conf, conf8, ref, first):
    """Offline run over a stream bt (nb x B). preds: m x n bank predictions. Returns per-request
    calls [(stage, [(model, n), ...], verify)] and the answering model of every image (nb x B)."""
    calls, labels = [], np.zeros(bt.shape, int)
    for k, ix in enumerate(bt):
        stage, groups, direct, verify = decide(pol, conf[ix], conf8[ix], preds[first, ix], ref, first)
        gp = {m: preds[m, ix[idx]] for m, idx in groups.items()}
        r, label = resolve(stage, groups, direct, verify, preds[first, ix], gp, ref)
        sub = [(m, len(idx)) for m, idx in groups.items()] + ([(ref, int(r.sum()))] if r.any() else [])
        calls.append((stage, sub, bool(verify and groups)))
        labels[k] = label
    return calls, labels


def accuracy_and_random(correct, bt, labels, across_stream):
    """Served accuracy, and the same-count random assignment (within each request, or across the
    stream when `across_stream`), exact expectation. correct: m x n bool."""
    m = correct.shape[0]
    cb = correct[:, bt]                                    # m x nb x B
    got = np.take_along_axis(cb, labels[None], 0)[0]       # nb x B
    if across_stream:
        share = np.bincount(labels.ravel(), minlength=m) / labels.size
        rand = np.tensordot(share, cb, 1)                  # nb x B
    else:
        cnt = np.stack([(labels == j).sum(1) for j in range(m)], 1) / labels.shape[1]   # nb x m
        rand = np.einsum("km,mkb->kb", cnt, cb)
    return got, rand


def request_cost(call, b, table, obj):
    """Predicted cost of one request from the measured cost table (ms or mJ for the whole request)."""
    stage, sub, verify = call
    k = 0 if obj == "latency" else 1
    c = table["first"][str(stage)][str(b)][k]
    for m, n in sub:
        c += table["sub"][str(m)][n][k]
    if verify:
        c += table["sync"][k]
    return c


def pad_size(n, sub_costs_dyn, sub_costs_pad):
    """Static profile to pad an n-image sub-batch to, or n itself (dynamic profile)."""
    up = next(s for s in STATIC if s >= n)
    return up if (up != n and sub_costs_pad < sub_costs_dyn) else n


def boot_ci(values, rng, n_boot=1000):
    """95% Poisson bootstrap of a mean over requests. values: per-request sums; weights by requests."""
    v = np.asarray(values, float)
    if v.ndim == 1:
        v = v[:, None]
    tot = v.sum(1)
    sims = []
    for _ in range(n_boot):
        w = rng.poisson(1.0, len(v))
        sims.append((w * tot).sum() / max((w * v.shape[1]).sum(), 1))
    return [float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5))]


def lock_choice(cands, ref_acc, obj, budget_pp):
    """cands: [dict(acc, cost={obj: per image}, policy)] (fixed models included). The cheapest with
    acc >= ref_acc - budget_pp; ties -> higher accuracy."""
    ok = [c for c in cands if c["acc"] >= ref_acc - budget_pp - 1e-9]
    return min(ok, key=lambda c: (c["cost"][obj], -c["acc"])) if ok else None


# ------------------------------------------------------------------ training (phase train)

def train_resnet8(args):
    import torch
    import torch.nn.functional as F
    from torchvision.datasets import CIFAR100
    from hpc.clean_protocol import validate_split
    from hpc.scratch_recipes import make_plan

    out = args.output / "resnet8"
    ck = out / f"resnet8-s{R8_SEED}.pt"
    if ck.exists():
        log(event="train_skip", checkpoint=str(ck)); return
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads((args.base / "split_seed42.json").read_text())
    ds = CIFAR100(args.data, train=True, download=False)  # never the test set
    validate_split(split, ds.targets)
    labels = np.asarray(ds.targets)
    tr = np.asarray(split["indices"]["classifier_train"])
    va = np.asarray(split["indices"]["classifier_validation"])
    plan = make_plan()
    dev = "cuda"
    mu = torch.tensor(plan["normalization_mean"], device=dev).view(1, 3, 1, 1)
    sd = torch.tensor(plan["normalization_std"], device=dev).view(1, 3, 1, 1)
    data = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()
    torch.manual_seed(R8_SEED); rng = np.random.default_rng(R8_SEED)
    net = resnet8_model().to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
    steps = R8_EPOCHS * (len(tr) // 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=steps, pct_start=0.15, anneal_strategy="cos")
    scaler = torch.amp.GradScaler()
    Xtr, Ytr = data[tr].to(dev), torch.as_tensor(labels[tr], device=dev)

    def prep(xb, aug):
        x = xb.float().div_(255)
        if aug:
            x = F.pad(x, (4, 4, 4, 4), mode="reflect")
            i, j = rng.integers(0, 9, 2)
            x = x[:, :, i:i + 32, j:j + 32]
            flip = torch.rand(len(x), device=dev) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
        return ((x - mu) / sd).contiguous(memory_format=torch.channels_last)

    t0 = time.time()
    for ep in range(R8_EPOCHS):
        net.train()
        for idx in torch.randperm(len(tr), device=dev).split(128):
            if len(idx) < 128:
                continue
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(net(prep(Xtr[idx], True)), Ytr[idx])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        if ep % 10 == 9:
            log(event="train", epoch=ep + 1, loss=float(loss), seconds=time.time() - t0)
    net.eval()
    with torch.inference_mode():
        pv = torch.cat([net(prep(data[va[s:s + 1000]].to(dev), False)).argmax(1).cpu() for s in range(0, len(va), 1000)])
    acc = float((pv.numpy() == labels[va]).mean())
    meta = dict(architecture="cifar_resnet8", params=sum(p.numel() for p in net.parameters()), seed=R8_SEED,
                epochs=R8_EPOCHS, train_role="classifier_train", images=len(tr),
                classifier_validation_accuracy=100 * acc,
                recipe="SGD nesterov 0.9, one-cycle peak 0.1 (15% warm-up, cosine), wd 5e-4, batch 128, reflect-pad-4 crop + flip, FP16 autocast, last epoch kept")
    tmp = ck.with_suffix(".tmp")
    torch.save(dict(state={k: v.float().cpu() for k, v in net.state_dict().items()}, meta=meta), tmp)
    tmp.replace(ck)
    write(out / "resnet8.json", dict(meta, checkpoint=str(ck), sha256=sha256(ck)))
    log(event="train_done", **meta)


# ------------------------------------------------------------------ GPU phases

def run(args):
    import torch
    import torch.nn.functional as F
    from torchvision.datasets import CIFAR100
    import tensorrt as trt
    import pynvml
    import inspect

    from hpc.a40_engines import match_device
    from hpc.clean_protocol import validate_split
    from hpc.scratch_recipes import make_plan

    heldout = args.phase == "heldout"
    require(os.environ.get("SLURM_JOB_ID"), "Run on a Slurm allocation, not a login node")
    require(torch.cuda.is_available(), "Needs the A40")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.cuda.get_device_name(0)
    require("A40" in gpu or args.allow_other_gpu, f"Expected an A40, got {gpu}")
    out = args.output / ("heldout" if heldout else "calibration")
    require(not out.exists(), f"{out} exists; each phase runs once")
    code_sha = sha256(Path(__file__))
    stage_a = args.stage_a
    engines_json = json.loads((stage_a / "engines.json").read_text())
    names = [m["model"] for m in engines_json["engines"]]
    require(len(names) == 8 and REFERENCE in names and FIRST in names, "Stage A must hold all eight engines")
    require(engines_json["device"]["name"] == gpu, "GPU model differs from stage A")
    ref, first = names.index(REFERENCE), names.index(FIRST)
    r8_ck = args.output / "resnet8" / f"resnet8-s{R8_SEED}.pt"
    require(r8_ck.exists(), f"ResNet8 checkpoint missing: {r8_ck} (run --phase train)")
    lock = None
    if heldout:
        lock = json.loads((args.output / "calibration" / "lock.json").read_text())
        require(lock.get("phase") == "calibration" and lock.get("test_evaluated") is False, "Not a calibration lock")
        for path, digest in lock["files"].items():
            require(sha256(path) == digest, f"Locked file changed: {path}")
        require(lock["code_sha256"] == code_sha, "hpc/a40_cascades.py changed since the lock")
    out.mkdir(parents=True)
    (out / "engines").mkdir()

    split = json.loads((args.base / "split_seed42.json").read_text())
    plan = make_plan()
    mean, std = plan["normalization_mean"], plan["normalization_std"]
    if heldout:
        ds = CIFAR100(args.data, train=False, download=False)
        require(len(ds) == 10000, "Expected the official 10k CIFAR-100 test set")
        images, labels = np.ascontiguousarray(ds.data), np.asarray(ds.targets, int)
        role = np.full(len(labels), 2)
    else:
        ds = CIFAR100(args.data, train=True, download=False)  # never the test set here
        validate_split(split, ds.targets)
        parts = [np.asarray(split["indices"][r]) for r in DEV_ROLES + (CAL_ROLE,)]
        img_index = np.concatenate(parts)
        role = np.concatenate([np.full(len(p), 0 if i < len(DEV_ROLES) else 1) for i, p in enumerate(parts)])
        images = np.ascontiguousarray(ds.data[img_index])
        labels = np.asarray(ds.targets, int)[img_index]
    n = len(labels)
    log(event="data", phase=args.phase, images=n, test=heldout)

    pynvml.nvmlInit()
    props = torch.cuda.get_device_properties(0)
    devices = [(i, pynvml.nvmlDeviceGetUUID(h), pynvml.nvmlDeviceGetPciInfo(h).busId)
               for i in range(pynvml.nvmlDeviceGetCount()) for h in [pynvml.nvmlDeviceGetHandleByIndex(i)]]
    nvml_index, method = match_device(devices, getattr(props, "uuid", None))
    handle = pynvml.nvmlDeviceGetHandleByIndex(nvml_index)
    energy = lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)

    logger = trt.Logger(trt.Logger.WARNING)
    stream = torch.cuda.Stream()
    stream2 = torch.cuda.Stream()
    ALLOC = getattr(trt, "ExecutionContextAllocationStrategy", None)
    if ALLOC is not None and not hasattr(ALLOC, "ON_PROFILE_CHANGE"):
        ALLOC = None

    class Engine:
        def __init__(self, blob, profiles, out_cols=100):
            self.runtime = trt.Runtime(logger)
            self.engine = self.runtime.deserialize_cuda_engine(blob)
            require(self.engine is not None, "Engine deserialization failed")
            io = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
            self.inp = next(x for x in io if self.engine.get_tensor_mode(x) == trt.TensorIOMode.INPUT)
            self.outp = next(x for x in io if self.engine.get_tensor_mode(x) == trt.TensorIOMode.OUTPUT)
            self.output = torch.empty((MAX_BATCH, out_cols), device="cuda", dtype=torch.float32)
            self.ctx, self.shape = {}, {}
            for k, (lo, _, hi) in enumerate(profiles):
                c = (self.engine.create_execution_context(ALLOC.ON_PROFILE_CHANGE) if ALLOC
                     else self.engine.create_execution_context())
                require(c is not None, "Execution context allocation failed")
                require(c.set_optimization_profile_async(k, stream.cuda_stream), "Profile select failed")
                c.set_tensor_address(self.outp, self.output.data_ptr())
                self.ctx[lo if lo == hi else "dynamic"] = c
                self.shape[id(c)] = None
            stream.synchronize()

        def __call__(self, x):
            b = x.shape[0]
            c = self.ctx[b] if b in self.ctx else self.ctx["dynamic"]
            if self.shape[id(c)] != b:
                require(c.set_input_shape(self.inp, tuple(x.shape)), "Input shape rejected")
                self.shape[id(c)] = b
            c.set_tensor_address(self.inp, x.data_ptr())
            require(c.execute_async_v3(torch.cuda.current_stream().cuda_stream), "TensorRT execution failed")
            return self.output[:b]

    clf, files = {}, {}
    for m in engines_json["engines"]:
        p = Path(m["engine"])
        require(sha256(p) == m["engine_sha256"], f"Stage A engine changed: {p}")
        files[str(p)] = m["engine_sha256"]
        clf[m["model"]] = Engine(p.read_bytes(), [tuple(x) for x in m["profiles"]])
    E = [clf[nm] for nm in names]
    log(event="classifier_engines", models=names)

    mu = torch.tensor(mean, device="cuda").view(1, 3, 1, 1)
    sd = torch.tensor(std, device="cuda").view(1, 3, 1, 1)
    raw_dev = torch.empty((MAX_BATCH, 32, 32, 3), dtype=torch.uint8, device="cuda")
    x128_dev = torch.empty((MAX_BATCH, 3, SIZE, SIZE), dtype=torch.float32, device="cuda")
    x32_dev = torch.empty((MAX_BATCH, 3, 32, 32), dtype=torch.float32, device="cuda")

    def prep128(raw):
        b = raw.shape[0]
        y = F.interpolate(raw.permute(0, 3, 1, 2).float(), size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        y = y.round_().clamp_(0, 255).div_(255)
        x = x128_dev[:b]
        torch.sub(y, mu, out=x)
        return x.div_(sd)

    def prep32(raw):
        b = raw.shape[0]
        x = x32_dev[:b]
        torch.sub(raw.permute(0, 3, 1, 2).float().div_(255), mu, out=x)
        return x.div_(sd)

    # ---- ResNet8 TensorRT FP16 engine (static per B + dynamic), parity-checked against PyTorch FP32
    ck = torch.load(r8_ck, map_location="cpu", weights_only=False)
    net8 = resnet8_model().cuda().eval()
    net8.load_state_dict(ck["state"], strict=True)
    r8_profiles = [(b, b, b) for b in STATIC] + [(1, 32, MAX_BATCH)]
    if heldout:
        r8_engine_path = Path(lock["resnet8_engine"])
    else:
        onnx_path, r8_engine_path = out / "engines" / "resnet8.onnx", out / "engines" / "resnet8_fp16.engine"
        kw = dict(input_names=["input"], output_names=["logits"], opset_version=17,
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            kw["dynamo"] = False
        with torch.no_grad():
            torch.onnx.export(net8, torch.zeros(1, 3, 32, 32, device="cuda"), str(onnx_path), **kw)
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        require(parser.parse(onnx_path.read_bytes()), "ResNet8 ONNX parse failed")
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 * 1024 ** 2)
        config.set_flag(trt.BuilderFlag.FP16)
        for lo, opt, hi in r8_profiles:
            prof = builder.create_optimization_profile()
            prof.set_shape("input", (lo, 3, 32, 32), (opt, 3, 32, 32), (hi, 3, 32, 32))
            config.add_optimization_profile(prof)
        blob = builder.build_serialized_network(network, config)
        require(blob is not None, "ResNet8 engine build failed")
        r8_engine_path.write_bytes(bytes(blob))
        del builder, network, parser, config, blob
    R8 = Engine(r8_engine_path.read_bytes(), r8_profiles)
    files[str(r8_ck)] = sha256(r8_ck)
    files[str(r8_engine_path)] = sha256(r8_engine_path)

    # ---- one pass: bank predictions + max softmax (all 8), ResNet8 confidence (+ parity)
    host_all = torch.from_numpy(images).pin_memory()
    preds = np.zeros((8, n), np.int64)
    confs = np.zeros((8, n))
    conf8 = np.zeros(n)
    agree8, dconf8 = [], 0.0
    with torch.inference_mode(), torch.cuda.stream(stream):
        for a in range(0, n, MAX_BATCH):
            h = host_all[a:a + MAX_BATCH]
            raw = raw_dev[:len(h)]
            raw.copy_(h, non_blocking=True)
            x = prep128(raw)
            for j in range(8):
                pr = E[j](x).float().softmax(1)
                c_, p_ = pr.max(1)
                preds[j, a:a + len(h)] = p_.cpu().numpy()
                confs[j, a:a + len(h)] = c_.cpu().numpy()
            x32 = prep32(raw)
            p8 = R8(x32).float().softmax(1)
            conf8[a:a + len(h)] = p8.max(1).values.cpu().numpy()
            ptorch = net8(x32).float().softmax(1)
            agree8.append((ptorch.argmax(1) == p8.argmax(1)).float().mean().item())
            dconf8 = max(dconf8, float((ptorch.max(1).values - p8.max(1).values).abs().max()))
        stream.synchronize()
    r8_parity = dict(argmax_agreement=float(np.mean(agree8)), max_conf_abs_diff=dconf8)
    require(r8_parity["argmax_agreement"] >= 0.99 and dconf8 < 0.05, f"ResNet8 engine parity failed: {r8_parity}")
    correct = preds == labels[None]
    log(event="pass", fixed_accuracy={nm: 100 * float(c.mean()) for nm, c in zip(names, correct)}, r8_parity=r8_parity)
    if not heldout:
        sa = np.load(stage_a / "predictions.npz", allow_pickle=False)
        pos = {int(k): i for i, k in enumerate(sa["index"])}
        rows = np.array([pos[int(k)] for k in img_index])
        require([str(x) for x in sa["models"]] == names, "Stage A prediction order differs")
        agree = (preds == sa["pred_trt_fp16_gpu"][:, rows]).mean(1)
        require(agree.min() >= 0.995, f"Engine predictions differ from stage A: {dict(zip(names, agree))}")

    # ---- the measured A40 cost table (calibration) or the locked one (held-out)
    choice_rng = np.random.default_rng(args.seed)

    def window(step, seconds, warm):
        with torch.inference_mode(), torch.cuda.stream(stream):
            t_end = time.perf_counter() + warm
            while time.perf_counter() < t_end:
                step()
            times = []
            e0, start = energy(), time.perf_counter()
            while time.perf_counter() - start < seconds:
                t0 = time.perf_counter(); step(); times.append(time.perf_counter() - t0)
            e1 = energy()
        return float(np.median(times)) * 1000, (e1 - e0) / len(times), len(times)

    ids_host = torch.empty(MAX_BATCH, dtype=torch.int64, pin_memory=True)
    conf_host = torch.empty(MAX_BATCH, dtype=torch.float32, pin_memory=True)
    pred_host = torch.empty(MAX_BATCH, dtype=torch.int64, pin_memory=True)
    idx_host = torch.empty(2 * MAX_BATCH, dtype=torch.int64, pin_memory=True)
    idx_host2 = torch.empty(MAX_BATCH, dtype=torch.int64, pin_memory=True)
    idx_dev = torch.empty(2 * MAX_BATCH, dtype=torch.int64, device="cuda")
    idx_dev2 = torch.empty(MAX_BATCH, dtype=torch.int64, device="cuda")
    gpred_host = torch.empty(MAX_BATCH, dtype=torch.int64, pin_memory=True)

    if heldout:
        table = lock["cost_table"]
    else:
        table = dict(first={}, sub={}, sub_pad={}, sync=None, note="per request / per call: [median ms, mean mJ]")
        with torch.inference_mode(), torch.cuda.stream(stream):
            raw_dev.copy_(host_all[:MAX_BATCH]); prep128(raw_dev); prep32(raw_dev)
        stream.synchronize()
        for j in range(8):
            table["sub"][str(j)], table["sub_pad"][str(j)] = [None], [None]
            for k in range(1, MAX_BATCH + 1):
                idx_np = np.sort(choice_rng.choice(MAX_BATCH, k, replace=False))
                up = next(s for s in STATIC if s >= k)
                pad_np = np.concatenate([idx_np, np.full(up - k, idx_np[0])])
                res = []
                for arr, keep in ((idx_np, k), (pad_np, k)):
                    def step(arr=arr, keep=keep):
                        idx_host[:len(arr)].copy_(torch.from_numpy(arr))
                        d = idx_dev[:len(arr)]
                        d.copy_(idx_host[:len(arr)], non_blocking=True)
                        y = E[j](x128_dev.index_select(0, d)).argmax(1)[:keep]
                        ids_host[:keep].copy_(y, non_blocking=True)
                        stream.synchronize()
                    res.append(window(step, args.cost_seconds, 0.03)[:2])
                    if up == k:
                        res.append(res[0]); break
                table["sub"][str(j)].append(list(res[0]))
                table["sub_pad"][str(j)].append(list(res[1]))
            log(event="cost_sub", model=names[j], ms_1=table["sub"][str(j)][1][0], ms_128=table["sub"][str(j)][128][0])

        def sync_step():
            gpred_host[:1].copy_(idx_dev[:1], non_blocking=True); stream.synchronize()
        table["sync"] = list(window(sync_step, 1.0, 0.1)[:2])
        for b in BATCHES:
            def first_mnl():
                raw = raw_dev[:b]; raw.copy_(host_all[:b], non_blocking=True)
                c_, p_ = E[first](prep128(raw)).float().softmax(1).max(1)
                conf_host[:b].copy_(c_, non_blocking=True); pred_host[:b].copy_(p_, non_blocking=True)
                stream.synchronize()

            def first_r8():
                raw = raw_dev[:b]; raw.copy_(host_all[:b], non_blocking=True)
                prep128(raw)
                c_ = R8(prep32(raw)).float().softmax(1).max(1).values
                conf_host[:b].copy_(c_, non_blocking=True)
                stream.synchronize()
            for key, step in [(str(first), first_mnl), ("r8", first_r8)] + [
                    (f"fixed{j}", (lambda j=j: (raw_dev[:b].copy_(host_all[:b], non_blocking=True),
                                                ids_host[:b].copy_(E[j](prep128(raw_dev[:b])).argmax(1), non_blocking=True),
                                                stream.synchronize()))) for j in range(8)]:
                table["first"].setdefault(key, {})[str(b)] = list(window(step, 1.0, 0.2)[:2])
            log(event="cost_first", batch=b, **{k: v[str(b)][0] for k, v in table["first"].items()})
        # a fixed model's request = its own pipeline (stored under the model index as "first")
        for j in range(8):
            if j != first:
                table["first"][str(j)] = table["first"][f"fixed{j}"]
        # the MNL first stage already reads back conf + class; serving MNL alone = fixed pipeline
        table["first"]["fixed_first"] = table["first"][f"fixed{first}"]

    pad_to = {j: [0] + [pad_size(k, table["sub"][str(j)][k][0], table["sub_pad"][str(j)][k][0])
                        for k in range(1, MAX_BATCH + 1)] for j in range(8)}

    def eff_table(pad):
        """Cost table as used by the executor (padding where it is cheaper, when `pad`)."""
        if not pad:
            return table
        t2 = dict(table); t2["sub"] = {str(j): [None] + [table["sub_pad"][str(j)][k] if pad_to[j][k] != k
                                                          else table["sub"][str(j)][k] for k in range(1, MAX_BATCH + 1)]
                                       for j in range(8)}
        return t2

    def fixed_cost(j, b, obj):
        return table["first"][f"fixed{j}"][str(b)][0 if obj == "latency" else 1]

    # ---- development fit and calibration lock
    cost_order = np.argsort([table["first"][f"fixed{j}"]["1"][0] for j in range(8)], kind="stable")
    require(cost_order[-1] == ref, "ResNet101 should be the most expensive engine at B1")
    cm, pm = confs[first], preds[first]
    if not heldout:
        dev, cal = role == 0, role == 1
        fit = {}
        fit["cascade"] = {str(g["share"]): threshold(cm[dev], g["share"]) for g in GRID["cascade"]}
        fit["greedy-r8"] = {str(g["share"]): threshold(conf8[dev], g["share"]) for g in GRID["greedy-r8"]}
        brng = np.random.default_rng(args.seed + 7)
        fit["batch-rerun"] = {}
        for b in BATCHES[1:]:
            bm = np.concatenate([cm[np.flatnonzero(dev)][make_stream(dev.sum(), b, brng)[0]].mean(1) for _ in range(args.draws)])
            fit["batch-rerun"][str(b)] = {str(g["share"]): threshold(bm, g["share"]) for g in GRID["batch-rerun"]}
        # mid model: the best development accuracy at the reference two-threshold setting
        th = threshold(cm[dev], MID_REFERENCE["hard"]); tm = threshold(cm[dev], MID_REFERENCE["hard"] + MID_REFERENCE["medium"])
        mid_dev = {}
        di = np.flatnonzero(dev)[None]
        for nm in MID_CANDIDATES:
            pol = dict(family="two-threshold", mid=names.index(nm), t_hard=th, t_mid=tm, verify=MID_REFERENCE["verify"])
            _, lab = simulate(pol, di, preds, cm, conf8, ref, first)
            mid_dev[nm] = 100 * float(np.take_along_axis(correct[:, di], lab[None], 0).mean())
        mid = names.index(max(MID_CANDIDATES, key=lambda nm: (mid_dev[nm], -cost_order.tolist().index(names.index(nm)))))
        fit["mid_model"] = names[mid]; fit["mid_dev_accuracy"] = mid_dev
        fit["two-threshold"] = {f"{g['hard']}/{g['medium']}": [threshold(cm[dev], g["hard"]), threshold(cm[dev], g["hard"] + g["medium"])]
                                for g in GRID["two-threshold"]}
        fit["jump-class"] = {}
        for k_ in sorted({g["keep"] for g in GRID["jump-class"]}):
            t = threshold(cm[dev], 1 - k_)
            T, n_c = class_table(correct, pm, dev & (cm < t))
            ch = table_choice(T, cost_order, ref)
            fit["jump-class"][str(k_)] = dict(t=t, choice=ch.tolist(), table=T.round(4).tolist(),
                                              images_per_class_median=float(np.median(n_c)),
                                              classes_per_model={names[j]: int((ch == j).sum()) for j in range(8)})
        log(event="fit", mid=fit["mid_model"], mid_dev=mid_dev,
            jump_classes={k: v["classes_per_model"] for k, v in fit["jump-class"].items()})

        def policies(fam, b):
            out_ = []
            for g in GRID[fam] if fam != "fixed" else [dict(model=j) for j in range(8)]:
                if fam == "fixed":
                    pol = dict(family="fixed", model=g["model"], name=f"fixed {names[g['model']]}")
                elif fam == "cascade":
                    pol = dict(family=fam, share=g["share"], t=fit[fam][str(g["share"])])
                elif fam == "greedy-r8":
                    pol = dict(family=fam, share=g["share"], t=fit[fam][str(g["share"])])
                elif fam == "batch-rerun":
                    if b == 1:
                        continue
                    pol = dict(family=fam, share=g["share"], t=fit[fam][str(b)][str(g["share"])])
                elif fam == "two-threshold":
                    t1, t2 = fit[fam][f"{g['hard']}/{g['medium']}"]
                    pol = dict(family=fam, hard=g["hard"], medium=g["medium"], verify=g["verify"], mid=mid, t_hard=t1, t_mid=t2)
                else:
                    jf = fit[fam][str(g["keep"])]
                    pol = dict(family=fam, keep=g["keep"], verify=g["verify"], t=jf["t"], choice=jf["choice"])
                pol.setdefault("name", " ".join(f"{k}={v}" for k, v in g.items()) if fam != "fixed" else pol["name"])
                out_.append(pol)
            return out_

        tab_eff = eff_table(args.pad)
        ci = np.flatnonzero(cal)
        crng = np.random.default_rng(args.seed + 11)
        grid_rows, locked = [], {}
        ref_acc = 100 * float(correct[ref, ci].mean())
        ref_by_b = {}
        for b in BATCHES:
            draws = [ci[make_stream(len(ci), b, crng)[0]] for _ in range(1 if b == 1 else args.draws)]
            cands = {}
            for fam in FAMILIES:
                cands[fam] = []
                for pol in policies(fam, b):
                    accs, rnds, cost = [], [], {o: [] for o in OBJECTIVES}
                    shares = np.zeros(8)
                    for bt in draws:
                        calls, lab = simulate(pol, bt, preds, cm, conf8, ref, first)
                        got, rnd = accuracy_and_random(correct, bt, lab, b == 1 or fam in ("batch-rerun", "fixed"))
                        accs.append(100 * got.mean()); rnds.append(100 * rnd.mean())
                        shares += np.bincount(lab.ravel(), minlength=8) / lab.size
                        for o in OBJECTIVES:
                            cost[o].append(np.mean([request_cost(c, b, tab_eff, o) for c in calls]) / b)
                    row = dict(batch=b, family=fam, policy=pol, acc=float(np.mean(accs)), random_acc=float(np.mean(rnds)),
                               cost={o: float(np.mean(cost[o])) for o in OBJECTIVES}, shares=(shares / len(draws)).tolist())
                    row["gap_pp"] = row["acc"] - ref_acc
                    row["lift_pp"] = row["acc"] - row["random_acc"]
                    row["saving_pct"] = {o: 100 * (1 - row["cost"][o] * b / fixed_cost(ref, b, o)) for o in OBJECTIVES}
                    cands[fam].append(row); grid_rows.append(row)
            # R101 on exactly the same draws (B > 1 drops the stream remainder), so gaps are paired
            ref_row = next(r for r in cands["fixed"] if r["policy"]["model"] == ref)
            ref_b = ref_row["acc"]
            for fam in FAMILIES:
                for row in cands[fam]:
                    row["gap_pp"] = row["acc"] - ref_b
            ref_by_b[str(b)] = ref_b
            for fam in FAMILIES[:-1]:
                for o in OBJECTIVES:
                    for target, budget in (("budget", BUDGET_PP), ("no-loss", 0.0)):
                        best = lock_choice(cands[fam] + cands["fixed"], ref_b, o, budget) or ref_row  # R101 = fallback
                        locked[f"{fam}|{b}|{o}|{target}"] = dict(
                            family=fam, batch=b, objective=o, target=target, fallback=best["family"] == "fixed",
                            policy=best["policy"], cal_acc=best["acc"], cal_gap_pp=best["gap_pp"], cal_lift_pp=best["lift_pp"],
                            predicted_saving_pct=best["saving_pct"][o], shares=best["shares"])
                        log(event="lock", key=f"{fam}|{b}|{o}|{target}", name=best["policy"]["name"],
                            gap=best["gap_pp"], saving=best["saving_pct"][o])
        cal_info = dict(ref_acc=ref_acc, ref_acc_by_batch=ref_by_b, grid=grid_rows, fit=fit, locked=locked)
        test_idx = None
    else:
        locked = lock["locked"]
        cal_info = None
    tab_eff = eff_table(args.pad)

    # ---- the stream for timing (calibration 2k, or test 10k) and the arms
    eval_idx = np.flatnonzero(role == (1 if not heldout else 2))
    neval = len(eval_idx)

    def exec_request(pol, raw, b, pad, sub_stream=None):
        """Serve one request on the GPU with the same decide/resolve logic as simulate()."""
        x = prep128(raw)
        fam = pol["family"]
        if fam == "fixed":
            ids_host[:b].copy_(E[pol["model"]](x).argmax(1), non_blocking=True)
            stream.synchronize()
            return ids_host[:b].numpy().copy(), None
        if fam == "greedy-r8":
            c_ = R8(prep32(raw)).float().softmax(1).max(1).values
            conf_host[:b].copy_(c_, non_blocking=True)
            ans = torch.empty(b, dtype=torch.int64, device="cuda")
            stream.synchronize()
            c8 = conf_host[:b].numpy().copy(); cf = c8; pf = np.zeros(b, int)
        else:
            c_, p_ = E[first](x).float().softmax(1).max(1)
            ans = p_
            conf_host[:b].copy_(c_, non_blocking=True); pred_host[:b].copy_(p_, non_blocking=True)
            stream.synchronize()
            cf, pf = conf_host[:b].numpy().copy(), pred_host[:b].numpy().copy(); c8 = cf
        stage, groups, direct, verify = decide(pol, cf, c8, pf, ref, first)
        off, gsl = 0, {}
        for m, idx in groups.items():
            k = len(idx); up = pad_to[m][k] if pad else k
            arr = np.concatenate([idx, np.full(up - k, idx[0])]) if up != k else idx
            idx_host[off:off + up].copy_(torch.from_numpy(arr)); gsl[m] = (off, k, up); off += up
        if off:
            idx_dev[:off].copy_(idx_host[:off], non_blocking=True)
        goff = 0
        for m, (o_, k, up) in gsl.items():
            d = idx_dev[o_:o_ + up]
            y = E[m](x.index_select(0, d)).argmax(1)[:k]
            ans.index_copy_(0, d[:k], y)
            if verify:
                gpred_host[goff:goff + k].copy_(y, non_blocking=True); gsl[m] = (o_, k, up, goff); goff += k
        r = direct
        if verify and groups:
            stream.synchronize()
            gp = {m: gpred_host[v[3]:v[3] + v[1]].numpy() for m, v in gsl.items()}
            r, _ = resolve(stage, groups, direct, verify, pf, gp, ref)
        ridx = np.flatnonzero(r)
        if len(ridx):
            if sub_stream is not None:
                return None, (x, ans, ridx)
            k = len(ridx); up = pad_to[ref][k] if pad else k
            arr = np.concatenate([ridx, np.full(up - k, ridx[0])]) if up != k else ridx
            idx_host2[:up].copy_(torch.from_numpy(arr))
            d = idx_dev2[:up]; d.copy_(idx_host2[:up], non_blocking=True)
            ans.index_copy_(0, d[:k], E[ref](x.index_select(0, d)).argmax(1)[:k])
        ids_host[:b].copy_(ans, non_blocking=True)
        stream.synchronize()
        return ids_host[:b].numpy().copy(), None

    def run_arm(name, pol, b, bt, host, mode="serial", pad=False):
        """Measure one arm on stream bt. Returns timing row and the served predictions of the first pass."""
        nb = len(bt)
        served = np.full(bt.shape, -1)

        def load(i):
            raw = raw_dev[:b]; raw.copy_(host[i * b:(i + 1) * b], non_blocking=True); return raw

        def serial(i):
            if pol is None:  # ResNet8 alone (router cost)
                raw = load(i)
                conf_host[:b].copy_(R8(prep32(raw)).float().softmax(1).max(1).values, non_blocking=True)
                stream.synchronize(); return None
            got, _ = exec_request(pol, load(i), b, pad)
            return got

        with torch.inference_mode(), torch.cuda.stream(stream):
            if mode == "serial":
                t_end = time.perf_counter() + args.warmup_seconds
                i = 0
                while time.perf_counter() < t_end:
                    serial(i % nb); i += 1
                times = []
                e0, start = energy(), time.perf_counter(); k = 0
                while k < nb or time.perf_counter() - start < args.min_seconds:
                    t0 = time.perf_counter(); got = serial(k % nb); times.append(time.perf_counter() - t0)
                    if k < nb and got is not None:
                        served[k] = got
                    k += 1
                e1 = energy()
                row = summarize_times(times, e1 - e0, b * len(times))
            else:
                row = run_pipelined(pol, b, bt, host, mode, served, pad)
        row.update(batch=b, arm=name, mode=mode, pad=pad)
        if (served >= 0).all():
            row["served_accuracy"] = 100 * float((served == labels[bt]).mean())
        return row, served

    def run_pipelined(pol, b, bt, host, mode, served, pad):
        """two-stream: ResNet101 sub-batch of request i on stream2 overlaps request i+1's first stage.
        pooled: escalated images wait across requests until POOL_SIZE (or POOL_MAX_WAIT requests).
        Latency per request = its start to its last answer. Stream order is replayed until min-seconds."""
        nb = len(bt)
        pool_x = torch.empty((MAX_BATCH * 2, 3, SIZE, SIZE), device="cuda")  # escalated images waiting
        lat, total_img = [], 0
        e0, start = energy(), time.perf_counter()
        k = 0
        warm_until = start + args.warmup_seconds
        pending = []  # (request k, t_start, ans_dev, ridx, event) or pooled: list of (k, t0, ans, ridx)
        pool = []
        measuring = False
        while True:
            now = time.perf_counter()
            if not measuring and now >= warm_until:
                # drain and start the measured window
                torch.cuda.synchronize(); pending.clear(); pool.clear()
                lat, total_img, k = [], 0, 0
                e0, start = energy(), time.perf_counter(); measuring = True
            if measuring and k >= nb and time.perf_counter() - start >= args.min_seconds:
                break
            i = k % nb
            t0 = time.perf_counter()
            s_ev = torch.cuda.Event(enable_timing=True); s_ev.record(stream)
            raw = raw_dev[:b]; raw.copy_(host[i * b:(i + 1) * b], non_blocking=True)
            got, rest = exec_request(pol, raw, b, pad, sub_stream=True)
            if rest is None:
                lat.append(time.perf_counter() - t0); total_img += b
                if measuring and k < nb:
                    served[k] = got
            elif mode == "two-stream":
                x, ans, ridx = rest
                ev = torch.cuda.Event(); ev.record(stream)
                stream2.wait_event(ev)
                with torch.cuda.stream(stream2):
                    kk = len(ridx)
                    arr = torch.from_numpy(ridx).pin_memory()
                    d = arr.to("cuda", non_blocking=True)
                    xs = x.index_select(0, d)  # x128_dev is reused by the next request: gather first on stream2
                    xs_ev = torch.cuda.Event(); xs_ev.record(stream2)
                    ans.index_copy_(0, d, E[ref](xs).argmax(1)[:kk])
                    out_h = torch.empty(b, dtype=torch.int64, pin_memory=True)
                    out_h.copy_(ans, non_blocking=True)
                    done = torch.cuda.Event(enable_timing=True); done.record(stream2)
                stream.wait_event(xs_ev)  # the next request may overwrite x128_dev only after the gather
                pending.append((k, s_ev, out_h, done, (ans, d, xs, arr)))  # keep tensors alive until done
                # finish the previous request (two in flight at most)
                while len(pending) > 1 or (pending and pending[0][3].query()):
                    kq, sq, oh, dn, _ = pending.pop(0); dn.synchronize()
                    lat.append(sq.elapsed_time(dn) / 1000); total_img += b  # GPU-side start to answer
                    if measuring and kq < nb:
                        served[kq] = oh.numpy()[:b]
            else:  # pooled
                x, ans, ridx = rest
                waiting = sum(len(p[3]) for p in pool)
                d = torch.from_numpy(ridx).cuda(non_blocking=True)
                pool_x[waiting:waiting + len(ridx)].copy_(x.index_select(0, d))
                pool.append((k, t0, ans, ridx))
                waiting += len(ridx)
                if waiting >= POOL_SIZE or len(pool) >= POOL_MAX_WAIT:
                    flush_pool(pool, pool_x, b, lat, served, nb if measuring else -1)
                    total_img += b * len(pool); pool.clear()
            k += 1
        if pool:
            flush_pool(pool, pool_x, b, lat, served, nb); total_img += b * len(pool); pool.clear()
        while pending:
            kq, sq, oh, dn, _ = pending.pop(0); dn.synchronize()
            lat.append(sq.elapsed_time(dn) / 1000); total_img += b
            if kq < nb:
                served[kq] = oh.numpy()[:b]
        torch.cuda.synchronize()
        e1 = energy()
        wall = time.perf_counter() - start
        t = np.asarray(lat)
        return dict(requests=len(t), images=total_img, window_s=wall, latency_ms=1000 * float(np.median(t)),
                    latency_p90_ms=1000 * float(np.percentile(t, 90)), latency_mean_ms=1000 * float(t.mean()),
                    ms_per_image=1000 * wall / total_img, energy_mj_per_image=(e1 - e0) / total_img if e1 > e0 else None)

    def flush_pool(pool, pool_x, b, lat, served, nb):
        tot = sum(len(p[3]) for p in pool)
        y = E[ref](pool_x[:tot]).argmax(1) if tot <= MAX_BATCH else torch.cat(
            [E[ref](pool_x[a:min(a + MAX_BATCH, tot)]).argmax(1).clone() for a in range(0, tot, MAX_BATCH)])
        off = 0
        for (kq, tq, ans, ridx) in pool:
            d = torch.from_numpy(ridx).cuda(non_blocking=True)
            ans.index_copy_(0, d, y[off:off + len(ridx)]); off += len(ridx)
            ids_host[:b].copy_(ans, non_blocking=True); stream.synchronize()
            lat.append(time.perf_counter() - tq)
            if 0 <= kq < nb:
                served[kq] = ids_host[:b].numpy().copy()

    # ---- timing + held-out accuracy
    timing, offline = [], []
    srng = np.random.default_rng(args.seed + 1)
    brng = np.random.default_rng(args.seed + 3)
    for b in BATCHES:
        bt_local, _ = make_stream(neval, b, srng, None)
        bt = eval_idx[bt_local]
        host = torch.from_numpy(np.ascontiguousarray(images[bt.reshape(-1)])).pin_memory()
        arms = {"fixed-resnet101": dict(family="fixed", model=ref, name="fixed resnet101"),
                "fixed-mnv3l": dict(family="fixed", model=first, name="fixed mobilenetv3_large")}
        keys_of = {}
        for key, L in locked.items():
            if L["batch"] != b or L["fallback"]:
                continue
            nm = f"{L['family']}: {L['policy']['name']}"
            arms.setdefault(nm, L["policy"]); keys_of.setdefault(nm, []).append(key)
        # offline accuracy, random control and CI on exactly this stream (held-out: real served check below)
        for nm, pol in arms.items():
            calls, lab = simulate(pol, bt, preds, cm, conf8, ref, first)
            got, rnd = accuracy_and_random(correct, bt, lab, b == 1 or pol["family"] in ("batch-rerun", "fixed"))
            refc = correct[ref][bt]
            offline.append(dict(batch=b, arm=nm, locks=keys_of.get(nm, []), accuracy=100 * float(got.mean()),
                                ref_accuracy=100 * float(refc.mean()), gap_pp=100 * float(got.mean() - refc.mean()),
                                gap_ci=[100 * v for v in boot_ci(got.astype(float) - refc.astype(float), brng, args.boot)],
                                lift_pp=100 * float(got.mean() - rnd.mean()),
                                lift_ci=[100 * v for v in boot_ci(got.astype(float) - rnd, brng, args.boot)],
                                shares=(np.bincount(lab.ravel(), minlength=8) / lab.size).tolist(),
                                predicted_saving_pct={o: 100 * (1 - np.mean([request_cost(c, b, tab_eff, o) for c in calls])
                                                              / fixed_cost(ref, b, o)) for o in OBJECTIVES},
                                launches_per_request=float(np.mean([1 + len(c[1]) for c in calls]))))
            log(event="offline", **{k: v for k, v in offline[-1].items() if k != "shares"})
        plan_arms = [(nm, pol, "serial", args.pad) for nm, pol in arms.items()] + [("router-only resnet8", None, "serial", False)]
        if args.pad:
            plan_arms += [(nm + " [no pad]", pol, "serial", False) for nm, pol in arms.items() if pol["family"] == "cascade"]
        if b in (8, 16, 32):
            for nm, pol in arms.items():
                if pol["family"] in ("cascade", "two-threshold", "jump-class", "greedy-r8"):
                    plan_arms += [(nm + " [two-stream]", pol, "two-stream", args.pad), (nm + " [pooled]", pol, "pooled", args.pad)]
        for rep in range(args.repeats):
            order = list(range(len(plan_arms)))
            np.random.default_rng([args.seed, b, rep]).shuffle(order)
            for o_ in order:
                nm, pol, mode, pad = plan_arms[o_]
                row, served = run_arm(nm, pol, b, bt, host, mode, pad)
                row["repeat"] = rep
                if pol is not None and (served >= 0).all():
                    calls, lab = simulate(pol, bt, preds, cm, conf8, ref, first)
                    exp = np.take_along_axis(preds[:, bt], lab[None], 0)[0]
                    row["served_vs_offline_mismatch"] = int((served != exp).sum())
                timing.append(row)
                log(event="timing", **row)
        write(out / "partial.json", dict(timing=timing, offline=offline))

    agg = []
    for b in BATCHES:
        rows_b = {}
        for t in timing:
            if t["batch"] == b:
                rows_b.setdefault(t["arm"], []).append(t)
        refrow = None
        for a, rs in rows_b.items():
            med = {k: float(np.median([r[k] for r in rs if r.get(k) is not None]))
                   for k in ("latency_ms", "latency_p90_ms", "ms_per_image", "energy_mj_per_image", "served_accuracy")
                   if any(r.get(k) is not None for r in rs)}
            row = dict(batch=b, arm=a, mode=rs[0]["mode"], repeats=len(rs), **med,
                       mismatch=max(r.get("served_vs_offline_mismatch", 0) for r in rs))
            agg.append(row)
            if a == "fixed-resnet101":
                refrow = row
        for row in agg:
            if row["batch"] == b:
                row["latency_saving_pct"] = 100 * (1 - row["ms_per_image"] / refrow["ms_per_image"])
                row["request_latency_saving_pct"] = 100 * (1 - row["latency_ms"] / refrow["latency_ms"])
                if row.get("energy_mj_per_image") and refrow.get("energy_mj_per_image"):
                    row["energy_saving_pct"] = 100 * (1 - row["energy_mj_per_image"] / refrow["energy_mj_per_image"])
    free, total = torch.cuda.mem_get_info()
    label = ("HELD-OUT (follow-up comparison: this test set has been seen before), official CIFAR-100 test 10k, locked policies"
             if heldout else "CALIBRATION: thresholds/tables from classifier_validation + router_train, lock on router_calibration 2k; test not opened")
    result = dict(label=label, phase=args.phase, test_evaluated=heldout, gpu=gpu, nvml_match=method, job=os.environ.get("SLURM_JOB_ID"),
                  code_sha256=code_sha, models=names, fixed_accuracy={nm: 100 * float(c[eval_idx].mean()) for nm, c in zip(names, correct)},
                  resnet8=dict(ck["meta"], parity=r8_parity),
                  vram=dict(free_gib=free / 2 ** 30, total_gib=total / 2 ** 30, resident="all eight classifier engines + ResNet8",
                            loads_evictions=0),
                  locked=locked, calibration=cal_info, offline=offline, timing=agg, timing_raw=timing, pad=args.pad,
                  pool=dict(size=POOL_SIZE, max_wait=POOL_MAX_WAIT))
    write(out / f"cascades_{args.phase}.json", result)
    (out / f"cascades_{args.phase}.md").write_text(markdown(result) + "\n")
    (out / "partial.json").unlink(missing_ok=True)
    if not heldout:
        write(out / "lock.json", dict(phase="calibration", test_evaluated=False, code_sha256=code_sha, locked=locked,
                                      cost_table=table, resnet8_engine=str(r8_engine_path), files=files, pad=args.pad,
                                      job=os.environ.get("SLURM_JOB_ID"),
                                      note="Thresholds, class tables, mid model and settings are fixed here; nothing is tuned on the test set."))
    print(markdown(result), flush=True)


SHORT = {"resnet18": "R18", "resnet34": "R34", "resnet50": "R50", "resnet101": "R101", "mobilenetv3_small": "MNv3-S",
         "mobilenetv3_large": "MNv3-L", "efficientnet_b0": "EffB0", "shufflenetv2_x1_0": "Shuf"}


def markdown(res):
    names = res["models"]
    sh = lambda v: ", ".join(f"{SHORT[nm]} {100 * x:.0f}%" for nm, x in zip(names, v) if x >= 0.005)
    L = [f"# Confidence cascades on the A40: {res['phase']}", "", res["label"] + ".", "",
         "Fixed accuracy on this split: " + ", ".join(f"{SHORT[k]} {v:.2f}%" for k, v in res["fixed_accuracy"].items()), "",
         f"ResNet8 engine parity vs PyTorch: {res['resnet8']['parity']}. VRAM free with everything resident: "
         f"{res['vram']['free_gib']:.1f} of {res['vram']['total_gib']:.1f} GiB; no loads or evictions.", ""]
    if res.get("calibration"):
        cal = res["calibration"]
        L += [f"Mid model for two-threshold (development accuracy at hard 10% / medium 20% / verify): **{SHORT[cal['fit']['mid_model']]}** "
              f"({', '.join(f'{SHORT[k]} {v:.2f}%' for k, v in cal['fit']['mid_dev_accuracy'].items())}).", "",
              "Jump-class tables (classes routed to each model when uncertain): " +
              "; ".join(f"keep {k}: " + ", ".join(f"{SHORT[m]} {c}" for m, c in v["classes_per_model"].items() if c)
                        for k, v in cal["fit"]["jump-class"].items()), "",
              f"## Calibration lock (router_calibration 2k; R101 = {cal['ref_acc']:.2f}%; predicted from the measured cost table)", "",
              "| B | family | objective | target | locked setting | cal gap | cal lift | predicted saving | shares |", "|---|---|---|---|---|---|---|---|---|"]
        for k, v in cal["locked"].items():
            st = "FALLBACK " + v["policy"]["name"] if v["fallback"] else v["policy"]["name"]
            L.append(f"| {v['batch']} | {v['family']} | {v['objective']} | {v['target']} | {st} | {v['cal_gap_pp']:+.2f} pp | "
                     f"{v['cal_lift_pp']:+.2f} pp | {v['predicted_saving_pct']:+.1f}% | {sh(v['shares'])} |")
    L += ["", "## Accuracy on the timed stream (gap vs R101 and lift vs same-count random, 95% bootstrap over requests)", "",
          "| B | arm | locks | accuracy | gap [CI] | lift [CI] | predicted saving lat / energy | launches / request | shares |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in res["offline"]:
        L.append(f"| {r['batch']} | {r['arm']} | {len(r['locks'])} | {r['accuracy']:.2f}% | {r['gap_pp']:+.2f} [{r['gap_ci'][0]:+.2f}, {r['gap_ci'][1]:+.2f}] | "
                 f"{r['lift_pp']:+.2f} [{r['lift_ci'][0]:+.2f}, {r['lift_ci'][1]:+.2f}] | {r['predicted_saving_pct']['latency']:+.1f}% / "
                 f"{r['predicted_saving_pct']['energy']:+.1f}% | {r['launches_per_request']:.2f} | {sh(r['shares'])} |")
    L += ["", "## Measured A40 serving (median over repeats; savings vs fixed ResNet101 on the same stream)", "",
          "| B | arm | mode | latency / request (p90) | ms / image | mJ / image | throughput saving | request-latency saving | energy saving | served acc | served != offline |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["timing"]:
        e = r.get("energy_mj_per_image")
        es = f"{r['energy_saving_pct']:+.1f}%" if "energy_saving_pct" in r else "-"
        acc = f"{r['served_accuracy']:.2f}% | {r['mismatch']}" if "served_accuracy" in r else "- | -"
        L.append(f"| {r['batch']} | {r['arm']} | {r['mode']} | {r['latency_ms']:.3f} ({r['latency_p90_ms']:.3f}) ms | {r['ms_per_image']:.4f} | "
                 f"{'-' if e is None else f'{e:.2f}'} | {r['latency_saving_pct']:+.1f}% | {r['request_latency_saving_pct']:+.1f}% | "
                 f"{es} | {acc} |")
    L += ["", "Reading guide: 'fallback' = no routed setting beat an eligible fixed classifier on calibration; it is not a routing win. "
              "two-stream and pooled arms change the serving mode (more than one request in flight / escalations held across requests): "
              "compare their request latency, not only throughput. Energy is whole-GPU NVML."]
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=("train", "calibrate", "heldout"), required=True)
    p.add_argument("--stage-a", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="run root: resnet8/, calibration/, heldout/")
    p.add_argument("--draws", type=int, default=30)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--min-seconds", type=float, default=3.0)
    p.add_argument("--warmup-seconds", type=float, default=0.5)
    p.add_argument("--cost-seconds", type=float, default=0.12)
    p.add_argument("--no-pad", dest="pad", action="store_false")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-other-gpu", action="store_true")
    args = p.parse_args(argv)
    if args.phase == "train":
        train_resnet8(args)
    else:
        run(args)


if __name__ == "__main__":
    sys.exit(main())
