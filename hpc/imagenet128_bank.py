"""Shared helpers for the current routing bank: the eight ImageNet-initialized 128px classifiers
in imagenet32_128_matched_recipes_v1/case_XXXX_128px (clean 40k/5k/3k/2k split, split_seed42.json).

load_bank_model() applies the same checks as hpc/evaluate_imagenet_comparison.py: the frozen plan,
the model registry hash, the split hash, the summary and the checkpoint sha256.
"""
import json
from pathlib import Path

import torch
from torchvision import transforms as T

from hpc.clean_protocol import file_hash, fingerprint
from hpc.full_factorial_protocol import checked_plan
from hpc.train_imagenet_comparison import SOURCE_PLAN, STUDY
from model_pipeline.models import create_classifier

SIZE = 128
ARCH_CASE = {"resnet18": 312, "resnet34": 329, "resnet50": 314, "resnet101": 139,
             "mobilenetv3_small": 228, "mobilenetv3_large": 237, "efficientnet_b0": 1678,
             "shufflenetv2_x1_0": 415}
ORDER = list(ARCH_CASE)
# Fine-tuning batch size per architecture, as in hpc/prune_scratch_comparison.py (24 Nov report).
FINETUNE_BATCH = {"resnet101": 16, "resnet34": 32, "resnet50": 16, "resnet18": 64,
                  "efficientnet_b0": 32, "mobilenetv3_large": 32, "mobilenetv3_small": 64}
DEV_ROLES = ("classifier_validation", "router_train", "router_calibration")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def bank_context(base):
    """Frozen plan, prepared receipt and split for the 128px bank; checks they agree."""
    base = Path(base)
    scratch = checked_plan(base / "scratch32_full_factorial_v1" / "plan.json")
    prepared = load_json(base / STUDY / "prepared.json")
    spec = prepared["spec"]
    require(scratch["sha256"] == spec["scratch_plan_sha256"] == SOURCE_PLAN, "Plan mismatch")
    registry = "model_pipeline/models.py"
    require(file_hash(Path(registry)) == spec["source_hashes"][registry],
            "Model registry differs from training (run from the repository root)")
    split = load_json(base / "split_seed42.json")
    require(split["sha256"] == spec["split_sha256"], "Split differs from the bank's training split")
    return scratch, prepared, split


def load_bank_model(base, arch, context=None):
    """Verified unpruned FP32 model (best-validation state) and a receipt."""
    scratch, prepared, split = context or bank_context(base)
    cid = ARCH_CASE[arch]
    trial = scratch["trials"][cid]
    require(trial["architecture"] == arch, f"Case {cid} is not {arch}")
    directory = Path(base) / STUDY / f"case_{cid:04d}_{SIZE}px"
    summary = load_json(directory / "summary.json")
    recipe = summary["recipe"]
    require(summary["status"] == "complete" and summary["epochs_complete"] == 200
            and recipe["trial"] == trial and recipe["image_size"] == SIZE
            and recipe["plan_sha256"] == fingerprint(prepared)
            and recipe["initial"] == prepared["weights"][str(cid)], f"Summary mismatch: {directory}")
    path = directory / "latest.pt"
    digest = file_hash(path)
    require(digest == summary["checkpoint_sha256"], f"Hash mismatch: {path}")
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ck = torch.load(path, map_location="cpu", weights_only=True)
    require(ck["epoch"] == 200 and ck["recipe"] == recipe
            and ck["split_sha256"] == split["sha256"]
            and ck["best_accuracy"] == summary["best_validation_accuracy"]
            and bool(ck["best_state"]), f"Best checkpoint mismatch: {path}")
    model = create_classifier(arch, pretrained=False)
    model.load_state_dict(ck["best_state"], strict=True)
    del ck
    receipt = dict(case=cid, architecture=arch, checkpoint=str(path), checkpoint_sha256=digest,
                   best_validation_accuracy=summary["best_validation_accuracy"], split_sha256=split["sha256"])
    return model.eval(), receipt


def transforms(scratch):
    """Same preprocessing as the bank's training: PIL bilinear resize 32->128, pad 16, crop, flip."""
    norm = T.Normalize(scratch["normalization_mean"], scratch["normalization_std"])
    resize = T.Resize((SIZE, SIZE), antialias=True)
    train = T.Compose([resize, T.RandomCrop(SIZE, padding=SIZE // 8), T.RandomHorizontalFlip(), T.ToTensor(), norm])
    evaluate = T.Compose([resize, T.ToTensor(), norm])
    return train, evaluate
