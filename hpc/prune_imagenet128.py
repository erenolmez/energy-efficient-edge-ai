"""Prune and fine-tune one classifier of the current 128px ImageNet-initialized bank.

Same recipe as hpc/prune_scratch_comparison.py (24 Nov report), applied to the 128px bank:
torch-pruning global group-magnitude (L2) structural pruning, round_to 8, isomorphic, max ratio 0.95,
the 100-class output layer kept; then Adam (lr 1e-3), label smoothing 0.1, FP16 autocast,
10-25 epochs on classifier_train (40k) with validation-based stopping on classifier_validation (5k):
stop once 5 epochs pass without a +0.20 pp gain (after at least 10 epochs); keep the best epoch.

Only classifier_train and classifier_validation are opened. router_train, router_calibration and
the official test set are not touched here; quantize_imagenet128.py dumps their predictions later.
Usage (repo root, Slurm GPU job):  python hpc/prune_imagenet128.py BASE DATA OUTPUT ARCH LEVEL
"""
import argparse
import copy
import hashlib
import math
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import Subset
from torchvision.datasets import CIFAR100

from hpc.clean_protocol import file_hash, validate_split, write_json
from hpc.imagenet128_bank import (FINETUNE_BATCH, SIZE, bank_context, load_bank_model, require,
                                  transforms)
from model_pipeline.reproducibility import seed_everything
from pc_tests.model_pipeline.experiments.prune_finetune import make_loader, structurally_prune


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    hits = seen = 0
    for x, y in loader:
        y = y.cuda(non_blocking=True)
        logits = model(x.cuda(non_blocking=True))
        require(bool(logits.isfinite().all()), "Non-finite evaluation output")
        hits += int(logits.argmax(1).eq(y).sum())
        seen += len(y)
    require(seen == 5000, "Unexpected validation coverage")
    return 100 * hits / seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "data", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("arch", choices=sorted(FINETUNE_BATCH))
    parser.add_argument("level", type=int, choices=range(10, 100, 10))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    require(os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available(), "Slurm GPU required")
    ratio, batch = args.level / 100, FINETUNE_BATCH[args.arch]
    out = args.output / f"{args.arch}__p{args.level}"
    context = bank_context(args.base)
    scratch, _, split = context
    baseline, receipt = load_bank_model(args.base, args.arch, context)

    out.mkdir(parents=True, exist_ok=False)
    seed_everything(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = copy.deepcopy(baseline).cuda().eval()
    pruning = SimpleNamespace(image_size=SIZE, round_to=8, global_pruning=True,
                              isomorphic=True, max_pruning_ratio=.95)
    complexity = structurally_prune(model, ratio, pruning, torch.device("cuda"))
    require(0 < complexity["pruned_parameters"] < complexity["baseline_parameters"],
            "No structural parameter reduction")

    train_tf, eval_tf = transforms(scratch)
    raw = CIFAR100(args.data, train=True, transform=train_tf, download=False)
    validate_split(split, raw.targets)
    pixels = hashlib.sha256(raw.data.tobytes()).hexdigest()
    val_data = copy.copy(raw)
    val_data.transform = eval_tf
    train = make_loader(Subset(raw, split["indices"]["classifier_train"]), batch, args.workers, True, 42)
    val = make_loader(Subset(val_data, split["indices"]["classifier_validation"]), 128, args.workers, False, 42)
    unpruned_validation = evaluate(baseline.cuda(), val)
    baseline.cpu()
    initial_validation = evaluate(model, val)
    print(f"{args.arch} p{args.level}: unpruned {unpruned_validation:.2f}%, freshly pruned "
          f"{initial_validation:.2f}%, params -{complexity['parameter_reduction_percent']:.1f}%, "
          f"MACs -{complexity['mac_reduction_percent']:.1f}%", flush=True)
    seed_everything(42)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=.1)
    best = anchor = -1.
    best_epoch = last_significant = 0
    history = []
    best_path = out / "best.pth"

    for epoch in range(1, 26):
        model.train()
        seen = updates = 0
        for x, y in train:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(x), y)
            require(math.isfinite(float(loss.detach())), "Non-finite training loss")
            scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            updates += scaler.get_scale() >= scale
            seen += len(y)
        require(seen == 40000 and updates > 0, "Unexpected training coverage or all steps skipped")
        acc = evaluate(model, val)
        history.append(dict(epoch=epoch, validation_accuracy=acc))
        if acc > best:
            best, best_epoch = acc, epoch
            pending = out / "best.pending"
            torch.save(copy.deepcopy(model).cpu().eval(), pending)
            pending.replace(best_path)
        if acc >= anchor + .20 - 1e-9:
            anchor, last_significant = acc, epoch
        write_json(out / "progress.json", dict(best_epoch=best_epoch, history=history))
        print(f"{args.arch} p{args.level}: epoch {epoch}, validation {acc:.2f}%, best {best:.2f}%", flush=True)
        if epoch >= 10 and epoch - last_significant >= 5:
            break

    write_json(out / "result.json", dict(
        status="complete", architecture=args.arch, level=args.level, requested_pruning=ratio,
        source=receipt, selected_checkpoint_sha256=file_hash(best_path), split_sha256=split["sha256"],
        training_pixels_sha256=pixels, finetune_batch=batch, complexity=complexity,
        unpruned_validation=unpruned_validation, freshly_pruned_validation=initial_validation,
        best_validation_accuracy=best, best_epoch=best_epoch, epochs_run=epoch, history=history,
        recipe="global GroupMagnitude L2, round_to 8, isomorphic; Adam 1e-3, LS 0.1, FP16 autocast, "
               "10-25 epochs, stop after 5 epochs without +0.20 pp on classifier_validation",
        opened_roles=["classifier_train", "classifier_validation"], test_evaluated=False))


if __name__ == "__main__":
    main()
