"""Offline smoke test: synthetic roles -> split -> train (CPU, tiny) -> analyze. No ImageNet, no GPU.

Correctness is made to depend on image brightness, so a working pipeline must find AUROC > 0.5.
  IMAGENET_ROUTER_SMOKE=1 python -I hpc/imagenet_router/smoke_test.py /tmp/somewhere
"""
import json
import os
from pathlib import Path
import sys
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ["IMAGENET_ROUTER_SMOKE"] = "1"
import imagenet_router as ir  # noqa: E402
from imagenet_collect import MODELS, PROBE  # noqa: E402

ACC = np.array([0.70, 0.73, 0.80, 0.815, 0.67, 0.75, 0.77, 0.69])


def role(dest, n, labels, rng, thumbs_only=False):
    dest.mkdir(parents=True)
    bright = rng.uniform(0, 1, n)
    th = np.lib.format.open_memmap(dest / "thumbs64.npy", mode="w+", dtype=np.uint8, shape=(n, 3, 64, 64))
    for s in range(0, n, 5000):
        b = bright[s:s + 5000]
        th[s:s + 5000] = (rng.uniform(0, 60, (len(b), 3, 64, 64)) + 190 * b[:, None, None, None]).astype(np.uint8)
    th.flush()
    if thumbs_only:
        np.save(dest / "labels.npy", labels.astype(np.int16))
    else:
        logit = np.log(ACC / (1 - ACC))[:, None] + 2.0 * (bright[None] - 0.5) + rng.normal(0, 0.5, (8, n))
        correct = rng.uniform(0, 1, (8, n)) < 1 / (1 + np.exp(-logit))
        pred = np.where(correct, labels[None], (labels[None] + 1) % 1000).astype(np.int16)
        conf = (0.5 + 0.4 * bright[None] + rng.normal(0, .05, (8, n))).clip(0, 1).astype(np.float16)
        np.savez(dest / "labels.npz", labels=labels.astype(np.int16), pred=pred, conf=conf, ptrue=conf,
                 correct=correct)
        feats = (rng.normal(0, 1, (n, 576)) + bright[:, None]).astype(np.float16)
        np.save(dest / "mnv3s_features.npy", feats)
    (dest / "done.json").write_text("{}")


def main(root):
    root = Path(root)
    rng = np.random.default_rng(0)
    col = root / "collect"
    role(col / "val", 50000, np.repeat(np.arange(1000), 50), rng)
    role(col / "v2", 10000, np.repeat(np.arange(1000), 10), rng)
    role(col / "train_control", 4000, np.repeat(np.arange(1000), 4), rng)
    role(col / "thumbs_train", 4000, np.repeat(np.arange(1000), 4), rng, thumbs_only=True)
    # costs file in the same shape as imagenet_collect.costs writes
    rel = {"resnet18": .25, "resnet34": .45, "resnet50": .6, "resnet101": 1.0, "mobilenet_v3_small": .1,
           "mobilenet_v3_large": .2, "efficientnet_b0": .35, "shufflenet_v2_x1_0": .12,
           "tiny32": .01, "res64": .03, "res64w": .08}
    summary = {n: {str(b): dict(latency_ms=r * b * .1, energy_j=r * b * .02) for b in PROBE} for n, r in rel.items()}
    (root / "costs.json").write_text(json.dumps({"summary": summary}))

    # split needs the ResNet101 fc rows for the coarse groups; use random rows offline
    import torchvision
    fake = mock.MagicMock()
    fake.fc.weight.detach.return_value.numpy.return_value = rng.normal(0, 1, (1000, 64))
    with mock.patch.object(torchvision.models, "resnet101", return_value=fake):
        ir.main(["split", "--collect", str(col), "--output", str(root / "split")])
    ir.main(["train", "--collect", str(col), "--split", str(root / "split/split.json"),
             "--output", str(root / "fits"), "--plan", "smoke", "--max-epochs", "2"])
    ir.main(["analyze", "--collect", str(col), "--split", str(root / "split/split.json"), "--fits",
             str(root / "fits"), "--costs", str(root / "costs.json"), "--output", str(root / "analysis"),
             "--perms", "50"])
    rep = json.loads((root / "analysis/analysis.json").read_text())
    probe = [r for r in rep["auroc"] if r["router"] == "probe-linear-val2000" and r["set"] == "heldout"][0]
    m = float(np.mean(probe["per_model_auroc"]))
    print("probe heldout mean AUROC", round(m, 3))
    assert m > 0.6, "pipeline lost the planted signal"
    assert any(r["status"] == "routed" for r in rep["batch"]), "no batch policy routed on planted data"
    assert all(r["random_mix_acc"] is not None for r in rep["batch"])
    print("smoke ok:", len(rep["auroc"]), "auroc rows,", len(rep["selection"]), "selection rows,",
          len(rep["batch"]), "batch rows")


if __name__ == "__main__":
    main(sys.argv[1])
