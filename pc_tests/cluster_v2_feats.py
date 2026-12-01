"""Cluster routers v2: classifier-independent image features for visual-similarity clusters.

Images are read in exactly the order of artifacts/cx_pc_v1/{dev,test}.npz (dev = classifier_validation 5k +
router_train 3k + router_calibration 2k from the clean split; test = official 10k) and the labels/roles are checked
against those files.
  hand   colour / texture statistics on the native 32x32 image (no network, no training):
         per-channel mean/std, 4x4-grid RGB means, 8-bin HSV hue and saturation histograms, 8-bin gradient-orientation
         histogram weighted by magnitude, mean gradient magnitude.  -> 83-d
  r18in  frozen torchvision ResNet18 IMAGENET1K_V1 (never trained on CIFAR), input upsampled to 128 px with ImageNet
         normalisation, global-average-pooled 512-d features (FP32).
Writes artifacts/cluster_routers/v2/feats_{dev,test}.npz with hand, r18in, labels, role.
The test features are written only for the follow-up step; clustering is fitted on development images only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ART / "cluster_routers" / "v2"


def load_images(which, cifar, split_path):
    from torchvision.datasets import CIFAR100
    from hpc.a40_cascades import DEV_ROLES, CAL_ROLE
    if which == "test":
        ds = CIFAR100(str(cifar), train=False, download=False)
        return np.ascontiguousarray(ds.data), np.asarray(ds.targets, int), np.full(10000, 2)
    split = json.loads(Path(split_path).read_text())
    ds = CIFAR100(str(cifar), train=True, download=False)
    parts = [np.asarray(split["indices"][r]) for r in DEV_ROLES + (CAL_ROLE,)]
    idx = np.concatenate(parts)
    role = np.concatenate([np.full(len(p), 0 if i < len(DEV_ROLES) else 1) for i, p in enumerate(parts)])
    return np.ascontiguousarray(ds.data[idx]), np.asarray(ds.targets, int)[idx], role


def hand_features(x):
    """x: n x 32 x 32 x 3 uint8 -> n x 83 float32."""
    f = x.astype(np.float32) / 255.0
    n = len(f)
    out = [f.mean((1, 2)), f.std((1, 2))]                                        # 6
    out.append(f.reshape(n, 4, 8, 4, 8, 3).mean((2, 4)).reshape(n, -1))          # 48
    mx, mn = f.max(3), f.min(3)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    hue = (np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b) + np.pi) / (2 * np.pi)
    w = sat + 1e-3
    out.append(np.stack([np.histogram(h, 8, (0, 1), weights=ww)[0] / ww.sum() for h, ww in zip(hue, w)]))  # 8
    out.append(np.stack([np.histogram(s, 8, (0, 1))[0] / s.size for s in sat]))                           # 8
    gray = f.mean(3)
    gx, gy = np.gradient(gray, axis=2), np.gradient(gray, axis=1)
    mag, ang = np.hypot(gx, gy), (np.arctan2(gy, gx) % np.pi) / np.pi
    out.append(np.stack([np.histogram(a, 8, (0, 1), weights=m)[0] / (m.sum() + 1e-6) for a, m in zip(ang, mag)]))  # 8
    out.append(mag.mean((1, 2))[:, None])                                         # 1
    out.append(np.stack([np.histogram(gr, 4, (0, 1))[0] / gr[0].size for gr in gray]))                   # 4
    return np.concatenate(out, 1).astype(np.float32)


def r18_features(x, device, bs=256):
    import torch
    import torch.nn.functional as F
    from torchvision.models import resnet18, ResNet18_Weights
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    m.fc = torch.nn.Identity()
    m.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            t = torch.from_numpy(x[i:i + bs]).to(device).permute(0, 3, 1, 2).float() / 255.0
            t = F.interpolate(t, size=128, mode="bilinear", align_corners=False)
            outs.append(m((t - mean) / std).float().cpu().numpy())
    return np.concatenate(outs).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar", type=Path, default=ROOT.parent / "brand_new_pearl/data")
    ap.add_argument("--split", type=Path, default=ART / "router6_hpc128_v1/development/split.json")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for which in ("dev", "test"):
        x, labels, role = load_images(which, a.cifar, a.split)
        cx = np.load(ART / f"cx_pc_v1/{which}.npz")
        assert (cx["labels"] == labels).all() and (cx["role"] == role).all(), f"{which}: order differs from cx_pc_v1"
        np.savez(OUT / f"feats_{which}.npz", hand=hand_features(x), r18in=r18_features(x, a.device),
                 labels=labels, role=role)
        print("wrote", OUT / f"feats_{which}.npz", len(labels))


if __name__ == "__main__":
    main()
