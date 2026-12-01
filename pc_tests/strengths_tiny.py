"""Strengths heads (pairwise 28-pair, cheapest-correct 8-way; batch and sub-batch policies) on TinyCNN backbones,
same protocol as pc_tests/strengths_router.py (heads on development 8k with early stopping, lock on router_calibration
2k within 1 pp of ResNet101, test 10k as a follow-up comparison).

Backbones (frozen, from pc_locks):
  pre40k  TinyCNN class-pretrained on classifier_train 40k (tinycnn-pre40k-s42.pt): like-for-like with ResNet8x2
  e2e8k   TinyCNN trained end to end on development-8k correctness labels (ablation.pt 'tinycnn-e2e-dev8k'); its 8
          correctness logits are padded to 100 columns so the router layout stays (100 logits + 9 scores)
Head input = 48-d pooled features + max softmax of the backbone's own fc output (as for ResNet8x2).
Bank costs: the PC cost table measured in artifacts/strengths_v1 today; router costs measured fresh here.
Stages: pass_dev, heads, router_dev, router_cost, calibrate, pass_test, router_test, offline [, timing, report].
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

from pc_tests import pc_full_pipeline as P
from pc_tests import strengths_router as S
from hpc import router_ablation as RA
from hpc.a40_serving import log


def tiny_backbone(locks, which):
    import torch
    from torch import nn
    if which == "pre40k":
        net = RA.tiny_net()
        net.load_state_dict(torch.load(locks / "tinycnn-pre40k-s42.pt", map_location="cpu", weights_only=False)["state"])
        return net.cuda().eval()
    base = RA.tiny_net(outputs=8)
    base.load_state_dict(torch.load(locks / "ablation.pt", map_location="cpu", weights_only=False)["tinycnn-e2e-dev8k"])

    class Pad(nn.Module):
        def __init__(self):
            super().__init__()
            self.base, self.dim = base, base.dim

        def features(self, x):
            return self.base.features(x)

        def fc(self, h):
            o = self.base.fc(h)
            return torch.cat([o, o[:, :1].expand(-1, 92) * 0 - 30.0], 1)   # padded columns never win the softmax

        def forward(self, x):
            return self.fc(self.features(x))

    return Pad().cuda().eval()


class TRun(S.SRun):
    def __init__(self, a, locks, which):
        super().__init__(a, locks)
        self.which, self.locks = which, locks
        self.r_ck = locks / ("tinycnn-pre40k-s42.pt" if which == "pre40k" else "ablation.pt")   # the backbone's file
        self.head_path = a.output / "no_head"           # no ResNet8x2 head in this run
        self._bb = None

    def router(self):
        if self._bb is None:
            self._bb = tiny_backbone(self.locks, self.which)
        return self._bb

    def fused(self):
        return None


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", choices=("pre40k", "e2e8k"), required=True)
    p.add_argument("--locks", type=Path, default=P.REPO / "pc_locks")
    p.add_argument("--cost-from", type=Path, default=P.REPO / "artifacts" / "strengths_v1" / "cost_table.json")
    p.add_argument("--until", default="offline")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--timing-images", type=int, default=2048)
    a0 = p.parse_args(argv)
    out = P.REPO / "artifacts" / f"strengths_tiny_{a0.backbone}"
    a = argparse.Namespace(
        output=out, split=P.MAIN / "artifacts" / "router6_hpc128_v1" / "development" / "split.json",
        bank_json=P.MAIN / "artifacts" / "router6_hpc128_v1" / "development" / "bank.json",
        bank_dir=P.MAIN / "pc_tests" / "model_pipeline" / "artifacts" / "imagenet128_hpc",
        cifar=P.MAIN.parent / "brand_new_pearl" / "data", draws=30, boot=1000, cost_seconds=0.3, seed=0,
        repeats=a0.repeats, timing_images=a0.timing_images, min_seconds=2.0, warmup_seconds=0.5)
    out.mkdir(parents=True, exist_ok=True)
    R = TRun(a, a0.locks, a0.backbone)
    if not R.done("cost"):
        t = json.loads(a0.cost_from.read_text())
        for k in t.pop("strength_routers", []):
            t["first"].pop(k, None)
        P.write(out / "cost_table.json", t)
        R.mark("cost", copied_from=str(a0.cost_from))
    stages = [("pass_dev", lambda: P.st_pass(R, "dev")), ("heads", lambda: S.st_heads(R)),
              ("router_dev", lambda: S.st_router_pass(R, "dev")), ("router_cost", None),
              ("calibrate", lambda: S.st_calibrate(R)), ("pass_test", lambda: P.st_pass(R, "test")),
              ("router_test", lambda: S.st_router_pass(R, "test")), ("offline", lambda: S.st_offline(R)),
              ("timing", lambda: S.st_timing(R)), ("report", lambda: S.st_report(R))]
    for st, fn in stages:
        if st == "router_cost":
            S.st_router_cost(R)
        elif not R.done(st):
            log(event="stage", stage=st, backbone=a0.backbone)
            fn()
        if st == a0.until:
            break
    log(event="finished", until=a0.until, backbone=a0.backbone)


if __name__ == "__main__":
    sys.exit(main())
