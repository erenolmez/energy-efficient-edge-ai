"""Cluster-router follow-up without ResNet101: bank = R18, R34, R50, MobileViT-S, MNv3-S, MNv3-L, EffB0, ShuffleNetV2.

MobileViT-S (timm mobilevit_s.cvnets_in1k fine-tuned on classifier_train 40k at 128 px, selected on classifier_validation;
logits in artifacts/scratch32_diversity_v1/vit_{dev,test}.npz, same image order and roles as the HPC bank dumps) takes
ResNet101's slot (index 3). It is the best fixed model of this bank on router_calibration 2k (83.15%), so it is the
reference: the 1 pp budget is against it and fallback goes to it.
Costs: PC cost table of strengths_v1 with the ResNet101 entries replaced by an ESTIMATE for MobileViT-S: the measured
ResNet101 entry (latency and energy, fixed and sub-call) times the PC latency ratio t_MobileViT-S(n) / t_ResNet101(n)
timed in pc_tests/vit_cost_ratio.py (random weights, same FP16 settings). Energy is assumed to scale like latency.
No pairwise (pv-sub2) baseline: the saved pairwise head compares against ResNet101 and has no MobileViT-S output.
Runs pc_tests/cluster_oracle.py (step 1) and pc_tests/cluster_routers.py (steps 2-3) on this bank unchanged otherwise.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

from pc_tests import cluster_oracle as CO
from pc_tests import cluster_routers as CR

ART = CR.ART
OUT = ART / "cluster_routers" / "no_r101_vit"
INP = OUT / "inputs"
VIT = ART / "scratch32_diversity_v1"


def build_inputs():
    INP.mkdir(parents=True, exist_ok=True)
    for s in ("dev", "test"):
        cx, v = np.load(ART / f"cx_pc_v1/{s}.npz"), np.load(VIT / f"vit_{s}.npz")
        assert (cx["labels"] == v["labels"]).all() and (cx["role"] == v["role"]).all(), "MobileViT-S order differs"
        assert str(v["names"][0]).startswith("mobilevit_s")
        lg = cx["logits"].copy()
        lg[3] = v["logits"][0]
        np.savez(INP / f"cx_{s}.npz", logits=lg, labels=cx["labels"], role=cx["role"])
        b = np.load(ART / f"strengths_v1/pass/{s}.npz")
        preds, confs = b["preds"].copy(), b["confs"].copy()
        L = v["logits"][0].astype(np.float32)
        p = np.exp(L - L.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        preds[3], confs[3] = L.argmax(1), p.max(1)
        np.savez(INP / f"{s}.npz", preds=preds, confs=confs)
    (INP / "cx").mkdir(exist_ok=True)
    for s in ("dev", "test"):
        (INP / "cx" / f"{s}.npz").write_bytes((INP / f"cx_{s}.npz").read_bytes())
        (INP / f"cx_{s}.npz").unlink()
    t = json.loads((ART / "strengths_v1/cost_table.json").read_text())
    r = json.loads((OUT / "vit_cost_ratio.json").read_text())["ratio_interp"]
    for b in map(str, CO.BATCHES):
        t["first"]["3"][b] = [x * r[b] for x in t["first"]["3"][b]]
        t["first"]["fixed3"][b] = [x * r[b] for x in t["first"]["fixed3"][b]]
    t["sub"]["3"] = [None] + [[x * r[str(n)] for x in t["sub"]["3"][n]] for n in range(1, 129)]
    t["note"] += "; index 3 = MobileViT-S ESTIMATE (ResNet101 entry x PC latency ratio, pc_tests/vit_cost_ratio.py)"
    (INP / "cost_table.json").write_text(json.dumps(t))


def rename(md):
    for a, b in (("ResNet101", "MobileViT-S (ref)"), ("R101", "MViT-S")):
        md = md.replace(a, b)
    return md


def main():
    build_inputs()
    CO.NAMES[3] = "MViT-S"                       # shared list object, also used by cluster_routers
    sys.argv = ["cluster_oracle", "--cx-dev", str(INP / "cx" / "dev.npz"), "--pass-dev", str(INP / "dev.npz"),
                "--cost", str(INP / "cost_table.json"), "--out", str(OUT)]
    CO.main()
    CR.CX_DIR, CR.BANK_DIR, CR.COST_PATH, CR.PV = INP / "cx", INP, INP / "cost_table.json", False
    CR.main(["--out", str(OUT / "routers"), "--stages", "heads", "calibrate", "test", "report"])
    for f in (OUT / "oracle.md", OUT / "routers" / "routers.md"):
        f.write_text(rename(f.read_text(encoding="utf-8")), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
