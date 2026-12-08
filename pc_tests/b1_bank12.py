"""B1 per-image routers on the 12-model bank (bank12), measured A40 costs. Reuses pc_tests/b1_literature.py (patched to N=12).

Bank: artifacts/bank12_v1/bank12_dev.npz (12 models: resnet18/34/50/101, mobilenetv3_small/large, efficientnet_b0, shufflenetv2_x1_0,
convnext_atto, convnext_femto, lcnet_075, mobilevit_s; dev logits from the CPU (PIL-resize, torch fp32) pass). Reference / fallback =
ResNet101 (best fixed classifier on the calibration 2k: 88.30%).
Costs: artifacts/bank12_v1/a40_v1/costs_pipeline.json, variant trt_fp16, level pipeline (pinned uint8 32 px batch, H2D, GPU resize +
normalise, model, argmax, class-id readback), A40, B1 latency_ms and energy_mj_per_image. Router first-stage charge = 14% of the
fixed-R101 cost of the same objective at B1 (the measured A40 router: 0.11-0.13 ms on a 0.89 ms R101 call; applied to energy too).
Routing to model m costs charge + pipeline cost of m (the shared upload/resize is counted again: conservative).

Test: the official 10k predictions of the twelve checkpoints are produced on the HPC (eeai-bankx/pc_tests/run_bank12_official.ps1,
GPU resize (antialias) + fp16 autocast) and are opened ONLY by the 'test' stage, after lock.json exists. Which resize the saved dev
logits use: their calibration accuracies equal the 'trt_fp16_gpu' / 'torch_fp32_gpu' columns of a40_v1/accuracy.json (R101 87.95,
EffB0 82.35, R18 83.1), i.e. the GPU-resize path, the same as the official-test script and the A40 timed pipeline. The CPU PIL-resize path
(the one training-time validation used) disagrees with the GPU path on ~4-5% of images for MNv3-L, EffB0, ShuffleNetV2, MobileViT-S
(accuracy shift up to +0.8 pp on calibration; resize_ok False for those four in accuracy.json); it is NOT used here.
Stages: fit, calibrate, newarms, test, report  (see b1_bank12_arms.py for the new arms).
"""
from __future__ import annotations

import json
import sys
import zipfile
import io
from pathlib import Path

import numpy as np

from pc_tests import b1_literature as B

ART = B.ART
OUT = ART / "cluster_routers" / "b1_literature_bank12"
WORK = OUT / "work"
BANK = ART / "bank12_v1"
COSTS = BANK / "a40_v1" / "costs_pipeline.json"
BATCHES = (1, 8, 16, 32, 64, 128)
OBJ = ("latency", "energy")
REF = 3


def find_test_zip():
    zs = sorted((Path(__file__).resolve().parents[2] / "eeai-bankx" / "artifacts" / "bank12_overlap_rank_v1").glob("bank12official_*.zip"))
    return zs[-1] if zs else None


class Data12:
    def __init__(self, selftest=False):
        z = np.load(BANK / "bank12_dev.npz")
        self.names = [str(n) for n in z["names"]]
        self.short = ["R18", "R34", "R50", "R101", "MNv3-S", "MNv3-L", "EffB0", "Shuf", "CNx-atto", "CNx-femto", "LCNet", "MViT-S"]
        assert self.names[REF] == "resnet101"
        self.n = len(self.names)
        lab = z["labels"].astype(int)
        role = z["role"].astype(int)
        assert (role[:8000] == 0).all() and (role[8000:] == 1).all()
        self.labels = {"dev": lab}
        self.role = role
        self.dev, self.cal = np.flatnonzero(role == 0), np.flatnonzero(role == 1)
        L = z["logits"].astype(np.float32)
        lp = L - L.max(2, keepdims=True)
        lp = lp - np.log(np.exp(lp).sum(2, keepdims=True))
        pt = np.exp(np.take_along_axis(lp, lab[None, :, None], 2)[:, :, 0])
        self.correct = {"dev": L.argmax(2) == lab[None]}
        self.ptrue = {"dev": pt.astype(np.float32)}
        lg = np.log(np.clip(pt, 1e-4, 1.0))
        self.lmarg = {"dev": np.clip(lg - lg[REF][None], -6, 6).astype(np.float32)}
        zt = np.load(ART / "cx_pc_v1/test.npz")
        self.labels["test"] = zt["labels"].astype(int)
        zd = np.load(ART / "cx_pc_v1/dev.npz")
        assert (zd["labels"] == lab).all() and (zd["role"] == role).all()
        self.correct["test"] = None
        self.test_source = None
        if selftest:
            self.correct["test"] = self.correct["dev"].copy()
            self.labels["test"] = lab.copy()
            self.test_source = "SELFTEST (calibration/dev data standing in for test)"
        else:
            zp = find_test_zip()
            if zp is not None:
                self.load_test_zip(zp)
        # costs (A40, trt_fp16 pipeline)
        c = json.loads(COSTS.read_text())
        rows = [r for r in c["rows"] if r["variant"] == "trt_fp16" and r["level"] == "pipeline"]
        self.pipe = {o: np.zeros((self.n, len(BATCHES))) for o in OBJ}
        for r in rows:
            m, b = self.names.index(r["model"]), BATCHES.index(r["batch"])
            self.pipe["latency"][m, b] = r["latency_ms"]
            self.pipe["energy"][m, b] = r["energy_mj_per_image"] * r["batch"]      # per request (mJ)
        assert (self.pipe["latency"] > 0).all() and (self.pipe["energy"] > 0).all()
        # interface expected by b1_literature: sub[o][model, 1] = cost of a B1 call
        self.sub = {o: np.stack([np.zeros(self.n), self.pipe[o][:, 0]], 1) for o in OBJ}
        self.rcost = {bb: {"1": [float(B.A40_SHARE * self.pipe["latency"][REF, 0]), float(B.A40_SHARE * self.pipe["energy"][REF, 0])]}
                      for bb in B.BBS}
        # difficulty proxy for the shuffle control: ResNet8x2 max-softmax confidence (R101 logits are not saved for the test split)
        self.conf_ref = {"dev": np.load(ART / "strengths_v1/pass/dev.npz")["rconf"].astype(float),
                         "test": np.load(ART / "strengths_v1/pass/test.npz")["rconf"].astype(float)}

    def load_test_zip(self, zp):
        with zipfile.ZipFile(zp) as zf:
            preds, labels = [], None
            for nm in sorted(zf.namelist()):
                a = np.load(io.BytesIO(zf.read(nm)), allow_pickle=True)
                preds.append((str(a["arch"]), a["pred"].astype(int)))
                labels = a["labels"].astype(int)
        assert [p[0] for p in preds] == self.names, [p[0] for p in preds]
        assert (labels == self.labels["test"]).all()
        self.correct["test"] = np.stack([p[1] == labels for p in preds])
        self.test_source = str(zp)

    # --- interface used by b1_literature
    def fixed(self, j, b, o):
        return float(self.pipe[o][j, BATCHES.index(b)] / (b if o == "energy" and False else 1))

    def order(self, b, o):
        return [int(j) for j in np.argsort([self.fixed(j, b, o) for j in range(self.n)], kind="stable")]

    def charge(self, o, bb, mode):
        return B.A40_SHARE * self.pipe[o][REF, 0]

    def cost_vec(self, o, charge):
        return charge + self.sub[o][:, 1]

    def feats(self, bb, split):
        z = np.load(ART / ("strengths_v1/pass" if bb == "r8w2" else "strengths_tiny_pre40k/pass") / f"{split}.npz")
        return z["feats"].astype(np.float32), z["rconf"].astype(np.float32)


def patch(D):
    B.N, B.REF = D.n, REF
    B.NAMES = D.short
    B.OUT, B.WORK = OUT, WORK
    B.R2.OBJ = {"latency": 0, "energy": 1}
    return D


def main():
    sts = sys.argv[1:] or ["fit", "calibrate", "test"]
    selftest = "--selftest" in sts
    sts = [s for s in sts if s != "--selftest"]
    D = patch(Data12(selftest=selftest))
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    import os
    for st in sts:
        if st == "fit":
            for seed in [int(v) for v in os.environ.get("B1_SEEDS", "42,43,44").split(",")]:
                for bb in B.BBS:
                    B.st_fit(D, seed, bb)
        elif st == "calibrate":
            B.st_calibrate(D)
        elif st == "test":
            if D.correct["test"] is None:
                sys.exit("bank12 official test predictions not available yet (run eeai-bankx/pc_tests/run_bank12_official.ps1)")
            B.st_test(D)
        B.log("done", st)


if __name__ == "__main__":
    main()
