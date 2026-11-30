"""Phase dump (one GPU job, about 15 min): logits of the eight verified bank checkpoints and MobileNetV3-Large
intermediate features, through the timed GPU preprocessing pipeline, PyTorch FP32.

  <out>/bank_devcal.npz   classifier_validation 5k + router_train 3k + router_calibration 2k
  <out>/bank_test.npz     official test 10k (written here once; hpc/cx_offline.py opens it only in --phase heldout,
                          after the calibration lock, and checks its hash against the lock)
Arrays: logits (8, n, 100) float16, labels (n,), role (n,) [0 val, 1 router_train, 2 cal, 3 test],
        anchor_f2 (n, 40), anchor_f4 (n, 112), anchor_pre (n, 1280) float16 (MNv3-L blocks 2/4 pooled, pre-logits).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from hpc import cx_common as C


def run(args):
    import torch
    gpu = C.check_env()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for f in ("bank_devcal.npz", "bank_test.npz"):
        C.require(not (out / f).exists(), f"{out / f} exists; the dump runs once")
    models, receipts = C.load_bank(args.base, C.NAMES)
    models = {k: v.cuda().eval() for k, v in models.items()}
    prep = C.Prep()
    sets = {}
    raw, lab, role, idx = C.role_images(args.base, args.data, C.DEV_ROLES + (C.CAL_ROLE,))
    sets["bank_devcal.npz"] = (raw, lab, role)
    traw, tlab = C.test_images(args.data)
    sets["bank_test.npz"] = (traw, tlab, np.full(len(tlab), C.ROLE_CODES["test"], np.int8))
    summary = dict(gpu=gpu, receipts=receipts, files={})
    for fname, (raw, lab, role) in sets.items():
        n = len(lab)
        logits = np.zeros((8, n, 100), np.float16)
        f2, f4, pre = np.zeros((n, 40), np.float16), np.zeros((n, 112), np.float16), np.zeros((n, 1280), np.float16)
        with torch.inference_mode():
            for a in range(0, n, C.MAX_BATCH):
                x = prep.p128(torch.from_numpy(raw[a:a + C.MAX_BATCH]).cuda())
                for j, nm in enumerate(C.NAMES):
                    if j == C.ANCHOR:
                        lg, (p2, p4), pr = C.mnv3_forward(models[nm], x)
                        f2[a:a + len(x)] = p2.cpu().numpy(); f4[a:a + len(x)] = p4.cpu().numpy()
                        pre[a:a + len(x)] = pr.cpu().numpy()
                    else:
                        lg = models[nm](x)
                    C.require(bool(lg.isfinite().all()), f"non-finite logits {nm}")
                    logits[j, a:a + len(x)] = lg.float().cpu().numpy()
        acc = {C.SHORT[j]: {str(r): 100 * float((logits[j, role == r].argmax(1) == lab[role == r]).mean())
                            for r in np.unique(role)} for j in range(8)}
        C.save_npz(out / fname, logits=logits, labels=lab, role=role, anchor_f2=f2, anchor_f4=f4, anchor_pre=pre)
        summary["files"][fname] = dict(sha256=C.sha256(out / fname), images=n, accuracy_by_role=acc)
        C.log(event="dumped", file=fname, accuracy={k: v for k, v in acc.items()})
    C.write(out / "dump.json", summary)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
