"""Error-based clusters, step 2: trained cluster routers on the 9-model bank (PC), routers_v2.py protocol.

Targets: error clusters fitted on development 8k with each image's TRUE per-model correctness / true-class probability
(the same clusterings as error_cluster_oracle.py, fitted on all of dev 8k). Table T[m, k] = model m's accuracy on
cluster k (dev 8k). A head on a frozen backbone (r8w2 = ResNet8x2, tiny = TinyCNN, both class-pretrained on
classifier_train 40k; saved features + max softmax) predicts the cluster from the IMAGE ONLY; scores
E[i, m] = sum_k p[i, k] T[m, k], S = E - E[:, R101] + 1, threshold t = 1 - delta. Everything else (calibration lock
on router_calibration 2k, cheapest within 1 pp of R101, fixed classifiers and the MNv3-L -> R101 cascade family compete,
router cost included, test follow-up, shuffle / random-mix / matched-cascade controls) is routers_v2.py unchanged.
"""
from __future__ import annotations

import shutil
import sys

import numpy as np

from pc_tests import routers_v2 as R2
from pc_tests import error_cluster_oracle as EO

R2.OUT = R2.ART / "cluster_routers" / "error_clusters" / "routers"
R2.BACKBONES = ("r8w2", "tiny")
GROUPS = ("bin-km-8", "bin-hamming-12", "bin-pattern", "soft-km-8", "rel-km-5", "rel-km-12")


def targets(D):
    lab, dev = D.labels["dev"], D.dev
    C = D.correct["dev"]
    tprob = EO.true_probs(lab)
    bank = list(range(R2.N))
    gr = EO.groupings(bank, C, tprob, D.confs["dev"], dev)
    out = {}
    for name in GROUPS:
        gid, K, _ = gr[name]
        T = np.stack([C[:, dev[gid[dev] == k]].mean(1) for k in range(K)], 1)
        out[f"A-err-{name}"] = dict(kind="A", gid=gid, K=K, table=T)
    return out


R2.targets = targets


def main():
    for d in ("heads", "calibration", "test"):
        (R2.OUT / d).mkdir(parents=True, exist_ok=True)
    rc = R2.OUT / "router_cost.json"
    if not rc.exists():
        shutil.copy(R2.ART / "cluster_routers/v2/routers/router_cost.json", rc)
    stages = sys.argv[1:] or ["heads", "calibrate", "test", "report"]
    for st in stages:
        D = R2.Data()
        {"heads": R2.st_heads, "calibrate": R2.st_calibrate, "test": R2.st_test, "report": R2.st_report}[st](D)
        print("done", st, flush=True)
    md = R2.OUT.parent / "routers_v2.md"
    if md.exists():
        txt = md.read_text(encoding="utf-8").replace(
            "# Cluster routers v2, step 2: trained group routers on the 9-model bank (PC)",
            "# Error-based clusters, step 2: trained cluster routers on the 9-model bank (PC)")
        (R2.OUT.parent / "routers.md").write_text(txt, encoding="utf-8")
        md.unlink()


if __name__ == "__main__":
    main()
