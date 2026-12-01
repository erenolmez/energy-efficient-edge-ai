"""PC timing (RTX 2060, real serving loop) of the cluster-router locks that are non-fallback AND cheaper than the
cascade lock on calibration (pc_tests/cluster_routers.py). Same serving loop and measurement as
pc_tests/strengths_router.py st_timing: one request in flight, all 8 classifiers resident, FP16 autocast, median of
`repeats` repeats over the first ~timing_images test images of each B, arms in random order per repeat.

The one-model-per-request cluster policy is exactly the suite's head-batch rule with score columns S (R101 = 1) and
margin = 1 - t, so the existing Executor serves it: the router module outputs 100 backbone logits + 9 scores.
Arms per B: fixed ResNet101, the cascade lock when it routes, and per (objective, backbone) the qualifying lock with the
largest calibration saving (duplicates merged).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from pc_tests import pc_full_pipeline as P
from pc_tests import strengths_router as S
from pc_tests import strengths_tiny as ST
from pc_tests.cluster_routers import NONREF, assign
from hpc.a40_routers2 import head_net
from hpc.router_suite import Executor, measure_serial
from hpc.a40_serving import summarize_times, log

REF, MNL = P.REF, P.MNL
RUN = P.REPO / "artifacts" / "cluster_routers" / "routers_v1"


def cluster_net(net, head, kind, table=None):
    import torch
    from torch import nn

    class Fused(nn.Module):
        def __init__(self):
            super().__init__()
            self.net, self.head = net, head
            if table is not None:
                self.register_buffer("T", torch.tensor(np.asarray(table, np.float32)))       # 8 x K

        def forward(self, x):
            h = self.net.features(x)
            lg = self.net.fc(h)
            c = lg.softmax(1).max(1, keepdim=True).values
            o = self.head(torch.cat([h, c], 1)).float()
            n = len(x)
            s = torch.full((n, 9), -10.0, device=x.device)
            if kind == "B":
                s[:, :8] = 1.0
                s[:, NONREF] = o.view(n, 7, 2).softmax(2)[:, :, 1]
            else:
                E = o.softmax(1) @ self.T.t()
                s[:, :8] = E - E[:, REF:REF + 1] + 1.0
            return torch.cat([lg.float(), s], 1)

    return Fused()


class CRun(S.SRun):
    def __init__(self, a, locks, keys):
        super().__init__(a, locks)
        self.locks, self.keys = locks, keys
        self._cr = None

    def routers(self):
        if self._cr is None:
            import torch
            meta = json.loads((RUN / "heads" / "heads.json").read_text())
            bbs = {"r8w2": self.router(), "tiny": ST.tiny_backbone(self.locks, "pre40k")}
            rs = {}
            for k in self.keys:
                bb, head = k.split("/")
                ck = torch.load(RUN / "heads" / f"{bb}_{head}.pt", map_location="cpu", weights_only=False)
                dim = bbs[bb].dim
                if head.startswith("B"):
                    h = head_net(dim, hidden=64, outputs=14)
                    h.load_state_dict(ck["state"])
                    rs[k] = cluster_net(bbs[bb], h.cuda().eval(), "B").cuda().eval()
                else:
                    K = meta["heads"][k]["K"]
                    h = head_net(dim, hidden=64, outputs=K)
                    h.load_state_dict(ck["state"])
                    rs[k] = cluster_net(bbs[bb], h.cuda().eval(), "A", ck["table"]).cuda().eval()
            self._cr = rs
        return self._cr

    def sexec(self):
        if getattr(self, "_sex", None) is None:
            from types import SimpleNamespace
            g, rs = self.gpu(), self.routers()
            be = SimpleNamespace(stream=g.stream, prep128=g.prep128, prep32=g.prep32, bank=lambda j, x: g.nets[j](x),
                                 router=lambda key, x32: rs[key](x32))
            self._sex = Executor(be, REF, MNL, P.MAXB)
        return self._sex


def arms_from_lock():
    lock = json.loads((RUN / "calibration" / "lock.json").read_text())["locked"]
    arms = {}
    for b in P.BATCHES:
        best = {}
        for k, L in lock.items():
            if L["batch"] != b or not L.get("beats_cascade_lock"):
                continue
            g = (L["objective"], L["router"])
            if g not in best or L["chosen"]["saving_pct"] > best[g][1]["chosen"]["saving_pct"]:
                best[g] = (k, L)
        if not best:
            continue
        A = {"fixed ResNet101": dict(family="fixed", model=REF, name="fixed ResNet101")}
        for o in ("latency", "energy"):
            c = lock[f"cascade|{b}|{o}"]["chosen"]
            if c["policy"]["family"] == "cascade":
                p = c["policy"]
                A[f"cascade lock ({p['name']})"] = dict(family="cascade", first=MNL, t=p["t"], name=p["name"])
        for (o, bb), (k, L) in best.items():
            p = L["chosen"]["policy"]
            key = f"{p['backbone']}/{p['head']}"
            nm = f"{key} {p['family']} {p['name']}"
            A[nm] = dict(family="head-batch", router=key, margin=round(1 - p["t"], 6), order=p["order"], name=nm,
                         cluster=dict(head=p["head"], backbone=p["backbone"], t=p["t"], family=p["family"]),
                         locked_for=A.get(nm, {}).get("locked_for", []) + [o])
        arms[b] = A
    return arms


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--locks", type=Path, default=P.REPO / "pc_locks")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--timing-images", type=int, default=2048)
    p.add_argument("--min-seconds", type=float, default=2.0)
    p.add_argument("--warmup-seconds", type=float, default=0.5)
    a0 = p.parse_args(argv)
    out = RUN / "timing"
    a = argparse.Namespace(
        output=out, split=P.MAIN / "artifacts" / "router6_hpc128_v1" / "development" / "split.json",
        bank_json=P.MAIN / "artifacts" / "router6_hpc128_v1" / "development" / "bank.json",
        bank_dir=P.MAIN / "pc_tests" / "model_pipeline" / "artifacts" / "imagenet128_hpc",
        cifar=P.MAIN.parent / "brand_new_pearl" / "data", draws=30, boot=1000, cost_seconds=0.3, seed=0,
        repeats=a0.repeats, timing_images=a0.timing_images, min_seconds=a0.min_seconds, warmup_seconds=a0.warmup_seconds)
    out.mkdir(parents=True, exist_ok=True)
    arms = arms_from_lock()
    P.write(out / "arms.json", {str(b): A for b, A in arms.items()})
    keys = sorted({pol["router"] for A in arms.values() for pol in A.values() if pol["family"] == "head-batch"})
    R = CRun(a, a0.locks, keys)
    if not R.done("calibrate"):
        R.mark("calibrate", note="cluster-router locks: artifacts/cluster_routers/routers_v1/calibration/lock.json")
    g = R.gpu(); torch = g.torch
    images, labels, _, _ = R.data("test")
    bank = np.load(P.REPO / "artifacts" / "strengths_v1" / "pass" / "test.npz")
    assert (bank["preds"][REF] == labels).mean() > 0.8
    scores = {bb: dict(np.load(RUN / "scores" / f"{bb}_test.npz")) for bb in ("r8w2", "tiny")}
    ex = R.sexec()
    R.prewarm()
    with R.ctx():
        raw = torch.from_numpy(np.ascontiguousarray(images[:P.MAXB])).cuda()
        for b in P.BATCHES:
            for m in R.routers().values():
                m(g.prep32(raw[:b]))
        g.stream.synchronize()
    path = out / "timing.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line); done.add((r["batch"], r["arm"], r["repeat"]))
    for b, A in arms.items():
        bt = P.stream_for(R, len(labels), b)[:max(1, a.timing_images // b)]
        nb = len(bt)
        host = torch.from_numpy(np.ascontiguousarray(images[bt.reshape(-1)])).pin_memory()
        raw_dev = torch.empty((b, 32, 32, 3), dtype=torch.uint8, device="cuda")
        names = list(A)

        def load(i):
            raw_dev.copy_(host[i * b:(i + 1) * b], non_blocking=True)
            return raw_dev

        for rep in range(a.repeats):
            order = list(range(len(names)))
            np.random.default_rng([a.seed, b, rep]).shuffle(order)
            for o_ in order:
                nm = names[o_]
                pol = A[nm]
                if (b, nm, rep) in done:
                    continue
                step = lambda i, pol=pol: ex.serve(pol, load(i), b)
                with R.ctx():
                    times, e, served = measure_serial(step, nb, b, g.energy, a.min_seconds, a.warmup_seconds)
                row = summarize_times(times, e, b * len(times))
                row.update(batch=b, arm=nm, repeat=rep, timed_requests=nb,
                           served_accuracy=100 * float((served == labels[bt]).mean()))
                if pol["family"] == "head-batch":
                    c = pol["cluster"]
                    lab = assign(scores[c["backbone"]][c["head"]], pol["order"], c["t"], bt, "batch")
                    row["served_vs_offline_mismatch"] = int((served != bank["preds"][lab, bt]).sum())
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, default=float) + "\n"); f.flush(); os.fsync(f.fileno())
                log(event="timing", batch=b, arm=nm, repeat=rep, median_ms=row.get("median_ms"))
    print("timing done")


if __name__ == "__main__":
    sys.exit(main())
