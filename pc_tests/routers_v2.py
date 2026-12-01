"""Cluster routers v2, step 2: trained group routers on the 9-model bank (PC, RTX 2060).

Bank (9): the eight 128 px HPC checkpoints + MobileViT-S (index 8, logits in artifacts/scratch32_diversity_v1).
Reference / fallback = ResNet101 (best fixed on router_calibration 2k: 84.45% vs MobileViT-S 83.15%).
MobileViT-S costs are ESTIMATES (ResNet101 entry x PC latency ratio, as in cluster_v2_oracle.py).

Groupings (targets fitted on development 8k = classifier_validation 5k + router_train 3k):
  A-semantic3 / A-semantic7 / A-superclass20   class -> hand-made / CIFAR coarse group (cluster_v2_groups.py)
  A-vis-r18in-5 / A-vis-r18in-10 / A-vis-hand-10   image -> k-means cluster id (cluster_v2_oracle.kmeans_groups,
                                                   fitted on development 8k features from cluster_v2_feats.py)
  B-class-d{d} / B-stable-d{d}                  per model m != R101: is the image's class in m's good set
                                                {c: acc_m(c) >= acc_R101(c) - d} (B-stable: also on both
                                                class-stratified halves of development 8k), d in 0 / 0.02 / 0.05
Backbones (frozen; every head = the existing MLP head, hidden 64, inputs features + one confidence column):
  r8w2        ResNet8x2 class-pretrained on classifier_train 40k (saved features + max softmax)
  tiny        TinyCNN class-pretrained on classifier_train 40k (saved features + max softmax)
  mnv3s-b1    MobileNetV3-Small HPC 128 px checkpoint truncated after timm blocks[1] (= torchvision features[3]),
              24-d global-average-pooled, confidence column 0
  mnv3s-b2    same, truncated after timm blocks[2] (= torchvision features[6]), 40-d
  mnv3s-full  full MobileNetV3-Small, 1024-d pre-logits + its max softmax. Upper reference: costs a whole classifier
              pass, which is reused when the policy sends images to MNv3-S (that sub-call is then free).
Heads: trained on development 8k, 15% held out for early stopping, seed 42 (strengths_router.train_ce_head).
Scores: A heads  E[i,m] = sum_k p[i,k] T[m,k] (T = per-group accuracy on development 8k), S = E - E[:,R101] + 1,
                 threshold t = 1 - delta (delta grid 0 .. 0.30)
        B heads  S[i,m] = P(member), S[:,R101] = 1, threshold grid 0.30 .. 1.0
Policies (cost order of this B and objective): sub = per image cheapest m with S >= t (per-model sub-batches when
B > 1); batch = one model per request, cheapest m with mean_request S >= t (coverage), B >= 8.
Lock on router_calibration 2k (30 random request draws per B): cheapest setting with accuracy >= R101 - 1 pp; fixed
classifiers compete; a fixed winner is a FALLBACK (the cheapest routed setting in budget is still evaluated as
'forced'). Router cost INCLUDED: each backbone + head timed on the PC (Executor._first, FP16 autocast, B1-B128).
Test 10k afterwards as a follow-up comparison (seen before): gap vs R101 [95% CI], shares, predicted saving incl.
router, random mix of the same choices, difficulty-matched shuffle control, MNv3-L->R101 cascade at matched share.
Stages: feats, cost, heads, calibrate, test, report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from pc_tests import pc_full_pipeline as P
from pc_tests import strengths_router as SR
from pc_tests import strengths_tiny as ST
from pc_tests.cluster_oracle import stratified_folds
from pc_tests.cluster_v2_groups import semantic_groups, fine_names
from pc_tests.cluster_v2_oracle import kmeans_groups
from pc_tests.shuffle_control import control
from hpc.a40_cascades import boot_ci, lock_choice, accuracy_and_random, BUDGET_PP
from hpc.a40_serving import make_stream, log
from hpc.a40_routers2 import head_net
from hpc.router_suite import Executor

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ART / "cluster_routers" / "v2" / "routers"
CIFAR = ROOT.parent / "brand_new_pearl" / "data"
NAMES = ["R18", "R34", "R50", "R101", "MNv3-S", "MNv3-L", "EffB0", "Shuf", "MViT-S"]
N, REF, MNL, MNS, VIT = 9, 3, 5, 4, 8
NONREF = [j for j in range(N) if j != REF]
BATCHES = (1, 8, 16, 32, 64, 128)
OBJ = {"latency": 0, "energy": 1}
BACKBONES = ("r8w2", "tiny", "mnv3s-b1", "mnv3s-b2", "mnv3s-full")
A_GROUPS = ("semantic3", "semantic7", "superclass20", "vis-r18in-5", "vis-r18in-10", "vis-hand-10")
B_DELTAS = (0.0, 0.02, 0.05)
T_GRID = [round(x, 3) for x in np.arange(0.30, 1.0001, 0.01)] + [1.001]
D_GRID = [round(x, 4) for x in np.arange(0.0, 0.30001, 0.005)]
CASCADE_SHARES = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]
CAL_DRAWS = 30
LOCKS = ROOT / "pc_locks"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jdump(p, v):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(v, indent=1, default=float))


# ------------------------------------------------------------------ GPU side (bank resident, routers as modules)

def make_run():
    a = argparse.Namespace(
        output=OUT / "run", split=P.MAIN / "artifacts/router6_hpc128_v1/development/split.json",
        bank_json=P.MAIN / "artifacts/router6_hpc128_v1/development/bank.json",
        bank_dir=P.MAIN / "pc_tests/model_pipeline/artifacts/imagenet128_hpc", cifar=CIFAR, draws=30, boot=1000,
        cost_seconds=0.3, seed=0)
    a.output.mkdir(parents=True, exist_ok=True)
    return SR.SRun(a, LOCKS)


def backbone_module(R, bb, head=None):
    """Module x32 (prep32 output) -> (features, conf) or, with a head, 100 dummy logits + 9 scores (timing)."""
    import torch
    from torch import nn
    import torch.nn.functional as F
    g = R.gpu()
    if bb == "r8w2":
        net = R.router()
    elif bb == "tiny":
        net = ST.tiny_backbone(LOCKS, "pre40k")
    else:
        net = g.nets[MNS]

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.net, self.head = net, head

        def feats(self, x32):
            if bb in ("r8w2", "tiny"):
                h = self.net.features(x32)
                return h, self.net.fc(h).float().softmax(1).max(1).values
            # exact prep128 from the normalised 32 px input (undo prep32, then the bank's resize + rounding)
            raw = (x32 * g.sd + g.mu) * 255
            y = F.interpolate(raw, size=(128, 128), mode="bilinear", align_corners=False)
            x = ((y.round_().clamp_(0, 255).div_(255) - g.mu) / g.sd).contiguous(memory_format=torch.channels_last)
            m = self.net
            if bb == "mnv3s-full":
                h = m.forward_head(m.forward_features(x), pre_logits=True)
                return h, m.classifier(h).float().softmax(1).max(1).values
            h = m.bn1(m.conv_stem(x))
            for i in range(2 if bb == "mnv3s-b1" else 3):
                h = m.blocks[i](h)
            h = h.mean((2, 3))
            return h, torch.zeros(len(h), device=h.device, dtype=h.dtype)

        def forward(self, x32):
            h, c = self.feats(x32)
            o = self.head(torch.cat([h.float(), c.float()[:, None]], 1)).float()
            n = len(x32)
            s = torch.ones((n, 9), device=x32.device)
            s[:, :8] = o[:, :8].sigmoid()
            return torch.cat([torch.zeros((n, 100), device=x32.device), s], 1)

    return M().cuda().eval()


FEAT_DIM = {"r8w2": 128, "tiny": 48, "mnv3s-b1": 24, "mnv3s-b2": 40, "mnv3s-full": 1024}


def st_feats(R, split):
    """MNv3-S features (dev; test only after the calibration lock exists)."""
    g = R.gpu(); torch = g.torch
    images, labels, _, _ = R.data(split)
    cx = np.load(ART / f"cx_pc_v1/{split}.npz")
    assert (cx["labels"] == labels).all(), "image order differs from cx_pc_v1"
    host = torch.from_numpy(np.ascontiguousarray(images)).pin_memory()
    for bb in ("mnv3s-b1", "mnv3s-b2", "mnv3s-full"):
        f = OUT / "feats" / f"{bb}_{split}.npz"
        if f.exists():
            continue
        m = backbone_module(R, bb)
        H, C = [], []
        with R.ctx():
            for a in range(0, len(images), P.MAXB):
                x32 = g.prep32(host[a:a + P.MAXB].cuda(non_blocking=True))
                h, c = m.feats(x32)
                H.append(h.float().cpu().numpy()); C.append(c.float().cpu().numpy())
            g.stream.synchronize()
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, feats=np.concatenate(H), rconf=np.concatenate(C))
        log(event="feats", backbone=bb, split=split)
    # sanity: full MNv3-S through this path agrees with the bank pass
    m = backbone_module(R, "mnv3s-full")
    with R.ctx():
        x32 = g.prep32(host[:1024].cuda())
        p = torch.cat([m.net.classifier(m.feats(x32[i:i + 128])[0]).argmax(1) for i in range(0, 1024, 128)])
        g.stream.synchronize()
    bank = np.load(ART / f"strengths_v1/pass/{split}.npz")["preds"][MNS][:1024]
    agree = float((p.cpu().numpy() == bank).mean())
    log(event="mnv3s_agreement", split=split, agree=agree)
    assert agree > 0.98, agree
    return agree


def st_cost(R):
    """First-stage cost of every router backbone + a 16-output head (largest head; head size is negligible)."""
    path = OUT / "router_cost.json"
    if path.exists():
        return
    g = R.gpu(); torch = g.torch
    mods = {bb: backbone_module(R, bb, head_net(FEAT_DIM[bb], hidden=64, outputs=16).cuda().eval()) for bb in BACKBONES}
    from types import SimpleNamespace
    be = SimpleNamespace(stream=g.stream, prep128=g.prep128, prep32=g.prep32, bank=lambda j, x: g.nets[j](x),
                         router=lambda key, x32: mods[key](x32))
    ex = Executor(be, P.REF, P.MNL, P.MAXB)
    raw_dev = torch.from_numpy(np.ascontiguousarray(R.data("dev")[0][:P.MAXB])).cuda()
    R.prewarm()
    with R.ctx():
        for b in BATCHES:
            for m in mods.values():
                m(g.prep32(raw_dev[:b]))
        g.stream.synchronize()
    table = {}
    for bb in BACKBONES:
        for b in BATCHES:
            table.setdefault(bb, {})[str(b)] = P.window(R, lambda bb=bb, b=b: ex._first(bb, raw_dev[:b], None, b), 1.0, 0.2)
        log(event="router_cost", backbone=bb, **{str(b): round(table[bb][str(b)][0], 3) for b in BATCHES})
    for d in table.values():
        ratio = [r[1] / r[0] for r in d.values() if r[1]]
        for r in d.values():
            if not r[1] and ratio:
                r[1] = r[0] * float(np.median(ratio))
    jdump(path, dict(note="PC RTX 2060, FP16 autocast, Executor._first (prep32 + backbone + head + host copy + sync); "
                          "per request [median ms, mean mJ]; MNv3-S backbones include the 128 px resize",
                     gpu=g.gpu, first=table))


# ------------------------------------------------------------------ data / costs

class Data:
    def __init__(self):
        cd, ct = np.load(ART / "cx_pc_v1/dev.npz"), np.load(ART / "cx_pc_v1/test.npz")
        self.labels = {"dev": cd["labels"].astype(int), "test": ct["labels"].astype(int)}
        self.role = cd["role"].astype(int)
        self.dev, self.cal = np.flatnonzero(self.role == 0), np.flatnonzero(self.role == 1)
        self.correct, self.confs = {}, {}
        for s in ("dev", "test"):
            b = np.load(ART / f"strengths_v1/pass/{s}.npz")
            v = np.load(ART / f"scratch32_diversity_v1/vit_{s}.npz")
            assert (v["labels"] == self.labels[s]).all()
            L = v["logits"][0].astype(np.float64)
            pv = np.exp(L - L.max(1, keepdims=True)); pv /= pv.sum(1, keepdims=True)
            preds = np.concatenate([b["preds"], L.argmax(1)[None]], 0)
            self.correct[s] = preds == self.labels[s][None]
            self.confs[s] = np.concatenate([b["confs"].astype(float), pv.max(1)[None]], 0)
        t = json.loads((ART / "strengths_v1/cost_table.json").read_text())
        r = json.loads((ART / "cluster_routers/no_r101_vit/vit_cost_ratio.json").read_text())["ratio_interp"]
        t["first"][f"fixed{VIT}"] = {b: [x * r[b] for x in t["first"][f"fixed{REF}"][b]] for b in map(str, BATCHES)}
        t["sub"][str(VIT)] = [None] + [[x * r[str(n)] for x in t["sub"][str(REF)][n]] for n in range(1, 129)]
        self.table = t
        self.sub = {o: np.array([[0.0] + [t["sub"][str(m)][n][k] for n in range(1, 129)] for m in range(N)])
                    for o, k in OBJ.items()}
        self.rcost = json.loads((OUT / "router_cost.json").read_text())["first"]

    def fixed(self, j, b, o):
        return self.table["first"][f"fixed{j}"][str(b)][OBJ[o]]

    def order(self, b, o):
        return [int(j) for j in np.argsort([self.fixed(j, b, o) for j in range(N)], kind="stable")]

    def feats(self, bb, split):
        if bb == "r8w2":
            z = np.load(ART / f"strengths_v1/pass/{split}.npz")
        elif bb == "tiny":
            z = np.load(ART / f"strengths_tiny_pre40k/pass/{split}.npz")
        else:
            z = np.load(OUT / "feats" / f"{bb}_{split}.npz")
        return z["feats"].astype(np.float32), z["rconf"].astype(np.float32)


def targets(D):
    """name -> dict(kind A: gid per dev image (n,), K, table 9 x K | kind B: good 9 x 100 mask)."""
    lab, dev = D.labels["dev"], D.dev
    names = fine_names(CIFAR / "cifar-100-python")
    sem = semantic_groups(names)
    import pickle
    t = pickle.load(open(CIFAR / "cifar-100-python/test", "rb"), encoding="latin1")
    coarse = np.zeros(100, int)
    coarse[np.asarray(t["fine_labels"])] = np.asarray(t["coarse_labels"])
    sem["superclass20"] = coarse
    fz = np.load(ART / "cluster_routers/v2/feats_dev.npz")
    assert (fz["labels"] == lab).all()
    out = {}
    C = D.correct["dev"]
    for name in A_GROUPS:
        if name in sem:
            gid = sem[name][lab]
        else:
            _, fn, k = name.split("-")
            gid = kmeans_groups(fz[{"r18in": "r18in", "hand": "hand"}[fn]], dev, int(k))
        K = int(gid.max()) + 1
        T = np.stack([C[:, dev[gid[dev] == k]].mean(1) for k in range(K)], 1)
        out[f"A-{name}"] = dict(kind="A", gid=gid, K=K, table=T)

    def cacc(idx):
        A = np.zeros((N, 100))
        for c in range(100):
            A[:, c] = C[:, idx[lab[idx] == c]].mean(1)
        return A

    h1, h2 = stratified_folds(lab, dev, 43)
    A0, A1, A2 = cacc(dev), cacc(h1), cacc(h2)
    good = lambda A, d: A >= A[REF][None] - d - 1e-12
    for d in B_DELTAS:
        g = good(A0, d); g[REF] = True
        out[f"B-class-d{d}"] = dict(kind="B", good=g)
        gs = g & good(A1, d) & good(A2, d); gs[REF] = True
        out[f"B-stable-d{d}"] = dict(kind="B", good=gs)
    return out


# ------------------------------------------------------------------ stage: heads

def st_heads(D):
    import torch
    T = targets(D)
    lab = D.labels["dev"]
    dev_mask = D.role == 0
    meta = dict(heads={}, groupings={})
    for name, t in T.items():
        if t["kind"] == "A":
            meta["groupings"][name] = dict(K=t["K"], table=t["table"].tolist(),
                                           sizes_dev=np.bincount(t["gid"][D.dev], minlength=t["K"]).tolist())
        else:
            meta["groupings"][name] = dict(good_classes={NAMES[j]: int(t["good"][j].sum()) for j in NONREF})
    (OUT / "heads").mkdir(parents=True, exist_ok=True)
    for bb in BACKBONES:
        f, c = D.feats(bb, "dev")
        scores = {}
        for name, t in T.items():
            if t["kind"] == "A":
                head, info = SR.train_ce_head(f, c, t["gid"], t["K"], dev_mask, hidden=64)
            else:
                tgt = t["good"][NONREF][:, lab].T.astype(np.int64)
                head, info = SR.train_ce_head(f, c, tgt, 2, dev_mask, hidden=64)
            S, p = apply_head(head, t, f, c)
            scores[name] = S
            if t["kind"] == "A":
                info["group_acc_cal"] = 100 * float((p.argmax(1) == t["gid"])[D.cal].mean())
                info["majority_cal"] = 100 * float((t["gid"][D.cal] == np.bincount(t["gid"][D.dev]).argmax()).mean())
            else:
                tgt = t["good"][NONREF][:, lab].T
                info["member_acc_cal"] = 100 * float(((p >= 0.5) == tgt)[D.cal].mean())
                info["member_majority_cal"] = 100 * float(np.mean([max(tgt[D.cal][:, i].mean(), 1 - tgt[D.cal][:, i].mean())
                                                                   for i in range(len(NONREF))]))
            meta["heads"][f"{bb}/{name}"] = info
            torch.save(dict(state={k: v.cpu() for k, v in head.state_dict().items()},
                            outputs=int(head.mlp[-1].out_features)), OUT / "heads" / f"{bb}_{name}.pt")
        np.savez_compressed(OUT / "heads" / f"scores_{bb}_dev.npz", **scores)
        log(event="heads", backbone=bb)
    jdump(OUT / "heads" / "heads.json", meta)


def apply_head(head, t, f, c):
    import torch
    with torch.no_grad():
        z = torch.as_tensor(np.concatenate([f, c[:, None]], 1), device="cuda")
        o = head(z)
        if t["kind"] == "A":
            p = o.softmax(1).cpu().numpy()
            E = p @ np.asarray(t["table"]).T
            return E - E[:, [REF]] + 1, p
        p = o.view(len(z), len(NONREF), 2).softmax(2)[:, :, 1].cpu().numpy()
    S = np.ones((len(z), N))
    S[:, NONREF] = p
    return S, p


# ------------------------------------------------------------------ evaluation core

def assign(S, order, t, bt, family):
    if family == "sub":
        ch = np.asarray(order)[(S[:, order] >= t - 1e-9).argmax(1)]
        return ch[bt]
    ok = S[bt].mean(1)[:, order] >= t - 1e-9
    ch = np.asarray(order)[ok.argmax(1)]
    return np.repeat(ch[:, None], bt.shape[1], 1)


def request_costs(D, lab, b, o, bb, family):
    k = OBJ[o]
    sub = D.sub[o].copy()
    if bb == "mnv3s-full":
        sub[MNS] = 0.0                            # MNv3-S already ran as the router: its answers are reused
    first = D.rcost[bb][str(b)][k]
    if family == "batch":
        return first + sub[lab[:, 0], b]
    cnt = np.stack([(lab == m).sum(1) for m in range(N)], 1)
    return first + sub[np.arange(N)[None], cnt].sum(1)


def cascade_costs(D, esc, b, o):
    return D.table["first"][str(MNL)][str(b)][OBJ[o]] + D.sub[o][REF][esc.sum(1)]


def summarize(D, split, lab, bt, cost_req, b, o):
    got = D.correct[split][lab, bt]
    return dict(acc=100 * float(got.mean()), cost=float(cost_req.mean()) / b,
                saving_pct=100 * (1 - float(cost_req.mean()) / D.fixed(REF, b, o)),
                leave_share=100 * float((lab != REF).mean()),
                model_share={NAMES[j]: round(100 * float((lab == j).mean()), 2) for j in range(N) if (lab == j).any()})


def cal_streams(D, b):
    rng = np.random.default_rng([11, b])
    ci = D.cal
    return np.concatenate([ci[make_stream(len(ci), b, rng)[0]] for _ in range(1 if b == 1 else CAL_DRAWS)])


def test_stream(n, b):
    return make_stream(n, b, np.random.default_rng([1, b]), None)[0]


# ------------------------------------------------------------------ stage: calibrate

def st_calibrate(D):
    lock, grid_rows = {}, []
    files = {str(p): sha(p) for p in sorted((OUT / "heads").glob("scores_*_dev.npz"))}
    files[str(OUT / "router_cost.json")] = sha(OUT / "router_cost.json")
    Cd = D.correct["dev"]
    mnl_conf = D.confs["dev"][MNL]
    S_all = {bb: dict(np.load(OUT / "heads" / f"scores_{bb}_dev.npz")) for bb in BACKBONES}
    for b in BATCHES:
        bt = cal_streams(D, b)
        ref_acc = 100 * float(Cd[REF, bt].mean())
        for o in OBJ:
            order = D.order(b, o)
            fixed = [dict(policy=dict(family="fixed", model=j, name=f"fixed {NAMES[j]}"),
                          acc=100 * float(Cd[j, bt].mean()), cost={o: D.fixed(j, b, o) / b}) for j in range(N)]
            casc = []
            for s in CASCADE_SHARES:
                t = float(np.quantile(mnl_conf[D.dev], s))
                esc = mnl_conf[bt] < t
                r = summarize(D, "dev", np.where(esc, REF, MNL), bt, cascade_costs(D, esc, b, o), b, o)
                casc.append(dict(policy=dict(family="cascade", share=s, t=t, name=f"cascade escalate={s}"),
                                 acc=r["acc"], cost={o: r["cost"]}, saving_pct=r["saving_pct"], leave_share=r["leave_share"]))
            cl = lock_choice(casc + fixed, ref_acc, o, BUDGET_PP)
            lock[f"cascade|{b}|{o}"] = dict(router="cascade", head="MNv3-L conf", family="cascade", batch=b, objective=o,
                                           ref_acc=ref_acc, chosen=cl, fallback=cl["policy"]["family"] == "fixed",
                                           forced=lock_choice(casc, ref_acc, o, BUDGET_PP))
            for bb in BACKBONES:
                for key, S in S_all[bb].items():
                    grid = T_GRID if key.startswith("B") else [round(1 - d, 4) for d in D_GRID]
                    for fam in ("sub", "batch"):
                        if fam == "batch" and b == 1:
                            continue
                        cands = []
                        for t in grid:
                            lab = assign(S, order, t, bt, fam)
                            r = summarize(D, "dev", lab, bt, request_costs(D, lab, b, o, bb, fam), b, o)
                            pol = dict(family=fam, backbone=bb, head=key, t=t, order=order,
                                       name=f"t={t}" if key.startswith("B") else f"delta={round(1 - t, 4)}")
                            cands.append(dict(policy=pol, acc=r["acc"], cost={o: r["cost"]}, saving_pct=r["saving_pct"],
                                              leave_share=r["leave_share"], model_share=r["model_share"]))
                            grid_rows.append(dict(backbone=bb, head=key, family=fam, batch=b, objective=o, t=t,
                                                  gap_pp=r["acc"] - ref_acc, saving_pct=r["saving_pct"],
                                                  leave_share=r["leave_share"]))
                        cands = [c for c in cands if c["leave_share"] > 0]
                        ch = lock_choice(cands + fixed, ref_acc, o, BUDGET_PP)
                        lock[f"{bb}/{key}/{fam}|{b}|{o}"] = dict(
                            router=bb, head=key, family=fam, batch=b, objective=o, ref_acc=ref_acc, chosen=ch,
                            fallback=ch["policy"]["family"] == "fixed", forced=lock_choice(cands, ref_acc, o, BUDGET_PP),
                            beats_cascade_lock=(ch["policy"]["family"] != "fixed" and ch["cost"][o] < cl["cost"][o] - 1e-12))
            log(event="calibrated", batch=b, objective=o)
    jdump(OUT / "calibration" / "lock.json", dict(phase="calibration", test_evaluated=False, files=files,
                                                   budget_pp=BUDGET_PP, locked=lock))
    jdump(OUT / "calibration" / "grid.json", grid_rows)


# ------------------------------------------------------------------ stage: test

def test_scores(D):
    import torch
    T = targets(D)
    out = {}
    for bb in BACKBONES:
        f, c = D.feats(bb, "test")
        out[bb] = {}
        for name, t in T.items():
            ck = torch.load(OUT / "heads" / f"{bb}_{name}.pt", map_location="cpu", weights_only=False)
            h = head_net(f.shape[1], hidden=64, outputs=ck["outputs"])
            h.load_state_dict(ck["state"])
            out[bb][name] = apply_head(h.cuda().eval(), t, f, c)[0]
    return out


def matched_cascade(D, share, b, o, bt):
    if share <= 0:
        return None
    tc = float(np.quantile(D.confs["dev"][MNL][D.cal], share))
    esc = D.confs["test"][MNL][bt] < tc
    r = summarize(D, "test", np.where(esc, REF, MNL), bt, cascade_costs(D, esc, b, o), b, o)
    r["gap_pp"] = r["acc"] - 100 * float(D.correct["test"][REF, bt].mean())
    return r


def st_test(D):
    lock = json.loads((OUT / "calibration" / "lock.json").read_text())
    for p, h in lock["files"].items():
        if sha(p) != h:
            sys.exit(f"locked file changed: {p}")
    S = test_scores(D)
    Ct = D.correct["test"]
    n = len(D.labels["test"])
    brng = np.random.default_rng(7)
    rows = []
    for key, L in lock["locked"].items():
        b, o = L["batch"], L["objective"]
        bt = test_stream(n, b)
        ref = Ct[REF, bt]
        arms = [("locked", L["chosen"])]
        if L["fallback"] and L["forced"] is not None and L["forced"]["policy"]["family"] != "fixed":
            arms.append(("forced", L["forced"]))
        for tag, c in arms:
            pol = c["policy"]
            if pol["family"] == "fixed":
                lab = np.full(bt.shape, pol["model"]); cost = np.full(len(bt), D.fixed(pol["model"], b, o))
            elif pol["family"] == "cascade":
                esc = D.confs["test"][MNL][bt] < pol["t"]
                lab = np.where(esc, REF, MNL); cost = cascade_costs(D, esc, b, o)
            else:
                lab = assign(S[pol["backbone"]][pol["head"]], pol["order"], pol["t"], bt, pol["family"])
                cost = request_costs(D, lab, b, o, pol["backbone"], pol["family"])
            r = summarize(D, "test", lab, bt, cost, b, o)
            diff = Ct[lab, bt].astype(float) - ref
            r.update(key=key, arm=tag, router=L["router"], head=L["head"], family=L["family"], batch=b, objective=o,
                     policy=pol["name"], policy_family=pol["family"], fallback=L["fallback"],
                     cal_acc=c["acc"], cal_gap_pp=c["acc"] - L["ref_acc"],
                     cal_saving_pct=100 * (1 - c["cost"][o] * b / D.fixed(REF, b, o)),
                     gap_pp=100 * float(diff.mean()), gap_ci=[100 * v for v in boot_ci(diff, brng, 1000)],
                     beats_cascade_lock=L.get("beats_cascade_lock"))
            if pol["family"] != "fixed" and (lab != REF).any():
                got, exp = control(lab, bt, Ct, D.confs["test"][REF])
                d2 = got - exp
                r["shuffle_added_pp"] = 100 * float(d2.mean())
                r["shuffle_added_ci"] = [100 * v for v in boot_ci(d2, brng, 1000)]
                _, rnd = accuracy_and_random(Ct, bt, lab, pol["family"] in ("batch", "cascade") or b == 1)
                r["random_mix_gap_pp"] = 100 * float(rnd.mean() - ref.mean())
                r["lift_vs_random_mix_pp"] = r["gap_pp"] - r["random_mix_gap_pp"]
                r["matched_cascade"] = (matched_cascade(D, r["leave_share"] / 100, b, o, bt)
                                        if pol["family"] != "cascade" else None)
            rows.append(r)
    jdump(OUT / "test" / "test_rows.json", rows)
    log(event="test_done", rows=len(rows))


# ------------------------------------------------------------------ stage: report

def st_report(D):
    lock = json.loads((OUT / "calibration" / "lock.json").read_text())["locked"]
    rows = json.loads((OUT / "test" / "test_rows.json").read_text())
    meta = json.loads((OUT / "heads" / "heads.json").read_text())
    rc = json.loads((OUT / "router_cost.json").read_text())["first"]
    pct = lambda x: "-" if x is None else f"{x:+.1f}%"
    byk = {}
    for r in rows:
        byk.setdefault(r["key"], {})[r["arm"]] = r
    heads = list(meta["groupings"])
    L = ["# Cluster routers v2, step 2: trained group routers on the 9-model bank (PC)", "",
         "Heads trained on development 8k (15% early-stopping holdout, seed 42); policies locked on router_calibration "
         "2k (cheapest within 1 pp of ResNet101, fixed classifiers and the MNv3-L->R101 cascade family compete, fallback "
         "reported as fallback); test 10k is a follow-up comparison after locking (seen before). Savings are PC "
         "cost-table predictions vs fixed ResNet101 at the same B, ROUTER COST INCLUDED (timed below); MobileViT-S costs "
         "are estimates. vis-* and B targets need no class label at inference; the router predicts them.", "",
         "SUMMARY", ""]
    # ---- summary tables
    for o in OBJ:
        L += [f"## Summary ({o} objective): best lock per B (test gap pp / test saving / family)", "",
              "Cell: routed lock with the largest calibration saving among the two families; 'fb' = both families fell "
              "back to a fixed classifier; '*' = cheaper than the cascade lock on calibration.", "",
              "| grouping | backbone | " + " | ".join(f"B{b}" for b in BATCHES) + " |",
              "|---|---|" + "---|" * len(BATCHES)]
        cas = []
        for b in BATCHES:
            r = byk[f"cascade|{b}|{o}"]["locked"]
            cas.append("fb" if r["fallback"] else f"{r['gap_pp']:+.2f} / {pct(r['saving_pct'])}")
        L.append("| cascade MNv3-L->R101 | - | " + " | ".join(cas) + " |")
        for h in heads:
            for bb in BACKBONES:
                cells = []
                for b in BATCHES:
                    best = None
                    for fam in ("sub", "batch"):
                        k = f"{bb}/{h}/{fam}|{b}|{o}"
                        if k in byk and not lock[k]["fallback"]:
                            r = byk[k]["locked"]
                            if best is None or r["cal_saving_pct"] > best["cal_saving_pct"]:
                                best = r
                    cells.append("fb" if best is None else
                                 f"{best['gap_pp']:+.2f} / {pct(best['saving_pct'])} {best['family']}"
                                 f"{'*' if best['beats_cascade_lock'] else ''}")
                L.append(f"| {h} | {bb} | " + " | ".join(cells) + " |")
        L.append("")
    # ---- router costs
    L += ["## Router first-stage cost (PC, FP16, Executor._first) vs fixed ResNet101", "",
          "| backbone | " + " | ".join(f"B{b} ms (% of R101)" for b in BATCHES) + " |", "|---|" + "---|" * len(BATCHES)]
    for bb in BACKBONES:
        L.append(f"| {bb} | " + " | ".join(f"{rc[bb][str(b)][0]:.2f} ({100 * rc[bb][str(b)][0] / D.fixed(REF, b, 'latency'):.0f}%)"
                                           for b in BATCHES) + " |")
    # ---- group prediction accuracy
    L += ["", "## Group / membership prediction accuracy on router_calibration 2k", "",
          "A heads: top-1 group accuracy (majority-group rate in brackets). B heads: mean per-model membership accuracy "
          "(mean majority rate in brackets).", "",
          "| grouping | " + " | ".join(BACKBONES) + " |", "|---|" + "---|" * len(BACKBONES)]
    for h in heads:
        cells = []
        for bb in BACKBONES:
            i = meta["heads"][f"{bb}/{h}"]
            cells.append(f"{i['group_acc_cal']:.1f} ({i['majority_cal']:.1f})" if h.startswith("A")
                         else f"{i['member_acc_cal']:.1f} ({i['member_majority_cal']:.1f})")
        L.append(f"| {h} | " + " | ".join(cells) + " |")
    # ---- detail: every routed lock
    L += ["", "## Routed locks in detail (test follow-up)", "",
          "shuffle = routed minus difficulty-matched shuffle control; random = gap of a random mix of the same choices; "
          "cascade = MNv3-L->R101 at the same share leaving R101 (threshold from calibration).", "",
          "| B | obj | grouping | backbone | family (setting) | cal gap / saving | test gap [95% CI] | leave R101 | models | "
          "test saving | shuffle added [CI] | random-mix gap | cascade @ matched: gap / saving | cheaper than cascade lock |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["batch"], r["objective"], r["head"], r["router"], r["family"])):
        if r["router"] == "cascade" or r["arm"] != "locked" or r["fallback"]:
            continue
        ms = ", ".join(f"{k} {v:.0f}%" for k, v in sorted(r["model_share"].items(), key=lambda kv: -kv[1]) if v >= 1)
        mc = r.get("matched_cascade")
        L.append(f"| {r['batch']} | {r['objective'][:3]} | {r['head']} | {r['router']} | {r['family']} ({r['policy']}) | "
                 f"{r['cal_gap_pp']:+.2f} / {pct(r['cal_saving_pct'])} | {r['gap_pp']:+.2f} [{r['gap_ci'][0]:+.2f}, "
                 f"{r['gap_ci'][1]:+.2f}] | {r['leave_share']:.1f}% | {ms} | {pct(r['saving_pct'])} | "
                 f"{r.get('shuffle_added_pp', 0):+.2f} [{r.get('shuffle_added_ci', [0, 0])[0]:+.2f}, "
                 f"{r.get('shuffle_added_ci', [0, 0])[1]:+.2f}] | {r.get('random_mix_gap_pp', 0):+.2f} | "
                 f"{'-' if not mc else format(mc['gap_pp'], '+.2f') + ' / ' + pct(mc['saving_pct'])} | "
                 f"{'yes' if r['beats_cascade_lock'] else 'no'} |")
    nr = sum(1 for k, v in lock.items() if not k.startswith("cascade") and not v["fallback"])
    nt = sum(1 for k in lock if not k.startswith("cascade"))
    L += ["", f"Routed locks: {nr} of {nt} (grouping x backbone x family x B x objective); the rest fell back to a "
          "fixed classifier. Forced arms (cheapest routed setting in budget, evaluated although a fixed model won) are "
          "in routers/test/test_rows.json."]
    (OUT.parent / "routers_v2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(event="report", path=str(OUT.parent / "routers_v2.md"))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stages", nargs="+", default=["feats", "cost", "heads", "calibrate", "test", "report"])
    a = p.parse_args(argv)
    for d in ("heads", "calibration", "test", "feats"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    R = None
    for st in a.stages:
        if st in ("feats", "cost") or (st == "test"):
            R = R or make_run()
        if st == "feats":
            st_feats(R, "dev")
        elif st == "cost":
            st_cost(R)
        elif st == "heads":
            st_heads(Data())
        elif st == "calibrate":
            st_calibrate(Data())
            R = R or make_run()
            R.mark("calibrate", note="routers_v2 lock: artifacts/cluster_routers/v2/routers/calibration/lock.json")
        elif st == "test":
            if not (OUT / "calibration" / "lock.json").exists():
                sys.exit("no calibration lock")
            if not R.done("calibrate"):
                R.mark("calibrate", note="routers_v2 lock exists")
            st_feats(R, "test")
            st_test(Data())
        elif st == "report":
            st_report(Data())


if __name__ == "__main__":
    sys.exit(main())
