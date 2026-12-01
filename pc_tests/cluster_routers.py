"""Cluster routers, steps 2-4: Design B membership heads and Design A cluster heads on two frozen backbones (PC).

Backbones (frozen, features saved by earlier runs, no image pass needed):
  r8w2   ResNet8x2 class-pretrained on classifier_train 40k (artifacts/strengths_v1/pass: 128-d features + max softmax)
  tiny   TinyCNN class-pretrained on classifier_train 40k (artifacts/strengths_tiny_pre40k/pass: 48-d + max softmax)
Heads (MLP, hidden 64, as the existing heads; trained on development 8k with 15% held out for early stopping):
  B-d{delta}   7 binary outputs: is the image's class in model m's good set G_m = {c: acc_m(c) >= acc_R101(c) - delta}
               (per-class accuracies fitted on development 8k; R101 always good). Score S[i,m] = P(member).
  A-{name}     softmax over clusters (superclass20, kmeans-acc20, spectral-conf10; clusterings fitted on development 8k).
               Expected accuracy E[i,m] = sum_k p[i,k] T[m,k], T = per-cluster accuracy table on development 8k.
               Score S[i,m] = E[i,m] - E[i,R101] + 1, so "S >= 1 - delta" = within delta of R101 on the predicted cluster.
Policies (cost order of this B and objective; threshold t swept on calibration):
  sub     per image: cheapest m with S[i,m] >= t, else R101; for B > 1 the request is split into per-model sub-batches
  batch   one model per request: cheapest m with mean_request S[:,m] >= t (coverage), else R101 (B >= 8 only)
Lock (router_calibration 2k, 30 random request draws per B, B1 one pass): cheapest setting with accuracy >= R101 - 1 pp;
fixed classifiers compete; when a fixed classifier wins it is a fallback, reported as such (the best routed setting
inside the budget is still evaluated as a 'forced' arm). Test 10k afterwards as a follow-up comparison (seen before).
Costs: PC cost table of strengths_v1 for the bank (fixed models, sub-batch calls); router first-stage cost = the
measured 8-way cheapest-correct head on the same backbone (cc0 in strengths_v1 / strengths_tiny_pre40k), which has
the same backbone and the same head size as the new heads.
Baselines: MNv3-L->R101 cascade (locked on calibration with the same rule; and at matched share on test) and the
ResNet8x2 pairwise MNv3-L/R101 split (pv-sub2, at matched share; head trained on development 8k so calibration and
test are out-of-sample for it). Difficulty-matched shuffle control as in pc_tests/shuffle_control.py.
Stages: heads, calibrate, test, report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from pc_tests.cluster_oracle import class_acc, confusion, NAMES, REF, MNL, BATCHES, OBJ, order_of, fixed_cost
from pc_tests.shuffle_control import control
from hpc.a40_cascades import boot_ci, lock_choice, accuracy_and_random, BUDGET_PP
from hpc.a40_serving import make_stream

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
CX_DIR, BANK_DIR, COST_PATH, PV = ART / "cx_pc_v1", ART / "strengths_v1" / "pass", ART / "strengths_v1" / "cost_table.json", True
BACKBONES = {"r8w2": ART / "strengths_v1", "tiny": ART / "strengths_tiny_pre40k"}
DELTAS = (0.0, 0.02, 0.05)
CLUSTERS = ("superclass20", "kmeans-acc20", "spectral-conf10")
NONREF = [j for j in range(8) if j != REF]
T_GRID = [round(x, 3) for x in np.arange(0.30, 1.0001, 0.01)] + [1.001]
D_GRID = [round(x, 4) for x in np.arange(0.0, 0.30001, 0.005)]       # A heads: t = 1 - delta
CASCADE_SHARES = [round(x, 2) for x in np.arange(0.0, 1.0001, 0.05)]  # share escalated to R101
CAL_DRAWS = 30


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jdump(p, v):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(v, indent=1, default=float))


# ------------------------------------------------------------------ data

class Data:
    def __init__(self):
        cd, ct = np.load(CX_DIR / "dev.npz"), np.load(CX_DIR / "test.npz")
        self.labels = {"dev": cd["labels"].astype(int), "test": ct["labels"].astype(int)}
        self.role = cd["role"].astype(int)
        self.dev, self.cal = np.flatnonzero(self.role == 0), np.flatnonzero(self.role == 1)
        self.bank = {s: np.load(BANK_DIR / f"{s}.npz") for s in ("dev", "test")}
        self.correct = {s: self.bank[s]["preds"] == self.labels[s][None] for s in ("dev", "test")}
        self.confs = {s: self.bank[s]["confs"].astype(float) for s in ("dev", "test")}
        self.pv = {s: np.load(ART / f"strengths_v1/pass/{s}_scores.npz")["pv"].astype(float) for s in ("dev", "test")}             if PV else None
        self.table = json.loads(COST_PATH.read_text())
        self.rcost = {bb: json.loads((d / "cost_table.json").read_text())["first"]["cc0"] for bb, d in BACKBONES.items()}
        import pickle
        t = pickle.load(open(ROOT.parent / "brand_new_pearl/data/cifar-100-python/test", "rb"), encoding="latin1")
        self.coarse = np.zeros(100, int)
        self.coarse[np.asarray(t["fine_labels"])] = np.asarray(t["coarse_labels"])
        # cost lookups: sub[m, n] (n = 0 -> 0)
        self.sub = {o: np.array([[0.0] + [self.table["sub"][str(m)][n][k] for n in range(1, 129)] for m in range(8)])
                    for o, k in OBJ.items()}

    def feats(self, bb, split):
        z = np.load(BACKBONES[bb] / "pass" / f"{split}.npz")
        return z["feats"].astype(np.float32), z["rconf"].astype(np.float32)


def clusterings(D):
    from sklearn.cluster import KMeans, SpectralClustering
    lab, dev = D.labels["dev"], D.dev
    A = class_acc(D.correct["dev"], lab, dev)
    out = {"superclass20": D.coarse.copy(),
           "kmeans-acc20": KMeans(20, n_init=20, random_state=42).fit_predict(A.T)}
    W = confusion(D.bank["dev"]["preds"][REF], lab, dev)
    W = (W + W.T) / 2
    np.fill_diagonal(W, 0)
    out["spectral-conf10"] = SpectralClustering(10, affinity="precomputed", random_state=42,
                                                assign_labels="discretize").fit_predict(W + 1e-4)
    return A, out


# ------------------------------------------------------------------ stage: heads

def st_heads(D, out):
    import torch
    from pc_tests.strengths_router import train_ce_head
    A, cls = clusterings(D)
    lab = D.labels["dev"]
    dev_mask = D.role == 0
    meta = dict(clusterings={k: v.tolist() for k, v in cls.items()}, class_acc_dev=A.tolist(), heads={})
    for bb in BACKBONES:
        f, c = {}, {}
        for s in ("dev", "test"):
            f[s], c[s] = D.feats(bb, s)
        scores = {"dev": {}, "test": {}}
        for dl in DELTAS:
            good = A >= A[REF][None] - dl - 1e-12
            tgt = good[NONREF][:, lab].T.astype(np.int64)                    # n x 7
            head, info = train_ce_head(f["dev"], c["dev"], tgt, 2, dev_mask, hidden=64)
            key = f"B-d{dl}"
            for s in ("dev", "test"):
                with torch.no_grad():
                    z = torch.as_tensor(np.concatenate([f[s], c[s][:, None]], 1), device="cuda")
                    p = head(z).view(len(z), 7, 2).softmax(2)[:, :, 1].cpu().numpy()
                S = np.ones((len(z), 8))
                S[:, NONREF] = p
                scores[s][key] = S
            meta["heads"][f"{bb}/{key}"] = dict(info, good_classes={NAMES[j]: int(good[j].sum()) for j in NONREF},
                                                member_rate_dev={NAMES[j]: float(tgt[dev_mask][:, i].mean())
                                                                 for i, j in enumerate(NONREF)})
            torch.save(dict(state=head.state_dict()), out / "heads" / f"{bb}_{key}.pt")
        for name in CLUSTERS:
            cl = cls[name]
            K = int(cl.max()) + 1
            cy = cl[lab]
            T = np.stack([D.correct["dev"][:, D.dev][:, cy[D.dev] == k].mean(1) for k in range(K)], 1)   # 8 x K
            head, info = train_ce_head(f["dev"], c["dev"], cy, K, dev_mask, hidden=64)
            key = f"A-{name}"
            for s in ("dev", "test"):
                with torch.no_grad():
                    z = torch.as_tensor(np.concatenate([f[s], c[s][:, None]], 1), device="cuda")
                    p = head(z).softmax(1).cpu().numpy()
                E = p @ T.T
                scores[s][key] = E - E[:, [REF]] + 1
                if s == "dev":
                    cal_cluster_acc = float((p.argmax(1) == cl[D.labels["dev"]])[D.cal].mean())
            meta["heads"][f"{bb}/{key}"] = dict(info, K=K, table=T.tolist(), cluster_acc_cal=cal_cluster_acc)
            torch.save(dict(state=head.state_dict(), table=T.tolist()), out / "heads" / f"{bb}_{key}.pt")
        for s in ("dev", "test"):
            np.savez_compressed(out / "scores" / f"{bb}_{s}.npz", **scores[s])
        print("heads done", bb, flush=True)
    jdump(out / "heads" / "heads.json", meta)


# ------------------------------------------------------------------ evaluation core

def assign(S, order, t, bt, family):
    """Model per image of the requests bt (nb x B)."""
    if family == "sub":
        ok = S[:, order] >= t - 1e-9
        ch = np.asarray(order)[ok.argmax(1)]
        return ch[bt]
    cov = S[bt].mean(1)                                                  # nb x 8
    ok = cov[:, order] >= t - 1e-9
    ch = np.asarray(order)[ok.argmax(1)]
    return np.repeat(ch[:, None], bt.shape[1], 1)


def request_costs(D, lab, b, o, rfirst, family):
    """Per-request cost: router first stage + bank sub-calls (per-model sub-batches or one call)."""
    k = OBJ[o]
    sub = D.sub[o]
    if family == "batch":
        return rfirst[str(b)][k] + sub[lab[:, 0], b]
    cnt = np.stack([(lab == m).sum(1) for m in range(8)], 1)            # nb x 8
    return rfirst[str(b)][k] + sub[np.arange(8)[None], cnt].sum(1)


def cascade_costs(D, esc, b, o):
    k = OBJ[o]
    return D.table["first"][str(MNL)][str(b)][k] + D.sub[o][REF][esc.sum(1)]


def pv2_costs(D, lab, b, o):
    return request_costs(D, lab, b, o, D.table["first"]["pv"], "sub")


def cal_streams(D, b):
    rng = np.random.default_rng([11, b])
    ci = D.cal
    return np.concatenate([ci[make_stream(len(ci), b, rng)[0]] for _ in range(1 if b == 1 else CAL_DRAWS)])


def test_stream(n, b):
    return make_stream(n, b, np.random.default_rng([1, b]), None)[0]


def summarize(D, split, lab, bt, cost_req, b, o):
    C = D.correct[split]
    got = C[lab, bt]
    return dict(acc=100 * float(got.mean()), cost=float(cost_req.mean()) / b,
                saving_pct=100 * (1 - float(cost_req.mean()) / fixed_cost(D.table, REF, b, o)),
                leave_share=100 * float((lab != REF).mean()),
                model_share={NAMES[j]: round(100 * float((lab == j).mean()), 2) for j in range(8) if (lab == j).any()})


# ------------------------------------------------------------------ stage: calibrate

def st_calibrate(D, out):
    lock, grid_rows = {}, []
    files = {str(p): sha(p) for p in sorted((out / "scores").glob("*_dev.npz"))}
    Cd = D.correct["dev"]
    mnl_conf = D.confs["dev"][MNL]
    for b in BATCHES:
        bt = cal_streams(D, b)
        ref_acc = 100 * float(Cd[REF, bt].mean())
        for o in OBJ:
            order = order_of(D.table, b, o)
            fixed = [dict(policy=dict(family="fixed", model=j, name=f"fixed {NAMES[j]}"),
                          acc=100 * float(Cd[j, bt].mean()), cost={o: fixed_cost(D.table, j, b, o) / b}) for j in range(8)]
            # cascade family (thresholds from development 8k MNv3-L confidence)
            casc = []
            for s in CASCADE_SHARES[1:-1]:
                t = float(np.quantile(mnl_conf[D.dev], s))
                esc = mnl_conf[bt] < t
                lab = np.where(esc, REF, MNL)
                r = summarize(D, "dev", lab, bt, cascade_costs(D, esc, b, o), b, o)
                casc.append(dict(policy=dict(family="cascade", share=s, t=t, name=f"cascade escalate={s}"),
                                 acc=r["acc"], cost={o: r["cost"]}, saving_pct=r["saving_pct"], leave_share=r["leave_share"]))
            casc = [c for c in casc if c["leave_share"] > 0]
            cl = lock_choice(casc + fixed, ref_acc, o, BUDGET_PP)
            lock[f"cascade|{b}|{o}"] = dict(router="cascade", head="MNv3-L conf", family="cascade", batch=b, objective=o,
                                           ref_acc=ref_acc, chosen=cl, fallback=cl["policy"]["family"] == "fixed",
                                           forced=lock_choice(casc, ref_acc, o, BUDGET_PP))
            for bb in BACKBONES:
                S_all = np.load(out / "scores" / f"{bb}_dev.npz")
                for key in S_all.files:
                    S = S_all[key]
                    grid = T_GRID if key.startswith("B") else [round(1 - d, 4) for d in D_GRID]
                    for fam in ("sub", "batch"):
                        if fam == "batch" and b == 1:
                            continue
                        cands = []
                        for t in grid:
                            lab = assign(S, order, t, bt, fam)
                            r = summarize(D, "dev", lab, bt, request_costs(D, lab, b, o, D.rcost[bb], fam), b, o)
                            pol = dict(family=fam, backbone=bb, head=key, t=t, order=order,
                                       name=f"t={t}" if key.startswith("B") else f"delta={round(1 - t, 4)}")
                            cands.append(dict(policy=pol, acc=r["acc"], cost={o: r["cost"]}, saving_pct=r["saving_pct"],
                                              leave_share=r["leave_share"]))
                            grid_rows.append(dict(backbone=bb, head=key, family=fam, batch=b, objective=o, t=t,
                                                  acc=r["acc"], gap_pp=r["acc"] - ref_acc, saving_pct=r["saving_pct"],
                                                  leave_share=r["leave_share"]))
                        cands = [c for c in cands if c["leave_share"] > 0]   # sends nothing away = R101, not routing
                        ch = lock_choice(cands + fixed, ref_acc, o, BUDGET_PP)
                        forced = lock_choice(cands, ref_acc, o, BUDGET_PP)
                        lock[f"{bb}/{key}/{fam}|{b}|{o}"] = dict(
                            router=bb, head=key, family=fam, batch=b, objective=o, ref_acc=ref_acc, chosen=ch,
                            fallback=ch["policy"]["family"] == "fixed", forced=forced,
                            beats_cascade_lock=(ch["policy"]["family"] != "fixed" and
                                                ch["cost"][o] < cl["cost"][o] - 1e-12))
            print("calibrated B", b, o, flush=True)
    jdump(out / "calibration" / "lock.json", dict(phase="calibration", test_evaluated=False, files=files,
                                                   budget_pp=BUDGET_PP, locked=lock))
    jdump(out / "calibration" / "grid.json", grid_rows)


# ------------------------------------------------------------------ stage: test

def evaluate_arm(D, pol, bb, b, o, bt, S):
    if pol["family"] == "fixed":
        lab = np.full(bt.shape, pol["model"])
        cost = np.full(len(bt), fixed_cost(D.table, pol["model"], b, o))
    elif pol["family"] == "cascade":
        esc = D.confs["test"][MNL][bt] < pol["t"]
        lab = np.where(esc, REF, MNL)
        cost = cascade_costs(D, esc, b, o)
    else:
        lab = assign(S[pol["head"]], pol["order"], pol["t"], bt, pol["family"])
        cost = request_costs(D, lab, b, o, D.rcost[bb], pol["family"])
    return lab, cost


def matched(D, share, b, o, bt):
    """Cascade and pv-sub2 at share `share` (fraction leaving R101), thresholds from calibration 2k."""
    res = {}
    if share <= 0:
        return None
    Ct = D.correct["test"]
    tc = float(np.quantile(D.confs["dev"][MNL][D.cal], 1 - share))
    esc = D.confs["test"][MNL][bt] < tc
    lab = np.where(esc, REF, MNL)
    res["cascade"] = summarize(D, "test", lab, bt, cascade_costs(D, esc, b, o), b, o)
    if D.pv is None:
        for k in res:
            res[k]["gap_pp"] = res[k]["acc"] - 100 * float(Ct[REF, bt].mean())
        return res
    sc = D.pv["dev"][:, MNL] - D.pv["dev"][:, REF]
    tp = float(np.quantile(sc[D.cal], 1 - share))
    lab = np.where((D.pv["test"][:, MNL] - D.pv["test"][:, REF])[bt] >= tp, MNL, REF)
    res["pv-sub2"] = summarize(D, "test", lab, bt, pv2_costs(D, lab, b, o), b, o)
    for k in res:
        res[k]["gap_pp"] = res[k]["acc"] - 100 * float(Ct[REF, bt].mean())
    return res


def st_test(D, out):
    lock = json.loads((out / "calibration" / "lock.json").read_text())
    for p, h in lock["files"].items():
        if sha(p) != h:
            sys.exit(f"locked file changed: {p}")
    Ct = D.correct["test"]
    n = len(D.labels["test"])
    S = {bb: dict(np.load(out / "scores" / f"{bb}_test.npz")) for bb in BACKBONES}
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
            bb = L["router"] if L["router"] in BACKBONES else None
            lab, cost = evaluate_arm(D, pol, bb, b, o, bt, S.get(bb))
            r = summarize(D, "test", lab, bt, cost, b, o)
            diff = Ct[lab, bt].astype(float) - ref
            r.update(key=key, arm=tag, router=L["router"], head=L["head"], family=L["family"], batch=b, objective=o,
                     policy=pol["name"], policy_family=pol["family"], fallback=L["fallback"],
                     cal_acc=c["acc"], cal_gap_pp=c["acc"] - L["ref_acc"], cal_saving_pct=c.get("saving_pct",
                     100 * (1 - c["cost"][o] * b / fixed_cost(D.table, REF, b, o))),
                     gap_pp=100 * float(diff.mean()), gap_ci=[100 * v for v in boot_ci(diff, brng, 1000)],
                     beats_cascade_lock=L.get("beats_cascade_lock"))
            if pol["family"] not in ("fixed",) and (lab != REF).any():
                got, exp = control(lab, bt, Ct, D.confs["test"][REF])
                d2 = got - exp
                r["shuffle_added_pp"] = 100 * float(d2.mean())
                r["shuffle_added_ci"] = [100 * v for v in boot_ci(d2, brng, 1000)]
                _, rnd = accuracy_and_random(Ct, bt, lab, pol["family"] in ("batch", "cascade") or b == 1)
                r["random_mix_gap_pp"] = 100 * float(rnd.mean() - ref.mean())
                r["lift_vs_random_mix_pp"] = r["gap_pp"] - r["random_mix_gap_pp"]
                r["matched"] = matched(D, r["leave_share"] / 100, b, o, bt) if pol["family"] != "cascade" else None
            rows.append(r)
    jdump(out / "test" / "test_rows.json", rows)


# ------------------------------------------------------------------ stage: report

HEAD_LABEL = {"B-d0.0": "B good sets d=0", "B-d0.02": "B good sets d=0.02", "B-d0.05": "B good sets d=0.05",
              "A-superclass20": "A superclass20", "A-kmeans-acc20": "A kmeans-acc20", "A-spectral-conf10": "A spectral-conf10"}


def st_report(D, out):
    lock = json.loads((out / "calibration" / "lock.json").read_text())["locked"]
    rows = json.loads((out / "test" / "test_rows.json").read_text())
    meta = json.loads((out / "heads" / "heads.json").read_text())
    f = lambda x: "-" if x is None else f"{x:+.1f}%"
    L = ["# Cluster routers (Design A / B) on the PC: calibration locks and test follow-up", "",
         "PC (RTX 2060) cost model (predicted, not timed). Heads trained on development 8k (15% held out for early "
         "stopping); policies locked on router_calibration 2k (cheapest within 1 pp of ResNet101, fixed classifiers "
         "compete, fallback reported as fallback); test 10k is a follow-up comparison (seen before). Only accuracy, "
         "latency and energy are reported.", "", "SUMMARY_PLACEHOLDER", ""]
    # heads
    L += ["## Heads", "", "| backbone | head | detail |", "|---|---|---|"]
    for k, h in meta["heads"].items():
        bb, key = k.split("/")
        det = (f"good classes per model: " + ", ".join(f"{a} {v}" for a, v in h["good_classes"].items())
               if key.startswith("B") else f"K={h['K']}, cluster accuracy on calibration {100 * h['cluster_acc_cal']:.1f}%")
        L.append(f"| {bb} | {HEAD_LABEL[key]} | {det}; best epoch {h['best_epoch']} |")
    # locks
    L += ["", "## Calibration locks and test follow-up", "",
          "Status: 'routed' = a router setting won the lock; 'fallback -> X' = fixed classifier X won (the router row "
          "shown underneath as 'forced' is the cheapest routed setting inside the budget, evaluated anyway). Savings are "
          "predicted vs fixed ResNet101 at the same B. 'shuffle' = routed - difficulty-matched shuffle control (pp, test).",
          "", "| B | objective | router | family | status | cal gap / saving | test gap [95% CI] | leave R101 | models | "
          "test saving | shuffle added [CI] | lift vs same-share random mix | cascade @ matched share: gap / saving | pv-sub2 @ matched: gap / saving |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["batch"], r["objective"], r["router"], r["head"], r["family"], r["arm"])):
        ms = ", ".join(f"{k} {v:.0f}%" for k, v in sorted(r["model_share"].items(), key=lambda kv: -kv[1]) if v >= 1)
        st = ("routed" if not r["fallback"] else f"fallback -> {r['policy'].replace('fixed ', '')}") if r["arm"] == "locked" \
            else "forced"
        mt = r.get("matched")
        cs = "-" if not mt else f"{mt['cascade']['gap_pp']:+.2f} / {f(mt['cascade']['saving_pct'])}"
        ps = "-" if not mt or "pv-sub2" not in mt else f"{mt['pv-sub2']['gap_pp']:+.2f} / {f(mt['pv-sub2']['saving_pct'])}"
        sh = "-" if "shuffle_added_pp" not in r else f"{r['shuffle_added_pp']:+.2f} [{r['shuffle_added_ci'][0]:+.2f}, {r['shuffle_added_ci'][1]:+.2f}]"
        rn = "cascade MNv3-L->R101" if r["router"] == "cascade" else f"{r['router']} {HEAD_LABEL[r['head']]}"
        pn = "" if r["policy_family"] == "fixed" else f" ({r['policy']})"
        L.append(f"| {r['batch']} | {r['objective']} | {rn} | {r['family']}{pn} | {st} | {r['cal_gap_pp']:+.2f} / "
                 f"{f(r['cal_saving_pct'])} | {r['gap_pp']:+.2f} [{r['gap_ci'][0]:+.2f}, {r['gap_ci'][1]:+.2f}] | "
                 f"{r['leave_share']:.1f}% | {ms} | {f(r['saving_pct'])} | {sh} | "
                 f"{'-' if 'lift_vs_random_mix_pp' not in r else format(r['lift_vs_random_mix_pp'], '+.2f')} | {cs} | {ps} |")
    (out / "routers.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", out / "routers.md")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ART / "cluster_routers" / "routers_v1")
    p.add_argument("--stages", nargs="+", default=["heads", "calibrate", "test", "report"])
    a = p.parse_args(argv)
    for d in ("heads", "scores", "calibration", "test"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    D = Data()
    for st in a.stages:
        {"heads": st_heads, "calibrate": st_calibrate, "test": st_test, "report": st_report}[st](D, a.out)


if __name__ == "__main__":
    sys.exit(main())
