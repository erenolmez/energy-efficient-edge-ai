"""Route-then-batch (per-model dispatch queues), offline evaluation on saved scores.

Each image is scored by the cheap router on arrival and put in the queue of the classifier the router picks.
A queue is dispatched when it holds B images, so every GPU call runs ONE classifier on a FULL batch of B,
chosen before inference. Accuracy = per-image routing accuracy; cost = chosen model's A40 per-image cost at
batch B + router overhead at B (estimate). Queueing delay is simulated on a stream with a timeout flush.
Fit: dev 8k (scores already fitted there). Lock: router_calibration 2k. Test 10k: follow-up (seen before).
"""
import json, sys
import numpy as np
U = "/mnt/user-data/uploads/tez/"
ART = U + "eeai-pcrun/artifacts/"
rng = np.random.default_rng(0)

NAMES = ["R18","R34","R50","R101","MNv3-S","MNv3-L","EffB0","Shuf","MViT-S","LCNet-075","DINO-RN50","LCNet-050","MNv3-S-0.75","Shuf-0.5","CNX-Atto","CNX-Femto","CLIP-RN50"]
M = 17
EXTRA = [("lcnet050", 4, "LCNet-050"), ("mnv3s075", 4, "MNv3-S-0.75"), ("shuf05", 7, "ShuffleNetV2-x0.5"), ("cnx_atto", 6, "ConvNeXt-Atto"), ("cnx_femto", 6, "ConvNeXt-Femto"), ("clip_rn50", 2, "CLIP-RN50")]
R101, MNS, R50, VIT, LCN, DINO, EFF, SHUF = 3, 4, 2, 8, 9, 10, 6, 7
A40 = {
 1: ([0.2763,0.4720,0.4872,0.8918,0.3334,0.4059,0.5986,0.4016],[52.86,92.66,97.14,176.27,48.86,63.58,94.67,60.49]),
 8: ([0.0437,0.0741,0.0892,0.1584,0.0523,0.0637,0.0966,0.0633],[11.32,20.66,24.77,43.60,8.83,12.83,20.66,12.37]),
 16:([0.0290,0.0476,0.0681,0.1126,0.0281,0.0385,0.0635,0.0363],[8.67,14.21,20.35,33.65,5.57,8.87,16.04,8.56]),
 32:([0.0242,0.0390,0.0596,0.0968,0.0192,0.0292,0.0505,0.0260],[7.21,11.67,17.80,28.96,4.30,8.11,14.82,6.69]),
 64:([0.0236,0.0381,0.0565,0.0912,0.0155,0.0260,0.0454,0.0214],[7.06,11.35,16.90,27.29,4.04,7.79,13.57,6.08]),
 128:([0.0220,0.0360,0.0530,0.0854,0.0130,0.0240,0.0427,0.0188],[6.60,10.76,15.78,25.49,3.82,7.16,12.72,5.61])}
PB = {"MViT-S":0.1281,"LCNet-075":0.0192,"DINO-RN50":0.1173,"R50":0.1177,"MNv3-S":0.0312,"LCNet-050":0.0187,"MNv3-S-0.75":0.0308,"ShuffleNetV2-x0.5":0.0348,"ConvNeXt-Atto":0.0604,"ConvNeXt-Femto":0.0675,"CLIP-RN50":0.1385,"Shuf":0.0355,"EffB0":0.0662}
PB_OF = {4:"MNv3-S",7:"Shuf",6:"EffB0",2:"R50"}
BS = (1, 8, 16, 32, 64, 128)
RC = json.load(open(U + "eeai-bankx/artifacts/bank_lcnet_dino/router_cost.json"))["ratio_to_r101"]
BACK = {"aroute": "r8w2", "r8head": "r8w2", "blended": "tiny", "wide32": "wide32", "sem7": "tiny"}

def costs(b):
    c = np.zeros((2, M)); c[0, :8], c[1, :8] = A40[b]
    c[:, VIT] = c[:, R50] * PB["MViT-S"] / PB["R50"]; c[:, LCN] = c[:, MNS] * PB["LCNet-075"] / PB["MNv3-S"]
    c[:, DINO] = c[:, R50]
    for k, (_, base, nm) in enumerate(EXTRA): c[:, 11 + k] = c[:, base] * PB[nm] / PB[PB_OF[base]]
    return c
C = {b: costs(b) for b in BS}
def cost_at(k):  # per-image cost at arbitrary batch size k (log-linear interpolation), (2,11)
    k = max(1, min(128, k)); lo = max(b for b in BS if b <= k); hi = min(b for b in BS if b >= k)
    if lo == hi: return C[lo]
    w = (np.log(k) - np.log(lo)) / (np.log(hi) - np.log(lo))
    return np.exp((1 - w) * np.log(C[lo]) + w * np.log(C[hi]))

def bank(split):
    cx = np.load(ART + f"cx_pc_v1/{split}.npz"); lab, role = cx["labels"], cx["role"]
    P = [cx["logits"][j].astype(np.float32).argmax(1) for j in range(8)]
    for f in (f"scratch32_diversity_v1/vit_{split}.npz", f"pretrained_bank_v1/lcnet075_{split}.npz", f"pretrained_bank_v1/dino_rn50_{split}.npz", *[f"pretrained_bank_v1/{x}_{split}.npz" for x, _, _ in EXTRA]):
        d = np.load(ART + f); assert (d["labels"] == lab).all(); P.append(d["logits"][0].astype(np.float32).argmax(1))
    return (np.stack(P) == lab[None]).T, lab, role   # n x 11
cd, ld, role = bank("dev"); ct, lt, _ = bank("test")
cal = role == 1; dev = role == 0
SC = np.load(U + "eeai-bankx/artifacts/bank_lcnet_dino/scores.npz")
S = {r: {"dev": SC[f"{r}_dev"], "test": SC[f"{r}_test"]} for r in BACK}

def assign_k(r, split, models, anchor, obj, b, delta, keep=None, minshare=0.05):
    """queue-feasible variant: drop models whose cal share < minshare (iteratively), anchor always kept."""
    if keep is not None: return assign(r, split, keep, anchor, obj, b, delta), keep
    K = list(models)
    while True:
        a = assign(r, split, K, anchor, obj, b, delta)[cal]
        sh = np.bincount(a, minlength=M) / len(a)
        low = [m for m in K if m != anchor and sh[m] < minshare]
        if not low: return a, K
        K.remove(min(low, key=lambda m: sh[m]))

def assign(r, split, models, anchor, obj, b, delta):
    """per-image: cheapest model (cost at B) with S_m >= S_anchor - delta. aroute: 2-model confidence threshold."""
    s = S[r][split]
    if r == "aroute":   # cheapest non-anchor model in bank is the 'cheap' arm; conf >= t -> cheap
        cheap = min([m for m in models if m != anchor], key=lambda m: C[b][obj, m])
        return np.where(s >= delta, cheap, anchor)
    sm = s[:, models]; ok = sm >= s[:, [anchor]] - delta
    order = np.argsort(C[b][obj, models]); okord = ok[:, order]
    first = okord.argmax(1)
    return np.asarray(models)[order][first]

def acc_cost(a, corr, b, obj, r):
    acc = 100 * corr[np.arange(len(a)), a].mean()
    cost = C[b][obj, a].mean() + RC[BACK[r]][str(b)] * C[b][obj, R101]
    return acc, cost

def boot_lb(a, corr, ref, n=400):
    d = corr[np.arange(len(a)), a].astype(float) - corr[:, ref]
    idx = rng.integers(0, len(d), (n, len(d)))
    return 100 * np.percentile(d[idx].mean(1), 2.5)

def lift(a, corr, score_anchor, n=300):
    """lift vs same-share random assignment, and vs a difficulty-matched shuffle (shuffle within deciles of S_anchor)."""
    N = len(a); got = corr[np.arange(N), a].astype(float)
    dec = np.digitize(score_anchor, np.quantile(score_anchor, np.linspace(0, 1, 11)[1:-1]))
    L1, L2 = [], []
    for _ in range(n):
        p = rng.permutation(N); a2 = a.copy()
        for q in range(10):
            ii = np.flatnonzero(dec == q); a2[ii] = a[rng.permutation(ii)]
        i = rng.integers(0, N, N)
        L1.append((got[i] - corr[i, a[p][i]]).mean()); L2.append((got[i] - corr[i, a2[i]]).mean())
    f = lambda L: (100 * np.mean(L), 100 * np.percentile(L, 2.5), 100 * np.percentile(L, 97.5))
    return f(L1), f(L2)

def queue_sim(a, b, obj, T=4):
    """stream in random order; per-model queues dispatch at b, or flush partial when the oldest waits T*b arrivals.
    returns mean cost per image incl. partial flushes, mean / p95 wait in arrivals, fraction of images in partial batches."""
    N = len(a); order = rng.permutation(N); seq = a[order]
    q = {}; waits = np.zeros(N); cost = 0.0; partial = 0
    for t, m in enumerate(seq):
        q.setdefault(m, []).append(t)
        for mm in list(q):
            Q = q[mm]
            if Q and (len(Q) == b or t - Q[0] >= T * b):
                k = len(Q); cost += k * cost_at(k)[obj, mm]; partial += k if k < b else 0
                waits[Q] = t - np.asarray(Q); q[mm] = []
    t = N
    for mm, Q in q.items():
        if Q: k = len(Q); cost += k * cost_at(k)[obj, mm]; partial += k if k < b else 0; waits[Q] = t - np.asarray(Q)
    return cost / N, waits.mean(), np.percentile(waits, 95), partial / N

BANKS = {"bank11": list(range(11)), "bank17": list(range(17))}
OBJS = {"latency": 0, "energy": 1}
DELTAS = {"aroute": np.round(np.linspace(0.05, 0.99, 95), 3)}
rows = []
for bk, models in BANKS.items():
    anchor = DINO if DINO in models else R101
    refs = [R101, DINO, R50]
    for r in ("r8head","blended","sem7","wide32","aroute"):
        for oname, obj in OBJS.items():
            for b in BS:
                fixed_best = {ref: None for ref in refs}
                grid = DELTAS.get(r, np.round(np.arange(0, 0.301, 0.005), 3))
                cache = {}
                def cands(anc):
                    if anc not in cache:
                        cache[anc] = []
                        for d in grid:
                            a, K = assign_k(r, "dev", models, anc, obj, b, d)
                            acc, cst = acc_cost(a, cd[cal], b, obj, r)
                            cache[anc].append((d, acc, cst, a, K, anc))
                    return cache[anc]
                for ref in refs:
                    cand = cands(DINO) + (cands(ref) if ref != DINO and r != "aroute" else [])
                    refacc = 100 * cd[cal, ref].mean(); refcost = C[b][obj, ref]
                    # cheapest eligible fixed classifier within 1 pp on cal
                    fx = [m for m in models if 100 * cd[cal, m].mean() >= refacc - 1]
                    fbest = min(fx, key=lambda m: C[b][obj, m]); fcost = C[b][obj, fbest]
                    for rule in ("edge", "lb"):
                        ok = [c for c in cand if c[1] >= refacc - 1 and (rule == "edge" or boot_lb(c[3], cd[cal], ref) >= -1)]
                        if not ok:
                            rows.append(dict(bank=bk, router=r, obj=oname, B=b, ref=NAMES[ref], rule=rule, lock="fallback", fixed=NAMES[fbest])); continue
                        d, acc, cst, _, K, anchor = min(ok, key=lambda c: c[2])
                        if cst >= fcost:
                            rows.append(dict(bank=bk, router=r, obj=oname, B=b, ref=NAMES[ref], rule=rule, lock="fallback", fixed=NAMES[fbest], cal_cost_router=cst, cal_cost_fixed=fcost)); continue
                        at = assign(r, "test", K, anchor, obj, b, d)
                        tacc, tcost = acc_cost(at, ct, b, obj, r)
                        qc, qw, qw95, qp = queue_sim(at, b, obj) if b > 1 else (C[b][obj, at].mean(), 0, 0, 0)
                        qc += RC[BACK[r]][str(b)] * C[b][obj, R101]
                        fw = (b - 1) / 2
                        (l1, l1a, l1b), (l2, l2a, l2b) = lift(at, ct, S[r]["test"] if r == "aroute" else S[r]["test"][:, anchor])
                        sh = np.bincount(at, minlength=M) / len(at)
                        rows.append(dict(bank=bk, router=r, obj=oname, B=b, ref=NAMES[ref], rule=rule, lock="routed", delta=float(d), anchor=NAMES[anchor],
                            cal_gap=acc - refacc, cal_saving=100 * (1 - cst / refcost), cal_saving_vs_bestfixed=100 * (1 - cst / fcost), fixed=NAMES[fbest],
                            test_gap=tacc - 100 * ct[:, ref].mean(), test_saving=100 * (1 - tcost / C[b][obj, ref]),
                            test_saving_vs_bestfixed=100 * (1 - tcost / C[b][obj, fbest]),
                            queue_saving=100 * (1 - qc / C[b][obj, ref]), wait_mean_x_fixed=(qw / fw if fw else 0), wait_p95_arrivals=qw95, partial_frac=qp,
                            lift_random=[l1, l1a, l1b], lift_diffmatched=[l2, l2a, l2b],
                            shares={NAMES[m]: round(float(sh[m]), 3) for m in np.flatnonzero(sh > 0.005)}))
                    print(json.dumps({k: v for k, v in rows[-1].items() if k != "shares"}, default=float)[:300], flush=True)
json.dump(rows, open("/home/user/work/rtb_q5_bank17_results.json", "w"), indent=1, default=float)
