"""Before-inference routers re-run on a larger bank: +LCNet-075 (cheap) and +DINO ResNet-50 (strong) (PC, offline).

Bank (11, fixed index order):
  0-7  the eight 128 px HPC checkpoints (R18 R34 R50 R101 MNv3-S MNv3-L EffB0 Shuf), logits artifacts/cx_pc_v1
  8    MobileViT-S                (artifacts/scratch32_diversity_v1/vit_*.npz)
  9    LCNet-075                  (artifacts/pretrained_bank_v1/lcnet075_*.npz)
  10   DINO ResNet-50             (artifacts/pretrained_bank_v1/dino_rn50_*.npz)
Bank variants: bank9 = 0-8, bank10 = bank9 + LCNet-075, bank11 = bank10 + DINO-RN50, bank17 = all 17
(bank11 + LCNet-050, MNv3-S-0.75, ShuffleNetV2-x0.5, ConvNeXt-Atto, ConvNeXt-Femto, CLIP-RN50; indices 11-16).
References (best fixed classifier, 1 pp budget on router_calibration 2k): R101 (84.45) and DINO-RN50 (85.05).
In every bank and for every reference, every fixed classifier of the bank and the reference itself compete.

Nothing re-runs a classifier: bank predictions come from saved logits. Router inputs are the saved frozen router
features (ResNet8x2 and TinyCNN, both class-pretrained on classifier_train 40k), plus two cheap router forwards
on CIFAR images (TinyCNN pre40k class probabilities; the wide32 pixel router is trained here).

Routers (all decide before any bank model runs; heads fitted on development 8k = classifier_validation 5k +
router_train 3k, one head with 17 outputs, the variant uses its columns):
  aroute     ARoute, ResNet8x2 confidence: request -> cheap model c if mean max-softmax >= t, else anchor
  r8head     ResNet8x2 features + confidence -> MLP correctness head (BCE)
  blended    TinyCNN pre40k: 0.5 x class lookup (100-class probs x per-class accuracy table on dev 8k)
             + 0.5 x MLP correctness head on its features
  wide32     pixel direct router: wide32 CNN on 32 px pixels, BCE correctness (a40 recipe, 20 epochs, seed 42)
  sem7       TinyCNN pre40k features -> 7 hand-made semantic groups; score = group probs x per-group accuracy
  cmaes      CMA-ES over one linear layer on batch-pooled (mean) PCA-8 ResNet8x2 features (hpc/evo_search.py),
             fitness = mean relative cost + 1 per pp below the anchor beyond an allowance (0/0.5/1/1.5/2 pp)
Score rule (aroute and cmaes have their own): one model per request, the cheapest m (cost order of this B and
objective) with mean_request S_m >= mean_request S_anchor - delta; anchor = the bank's most accurate model on dev 8k
(R101 in bank9/bank10, DINO-RN50 in bank11). B1 = the same rule per image.

Lock on router_calibration 2k (30 random request draws per B): the cheapest setting with accuracy >= reference - 1 pp.
If a fixed classifier is at least as cheap, the lock is a FALLBACK (reported as fallback, never as a routing win).
Test 10k afterwards, a follow-up comparison (seen before, not blind): gaps vs R101 and vs DINO-RN50, savings vs the
reference and vs the best fixed classifier, shares, and a cost-matched random mix (the same per-request choices,
shuffled over requests).

Costs (per image, A40 TensorRT FP16 pipeline, B1-B128, router_screen_pc.A40) for models 0-7.
ESTIMATES: MobileViT-S = R50 x 1.088, LCNet-075 = MNv3-S x 0.615 (ratios from the A40 PyTorch B64 bench pb_bench);
DINO-RN50 = the R50 engine (same architecture). Router overhead = PC (RTX 2060, FP16, CUDA events, GPU only) router
time / PC R101 time at the same B, times the A40 R101 cost (energy uses the latency ratio). A40 router costs were
never measured.
Stages: scores, cost, evaluate, report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TEZ = ROOT.parent
PCRUN = TEZ / "eeai-pcrun"
ART = PCRUN / "artifacts"
LOCKS = PCRUN / "pc_locks"
MAIN = TEZ / "energy-efficient-edge-ai"
SPLIT = MAIN / "artifacts/router6_hpc128_v1/development/split.json"
CIFAR = TEZ / "brand_new_pearl" / "data"
OUT = ROOT / "artifacts" / "bank_lcnet_dino"

NAMES = ["R18", "R34", "R50", "R101", "MNv3-S", "MNv3-L", "EffB0", "Shuf", "MViT-S", "LCNet-075", "DINO-RN50",
         "LCNet-050", "MNv3-S-0.75", "Shuf-0.5", "CNX-Atto", "CNX-Femto", "CLIP-RN50"]
M, R101, MNS, R50, VIT, LCN, DINO = 17, 3, 4, 2, 8, 9, 10
EFF, SHUF = 6, 7
EXTRA = [("lcnet050", MNS, "LCNet-050"), ("mnv3s075", MNS, "MNv3-S-0.75"), ("shuf05", SHUF, "ShuffleNetV2-x0.5"),
         ("cnx_atto", EFF, "ConvNeXt-Atto"), ("cnx_femto", EFF, "ConvNeXt-Femto"), ("clip_rn50", R50, "CLIP-RN50")]
VARIANTS = {"bank9": list(range(9)), "bank10": list(range(10)), "bank11": list(range(11)), "bank17": list(range(17))}
REFS = {"R101": R101, "DINO-RN50": DINO}
BATCHES = (1, 8, 16, 32, 64, 128)
OBJS = ("latency", "energy")
BUDGET = 1.0
CAL_DRAWS, TEST_DRAWS, RAND_PERMS = 30, 30, 20
DELTAS = np.round(np.arange(0.0, 0.3001, 0.005), 4)
ALLOW = (0.0, 0.5, 1.0, 1.5, 2.0)
ROUTERS = ("aroute", "r8head", "blended", "wide32", "sem7", "cmaes")
LABEL = {"aroute": "ARoute, ResNet8x2 confidence", "r8head": "ResNet8x2 correctness head",
         "blended": "blended TinyCNN (lookup + head)", "wide32": "pixel direct wide32",
         "sem7": "semantic-7 TinyCNN clusters", "cmaes": "CMA-ES batch router (ResNet8x2)"}
BACKBONE = {"aroute": "r8w2", "r8head": "r8w2", "cmaes": "r8w2", "blended": "tiny", "sem7": "tiny", "wide32": "wide32"}

A40 = {  # per image (ms, mJ), models 0-7; router_screen_pc.A40 (coordinator-supplied A40 TensorRT FP16 pipeline)
    1: ([0.2763, 0.4720, 0.4872, 0.8918, 0.3334, 0.4059, 0.5986, 0.4016], [52.86, 92.66, 97.14, 176.27, 48.86, 63.58, 94.67, 60.49]),
    8: ([0.0437, 0.0741, 0.0892, 0.1584, 0.0523, 0.0637, 0.0966, 0.0633], [11.32, 20.66, 24.77, 43.60, 8.83, 12.83, 20.66, 12.37]),
    16: ([0.0290, 0.0476, 0.0681, 0.1126, 0.0281, 0.0385, 0.0635, 0.0363], [8.67, 14.21, 20.35, 33.65, 5.57, 8.87, 16.04, 8.56]),
    32: ([0.0242, 0.0390, 0.0596, 0.0968, 0.0192, 0.0292, 0.0505, 0.0260], [7.21, 11.67, 17.80, 28.96, 4.30, 8.11, 14.82, 6.69]),
    64: ([0.0236, 0.0381, 0.0565, 0.0912, 0.0155, 0.0260, 0.0454, 0.0214], [7.06, 11.35, 16.90, 27.29, 4.04, 7.79, 13.57, 6.08]),
    128: ([0.0220, 0.0360, 0.0530, 0.0854, 0.0130, 0.0240, 0.0427, 0.0188], [6.60, 10.76, 15.78, 25.49, 3.82, 7.16, 12.72, 5.61]),
}
PB = {"MViT-S": 0.1281, "LCNet-075": 0.0192, "DINO-RN50": 0.1173, "R50": 0.1177, "MNv3-S": 0.0312,
      "LCNet-050": 0.0187, "MNv3-S-0.75": 0.0308, "ShuffleNetV2-x0.5": 0.0348, "ConvNeXt-Atto": 0.0604,
      "ConvNeXt-Femto": 0.0675, "CLIP-RN50": 0.1385, "Shuf": 0.0355, "EffB0": 0.0662}
PB_OF = {MNS: "MNv3-S", SHUF: "Shuf", EFF: "EffB0", R50: "R50"}  # pb_bench B64 ms/img


def jdump(p, v):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(v, indent=1, default=float))


def log(**kw):
    print(json.dumps(dict(t=time.strftime("%H:%M:%S"), **kw), default=str), flush=True)


def model_costs():
    """B -> (2, 11) array [latency ms/img, energy mJ/img] and the estimate notes."""
    out = {}
    for b, (ms, mj) in A40.items():
        c = np.zeros((2, M))
        c[0, :8], c[1, :8] = ms, mj
        c[:, VIT] = c[:, R50] * PB["MViT-S"] / PB["R50"]
        c[:, LCN] = c[:, MNS] * PB["LCNet-075"] / PB["MNv3-S"]
        c[:, DINO] = c[:, R50]
        for k, (_, base, nm) in enumerate(EXTRA):
            c[:, 11 + k] = c[:, base] * PB[nm] / PB[PB_OF[base]]
        out[b] = c
    note = {"MViT-S": f"estimate: R50 engine x {PB['MViT-S'] / PB['R50']:.3f} (A40 PyTorch B64 ratio)",
            "LCNet-075": f"estimate: MNv3-S engine x {PB['LCNet-075'] / PB['MNv3-S']:.3f} (A40 PyTorch B64 ratio)",
            "DINO-RN50": "R50 engine (same ResNet-50 architecture; A40 PyTorch B64 0.1173 vs 0.1177 ms/img)",
            **{NAMES[11 + k]: f"estimate: {PB_OF[b]} engine x {PB[nm] / PB[PB_OF[b]]:.3f} (A40 PyTorch B64 ratio)"
               for k, (_, b, nm) in enumerate(EXTRA)}}
    return out, note


# ------------------------------------------------------------------ data

def bank(split):
    """correct (11, n) bool, labels, role (0 dev 8k, 1 cal 2k, 2 test) for 'dev' (10k) or 'test'."""
    cx = np.load(ART / f"cx_pc_v1/{split}.npz")
    labels, role = cx["labels"], cx["role"]
    preds = [cx["logits"][j].astype(np.float32).argmax(1) for j in range(8)]
    for f in (f"scratch32_diversity_v1/vit_{split}.npz", f"pretrained_bank_v1/lcnet075_{split}.npz",
              f"pretrained_bank_v1/dino_rn50_{split}.npz", *[f"pretrained_bank_v1/{x}_{split}.npz" for x, _, _ in EXTRA]):
        d = np.load(ART / f)
        assert (d["labels"] == labels).all() and (d["role"] == role).all(), f"{f}: order differs from cx_pc_v1"
        preds.append(d["logits"][0].astype(np.float32).argmax(1))
    return np.stack(preds) == labels[None], labels, role


def check_alignment():
    """Labels/roles equal and the R101+DINO probability average reproduces results.md (87.40 on calibration)."""
    cx = np.load(ART / "cx_pc_v1/dev.npz"); d = np.load(ART / "pretrained_bank_v1/dino_rn50_dev.npz")
    sm = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)
    cal = cx["role"] == 1
    p = sm(cx["logits"][R101][cal].astype(np.float32)) + sm(d["logits"][0][cal].astype(np.float32))
    acc = 100 * float((p.argmax(1) == cx["labels"][cal]).mean())
    return acc


def images(split):
    from torchvision.datasets import CIFAR100
    if split == "test":
        ds = CIFAR100(str(CIFAR), train=False, download=False)
        return np.ascontiguousarray(ds.data), np.asarray(ds.targets, int)
    sp = json.loads(SPLIT.read_text())
    ds = CIFAR100(str(CIFAR), train=True, download=False)
    idx = np.concatenate([np.asarray(sp["indices"][r]) for r in ("classifier_validation", "router_train",
                                                                  "router_calibration")])
    return np.ascontiguousarray(ds.data[idx]), np.asarray(ds.targets, int)[idx]


def norm():
    import torch
    from hpc.scratch_recipes import make_plan
    plan = make_plan()
    mu = torch.tensor(plan["normalization_mean"], device="cuda").view(1, 3, 1, 1)
    sd = torch.tensor(plan["normalization_std"], device="cuda").view(1, 3, 1, 1)
    return mu, sd


def x32(raw, mu, sd):
    import torch
    return (torch.as_tensor(raw, device="cuda").permute(0, 3, 1, 2).float().div_(255) - mu) / sd


# ------------------------------------------------------------------ heads

def train_bce_head(feats, conf, target, fit_mask, hidden=64, seed=42, epochs=400):
    """MLP head (hpc.a40_routers2.head_net) with BCE on 11 correctness outputs; 15% of fit held out for early stop."""
    import torch
    import torch.nn.functional as F
    from hpc.a40_routers2 import head_net
    torch.manual_seed(seed)
    z = torch.as_tensor(np.concatenate([feats, conf[:, None]], 1)[fit_mask], dtype=torch.float32, device="cuda")
    y = torch.as_tensor(target[fit_mask], dtype=torch.float32, device="cuda")
    perm = np.random.default_rng(seed).permutation(len(z)); nv = int(0.15 * len(z))
    va, tr = torch.as_tensor(perm[:nv], device="cuda"), torch.as_tensor(perm[nv:], device="cuda")
    head = head_net(feats.shape[1], hidden=hidden, outputs=y.shape[1]).cuda()
    head.mu.copy_(z[tr].mean(0)); head.sd.copy_(z[tr].std(0).clamp_min(1e-6))
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = lambda ix: F.binary_cross_entropy_with_logits(head(z[ix]), y[ix])
    best = (float("inf"), 0, None)
    for ep in range(epochs):
        head.train()
        for idx in tr[torch.randperm(len(tr), device="cuda")].split(512):
            loss = bce(idx); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        head.eval()
        with torch.no_grad():
            v = float(bce(va))
        if v < best[0]:
            best = (v, ep + 1, {k: t.detach().clone() for k, t in head.state_dict().items()})
        elif ep + 1 - best[1] >= 30:
            break
    head.load_state_dict(best[2])
    return head.eval(), dict(val_bce=best[0], best_epoch=best[1])


def apply_head(head, feats, conf):
    import torch
    z = torch.as_tensor(np.concatenate([feats, conf[:, None]], 1), dtype=torch.float32, device="cuda")
    with torch.no_grad():
        return head(z).float().cpu().numpy()


def sig(x):
    return 1 / (1 + np.exp(-x))


def wide32_net(outputs=M):
    from torch import nn
    from hpc.a40_crossfit import router_model
    net = router_model("wide32", "correctness")
    net["correct"] = nn.Linear(64, outputs)
    return net


def train_wide32(x, t, seed=42, epochs=20, lr=1e-3):
    """a40 recipe (hpc.a40_crossfit.RECIPE: Adam 1e-3, 20 epochs, 48 minibatches per 3k images), BCE."""
    import torch
    import torch.nn.functional as F
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    net = wide32_net().cuda().train()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    nmb = max(1, round(48 * len(x) / 3000))
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(x)), nmb):
            ii = torch.as_tensor(idx, device="cuda")
            loss = F.binary_cross_entropy_with_logits(net["correct"](net["encoder"](x[ii])), t[ii])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


def st_scores():
    """Per-image scores (n x 11) on dev 10k and test 10k for every score router; written once."""
    f = OUT / "scores.npz"
    if f.exists():
        return
    import torch
    from pc_tests import strengths_router as SR
    from pc_tests.cluster_v2_groups import semantic_groups, fine_names
    from pc_tests.strengths_tiny import tiny_backbone
    C = {s: bank(s) for s in ("dev", "test")}
    cdev, ldev, role = C["dev"]
    fit = role == 0
    tgt = cdev.T.astype(np.float32)                                     # n x 11
    r8 = {s: np.load(ART / f"strengths_v1/pass/{s}.npz") for s in ("dev", "test")}
    ti = {s: np.load(ART / f"strengths_tiny_pre40k/pass/{s}.npz") for s in ("dev", "test")}
    S, info = {}, {}
    # ARoute: ResNet8x2 own confidence (scalar)
    S["aroute"] = {s: r8[s]["rconf"].astype(np.float64) for s in r8}
    # ResNet8x2 correctness head
    h, info["r8head"] = train_bce_head(r8["dev"]["feats"], r8["dev"]["rconf"], tgt, fit)
    S["r8head"] = {s: sig(apply_head(h, r8[s]["feats"], r8[s]["rconf"])) for s in r8}
    # TinyCNN pre40k: correctness head + class lookup
    h, info["tinyhead"] = train_bce_head(ti["dev"]["feats"], ti["dev"]["rconf"], tgt, fit)
    thead = {s: sig(apply_head(h, ti[s]["feats"], ti[s]["rconf"])) for s in ti}
    net = tiny_backbone(LOCKS, "pre40k")
    mu, sd = norm()
    probs, agree = {}, {}
    for s in ("dev", "test"):
        raw, lab = images(s)
        assert (lab == C[s][1]).all(), f"{s}: CIFAR image order differs from the saved bank arrays"
        P_, F_ = [], []
        with torch.no_grad():
            for a in range(0, len(raw), 1000):
                xb = x32(raw[a:a + 1000], mu, sd)
                hb = net.features(xb)
                F_.append(hb.float().cpu().numpy()); P_.append(net.fc(hb).float().softmax(1).cpu().numpy())
        probs[s] = np.concatenate(P_)
        agree[s] = float((probs[s].argmax(1) == ti[s]["rpred"]).mean())
        assert agree[s] > 0.99, (s, agree[s])
    info["tiny_pred_agreement_with_saved"] = agree
    A = np.stack([[cdev[m][fit & (ldev == k)].mean() for k in range(100)] for m in range(M)])   # 11 x 100
    S["blended"] = {s: 0.5 * probs[s] @ A.T + 0.5 * thead[s] for s in probs}
    # semantic-7 groups on TinyCNN features
    g7 = semantic_groups(fine_names(CIFAR / "cifar-100-python"))["semantic7"]
    h7, info["sem7"] = SR.train_ce_head(ti["dev"]["feats"], ti["dev"]["rconf"], g7[ldev], 7, fit, hidden=64)
    T = np.stack([[cdev[m][fit & (g7[ldev] == g)].mean() for g in range(7)] for m in range(M)])   # 11 x 7
    S["sem7"] = {}
    for s in ti:
        z = torch.as_tensor(np.concatenate([ti[s]["feats"], ti[s]["rconf"][:, None]], 1), dtype=torch.float32,
                            device="cuda")
        with torch.no_grad():
            p7 = h7(z).float().softmax(1).cpu().numpy()
        S["sem7"][s] = p7 @ T.T
    # wide32 pixel direct router (trained here on dev 8k pixels)
    raw, _ = images("dev")
    xd = x32(raw, mu, sd)
    w = train_wide32(xd[torch.as_tensor(np.flatnonzero(fit), device="cuda")],
                     torch.as_tensor(tgt[fit], device="cuda"))
    torch.save(w.state_dict(), OUT / "wide32.pt") if OUT.exists() else None
    S["wide32"] = {}
    for s in ("dev", "test"):
        xs = xd if s == "dev" else x32(images("test")[0], mu, sd)
        with torch.no_grad():
            S["wide32"][s] = torch.cat([w["correct"](w["encoder"](xx)) for xx in xs.split(1000)]).sigmoid().cpu().numpy()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(f, **{f"{k}_{s}": v[s] for k, v in S.items() for s in v},
             r8feats_dev=r8["dev"]["feats"], r8feats_test=r8["test"]["feats"])
    jdump(OUT / "scores_info.json", info)
    log(event="scores_done", **{k: str(v)[:200] for k, v in info.items()})


# ------------------------------------------------------------------ router cost (PC ratio)

def st_cost():
    f = OUT / "router_cost.json"
    if f.exists():
        return
    import torch
    from hpc.a40_routers2 import router_net, head_net
    from hpc.router_ablation import tiny_net
    from model_pipeline.models import create_classifier
    import torch.nn.functional as F
    torch.backends.cudnn.benchmark = False
    mu, sd = norm()
    r101 = create_classifier("resnet101", pretrained=False).cuda().eval().to(memory_format=torch.channels_last)
    r8 = router_net(2).cuda().eval(); r8h = head_net(r8.dim, 64, M).cuda().eval()
    ti = tiny_net().cuda().eval(); tih = head_net(48, 64, M).cuda().eval()
    w = wide32_net().cuda().eval()

    def prep128(raw):
        y = F.interpolate(raw.permute(0, 3, 1, 2).float(), size=(128, 128), mode="bilinear", align_corners=False)
        return ((y.round_().clamp_(0, 255).div_(255) - mu) / sd).contiguous(memory_format=torch.channels_last)

    def prep32(raw):
        return (raw.permute(0, 3, 1, 2).float().div_(255) - mu) / sd

    def r8f(raw):
        h = r8.features(prep32(raw)); c = r8.fc(h).float().softmax(1).max(1).values
        return r8h(torch.cat([h.float(), c[:, None]], 1))

    def tif(raw):
        h = ti.features(prep32(raw)); p = ti.fc(h).float().softmax(1)
        return tih(torch.cat([h.float(), p.max(1).values[:, None]], 1)), p

    fns = {"R101": lambda raw: r101(prep128(raw)), "r8w2": r8f, "tiny": tif,
           "wide32": lambda raw: w["correct"](w["encoder"](prep32(raw)))}
    raw_all = torch.randint(0, 256, (128, 32, 32, 3), dtype=torch.uint8, device="cuda")
    table = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for b in BATCHES:
            raw = raw_all[:b]
            for k, fn in fns.items():
                for _ in range(15):
                    fn(raw)
                torch.cuda.synchronize()
                ts = []
                for _ in range(60):
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record(); fn(raw); e.record(); e.synchronize(); ts.append(s.elapsed_time(e))
                table.setdefault(k, {})[b] = float(np.median(ts))
    ratio = {k: {b: table[k][b] / table["R101"][b] for b in BATCHES} for k in ("r8w2", "tiny", "wide32")}
    jdump(f, dict(note="PC RTX 2060, FP16 autocast, CUDA events (GPU time incl. preprocessing), median of 60 calls "
                       "per request; used only as a ratio to R101 at the same B", gpu=torch.cuda.get_device_name(0),
                  ms_per_request=table, ratio_to_r101=ratio))
    log(event="cost_done", ratio=ratio)


# ------------------------------------------------------------------ evaluation

def draws(n_idx, b, k, seed):
    rng = np.random.default_rng(seed)
    if b == 1:
        return [np.asarray(n_idx)[:, None]]
    return [rng.permutation(n_idx)[: (len(n_idx) // b) * b].reshape(-1, b) for _ in range(k)]


def score_choices(S, bt, cols, anchor, order):
    """S: n x 11, bt: nb x B -> (n_delta, nb) choices (global model ids) of the score rule."""
    mS = S[bt].mean(1)[:, cols]                                        # nb x k
    a = cols.index(anchor)
    need = mS[:, [a]] - mS                                             # nb x k
    rank = np.array([order.index(c) for c in cols])                    # lower = cheaper
    elig = need[None] <= DELTAS[:, None, None] + 1e-12                 # nd x nb x k
    key = np.where(elig, rank[None, None], 10 ** 6)
    return np.asarray(cols)[key.argmin(2)]


def aroute_choices(conf, bt, cheap, anchor, ts):
    mc = conf[bt].mean(1)                                              # nb
    return np.where(mc[None] >= ts[:, None], cheap, anchor)            # nt x nb


class Evaluator:
    def __init__(self):
        self.costs, self.cost_note = model_costs()
        rc = json.loads((OUT / "router_cost.json").read_text())["ratio_to_r101"]
        self.rratio = {k: {int(b): v for b, v in d.items()} for k, d in rc.items()}
        Z = np.load(OUT / "scores.npz")
        self.S = {k: {s: Z[f"{k}_{s}"] for s in ("dev", "test")} for k in ("aroute", "r8head", "blended", "wide32", "sem7")}
        self.feat = {s: Z[f"r8feats_{s}"] for s in ("dev", "test")}
        self.C = {}
        for s in ("dev", "test"):
            c, lab, role = bank(s)
            self.C[s] = (c, role)
        cdev, role = self.C["dev"]
        self.dev_idx, self.cal_idx = np.flatnonzero(role == 0), np.flatnonzero(role == 1)
        self.dev_acc = cdev[:, self.dev_idx].mean(1)

    def anchor(self, cols):
        return int(max(cols, key=lambda m: self.dev_acc[m]))

    def overhead(self, router, b, o):
        """router cost per image (same unit as model costs): PC ratio x A40 R101 cost."""
        return self.rratio[BACKBONE[router]][b] * self.costs[b][o, R101] / 1.0

    def stats(self, ch_list, bts, corr, b, extra):
        """ch_list: per draw (n_set, nb) choices -> per setting: acc %, latency, energy (per image), shares."""
        acc, lat, en, sh = 0, 0, 0, 0
        tot = 0
        for ch, bt in zip(ch_list, bts):
            BA = corr[:, bt].mean(2).T                                 # nb x 11
            acc = acc + BA[np.arange(len(bt))[None], ch].sum(1)
            lat = lat + self.costs[b][0][ch].sum(1); en = en + self.costs[b][1][ch].sum(1)
            sh = sh + np.stack([(ch == m).sum(1) for m in range(M)], 1)
            tot += ch.shape[1]
        return dict(acc=100 * acc / tot, lat=lat / tot + extra[0], en=en / tot + extra[1], shares=sh / tot)

    # ---- settings per router family at (cols, b, o); returns list of (name, choices fn(split, bt) -> (n_set, nb))
    def family(self, r, cols, b, o, seed=0):
        anchor = self.anchor(cols)
        order = [int(m) for m in np.argsort(self.costs[b][OBJS.index(o)], kind="stable") if m in cols]
        if r in ("r8head", "blended", "wide32", "sem7"):
            S = self.S[r]
            names = [f"delta={d:.3f}" for d in DELTAS]
            return names, lambda s, bt: score_choices(S[s], bt, cols, anchor, order)
        if r == "aroute":
            conf = self.S["aroute"]
            ca = [c for c in cols if self.costs[b][OBJS.index(o)][c] < self.costs[b][OBJS.index(o)][anchor]]
            q = np.linspace(0, 1, 41)
            dv = draws(self.dev_idx, b, 5, 1000 + b)
            ts = np.unique(np.quantile(np.concatenate([conf["dev"][bt].mean(1) for bt in dv]), q))
            names = [f"cheap={NAMES[c]},t={t:.4f}" for c in ca for t in ts]

            def fn(s, bt):
                return np.concatenate([aroute_choices(conf[s], bt, c, anchor, ts) for c in ca]) if ca else \
                    np.full((0, len(bt)), anchor)
            return names, fn
        if r == "cmaes":
            return self.cmaes(cols, b, o, anchor, seed)
        raise KeyError(r)

    def cmaes(self, cols, b, o, anchor, seed):
        from hpc import evo_search as E
        oi = OBJS.index(o)
        F = self.feat["dev"]
        mu_f = F[self.dev_idx].mean(0)
        _, _, vt = np.linalg.svd(F[self.dev_idx] - mu_f, full_matrices=False)
        P_ = vt[:8]
        z = {s: (self.feat[s] - mu_f) @ P_.T for s in ("dev", "test")}
        rng = np.random.default_rng(seed + b)
        bt = self.dev_idx[E.training_requests(len(self.dev_idx), b, rng, target_batches=8000, max_partitions=128)]
        pooled = E.pool(z["dev"], bt, "mean")
        mu_s, sd_s = pooled.mean(0), pooled.std(0) + 1e-9
        Sx = (pooled - mu_s) / sd_s
        corr = self.C["dev"][0][cols]                                  # k x n
        A = E.batch_accuracy(corr, bt)
        cost = self.costs[b][oi][cols] / self.costs[b][oi][anchor]
        a = cols.index(anchor)
        dev = None
        try:
            import torch
            dev = "cuda" if torch.cuda.is_available() else None
        except ImportError:
            pass
        pols = []
        for al in ALLOW:
            prob = E.Problem(Sx, A, cost, a, al, device=dev)
            th, f, _ = E.cmaes(lambda X, p=prob: p.evaluate(X)[0],E.init_genome(len(cols), 8, a),
                               0.5, generations=250, seed=seed)
            W, bb = E.split_genome(th, len(cols), 8)
            pols.append((W, bb))
        names = [f"allow={al}" for al in ALLOW]
        cols_a = np.asarray(cols)

        def fn(s, bt_):
            s_ = (E.pool(z[s], bt_, "mean") - mu_s) / sd_s
            return np.stack([cols_a[(s_ @ W.T + bb).argmax(1)] for W, bb in pols])
        return names, fn


def st_evaluate():
    f = OUT / "results.json"
    if f.exists():
        return
    ev = Evaluator()
    cdev, _ = ev.C["dev"]; ctest, _ = ev.C["test"]
    test_idx = np.arange(ctest.shape[1])
    res = dict(meta=dict(cost_note=ev.cost_note, budget_pp=BUDGET, cal_draws=CAL_DRAWS, test_draws=TEST_DRAWS,
                         dev_acc={NAMES[m]: 100 * float(ev.dev_acc[m]) for m in range(M)},
                         cal_acc={NAMES[m]: 100 * float(cdev[m, ev.cal_idx].mean()) for m in range(M)},
                         test_acc={NAMES[m]: 100 * float(ctest[m].mean()) for m in range(M)},
                         alignment_r101_dino_probavg_cal=check_alignment()), rows=[])
    for vname, cols in VARIANTS.items():
        for b in BATCHES:
            bt_cal = [ev.cal_idx[x] for x in draws(np.arange(len(ev.cal_idx)), b, CAL_DRAWS, 7 + b)]
            bt_test = [test_idx[x] for x in draws(test_idx, b, TEST_DRAWS, 99 + b)]
            for o in OBJS:
                oi = OBJS.index(o)
                fixed_set = list(cols)
                allm = sorted(set(cols) | set(REFS.values()))
                fixed_cal = {m: ev.stats([np.full((1, len(bt)), m) for bt in bt_cal], bt_cal, cdev, b, (0, 0))
                             for m in allm}
                fixed_test = {m: ev.stats([np.full((1, len(bt)), m) for bt in bt_test], bt_test, ctest, b, (0, 0))
                              for m in allm}
                for r in ROUTERS:
                    if r == "cmaes" and b == 1:
                        continue
                    t0 = time.time()
                    names, fn = ev.family(r, cols, b, o)
                    if not names:
                        continue
                    oh = (ev.overhead(r, b, 0), ev.overhead(r, b, 1))
                    cal = ev.stats([fn("dev", bt) for bt in bt_cal], bt_cal, cdev, b, oh)
                    for rname, ref in REFS.items():
                        ref_acc = float(fixed_cal[ref]["acc"][0])
                        ref_cost = float((fixed_cal[ref]["lat"] if o == "latency" else fixed_cal[ref]["en"])[0])
                        ccost = cal["lat"] if o == "latency" else cal["en"]
                        ok = cal["acc"] >= ref_acc - BUDGET - 1e-9
                        comp = sorted(set(fixed_set) | {ref})   # the bank's models + the reference itself
                        fx = [m for m in comp if fixed_cal[m]["acc"][0] >= ref_acc - BUDGET - 1e-9]
                        fcost = {m: float((fixed_cal[m]["lat"] if o == "latency" else fixed_cal[m]["en"])[0]) for m in fx}
                        best_fixed = min(fx, key=lambda m: (fcost[m], -fixed_cal[m]["acc"][0]))
                        row = dict(bank=vname, ref=rname, B=b, objective=o, router=r, n_settings=len(names),
                                   best_fixed=NAMES[best_fixed], best_fixed_cal_rel=fcost[best_fixed] / ref_cost)
                        if ok.any():
                            i = int(np.flatnonzero(ok)[np.argmin(ccost[ok])])
                            row.update(best_routed=names[i], best_routed_cal_rel=float(ccost[i] / ref_cost),
                                       best_routed_cal_acc=float(cal["acc"][i]),
                                       best_routed_cal_shares={NAMES[m]: float(cal["shares"][i, m])
                                                               for m in range(M) if cal["shares"][i, m] > 0.005})
                        routed = ok.any() and ccost[i] < fcost[best_fixed] - 1e-12
                        if routed and max(cal["shares"][i]) > 0.999:
                            routed = False                             # router collapsed onto one fixed model
                        row["locked"] = "routed" if routed else "fallback"
                        if not routed:
                            ft = fixed_test[best_fixed]
                            row.update(test_acc=float(ft["acc"][0]), test_shares={NAMES[best_fixed]: 1.0})
                            sel = None
                        else:
                            sel = i
                        if sel is not None:
                            chs = [fn("test", bt)[sel:sel + 1] for bt in bt_test]
                            tst = ev.stats(chs, bt_test, ctest, b, oh)
                            # cost-matched random mix: same choices, shuffled over requests
                            rng = np.random.default_rng(5 + b)
                            lifts = []
                            for ch, bt in zip(chs, bt_test):
                                BA = ctest[:, bt].mean(2).T
                                got = BA[np.arange(len(bt)), ch[0]].mean()
                                rnd = np.mean([BA[np.arange(len(bt)), rng.permutation(ch[0])].mean()
                                               for _ in range(RAND_PERMS)])
                                lifts.append(100 * (got - rnd))
                            row.update(test_acc=float(tst["acc"][0]),
                                       test_shares={NAMES[m]: float(tst["shares"][0, m]) for m in range(M)
                                                    if tst["shares"][0, m] > 0.005},
                                       random_lift_pp=float(np.mean(lifts)),
                                       random_lift_draw_range=[float(np.percentile(lifts, 2.5)),
                                                               float(np.percentile(lifts, 97.5))])
                            tl, te = float(tst["lat"][0]), float(tst["en"][0])
                        else:
                            tl, te = float(fixed_test[best_fixed]["lat"][0]), float(fixed_test[best_fixed]["en"][0])
                        rl, re_ = float(fixed_test[ref]["lat"][0]), float(fixed_test[ref]["en"][0])
                        bl, be = float(fixed_test[best_fixed]["lat"][0]), float(fixed_test[best_fixed]["en"][0])
                        row.update(test_gap_vs_R101=row["test_acc"] - float(fixed_test[R101]["acc"][0]),
                                   test_gap_vs_DINO=row["test_acc"] - float(fixed_test[DINO]["acc"][0]),
                                   test_gap_vs_best_fixed=row["test_acc"] - float(fixed_test[best_fixed]["acc"][0]),
                                   lat_saving_vs_ref=100 * (1 - tl / rl), en_saving_vs_ref=100 * (1 - te / re_),
                                   lat_saving_vs_best_fixed=100 * (1 - tl / bl), en_saving_vs_best_fixed=100 * (1 - te / be))
                        res["rows"].append(row)
                    log(event="cell", bank=vname, B=b, obj=o, router=r, seconds=round(time.time() - t0, 1))
        jdump(f.with_suffix(".partial.json"), res)
    jdump(f, res)


# ------------------------------------------------------------------ report

def st_report():
    res = json.loads((OUT / "results.json").read_text())
    rows = res["rows"]
    meta = res["meta"]
    L = ["# Routers on the larger bank: + LCNet-075 and + DINO-RN50 (PC, offline, A40 cost model)", "",
         "Development = classifier_validation 5k + router_train 3k (heads, tables, CMA-ES); lock on router_calibration "
         "2k (30 request draws per B, within 1 pp of the reference); test 10k is a follow-up comparison (seen "
         "before, not blind). One model per request at B8-B128, per image at B1. Generated by "
         "pc_tests/bank_lcnet_dino.py.", ""]
    L += ["Costs: A40 TensorRT FP16 per-image costs for the eight HPC models. " +
          "; ".join(f"{k}: {v}" for k, v in meta["cost_note"].items()) +
          ". Router overhead: PC GPU-time ratio to R101 at the same B, times the A40 R101 cost (estimate).", ""]
    L += [f"Alignment check: R101 + DINO-RN50 probability average on calibration = "
          f"{meta['alignment_r101_dino_probavg_cal']:.2f}% (results.md: 87.40).", ""]
    L += ["| model | dev 8k | cal 2k | test 10k |", "|---|---|---|---|"]
    for n in NAMES:
        L.append(f"| {n} | {meta['dev_acc'][n]:.2f} | {meta['cal_acc'][n]:.2f} | {meta['test_acc'][n]:.2f} |")
    L.append("")
    for ref in REFS:
        L += [f"## Reference {ref}", ""]
        for o in OBJS:
            L += [f"### {o}", "",
                  "Cells: R = routed lock (test gap vs ref pp / saving vs best fixed %); F = fallback to the fixed "
                  "model named (the router found nothing cheaper within budget on calibration).", ""]
            L += ["| bank | router | " + " | ".join(f"B{b}" for b in BATCHES) + " |",
                  "|---|---|" + "---|" * len(BATCHES)]
            for v in VARIANTS:
                for r in ROUTERS:
                    cells = []
                    for b in BATCHES:
                        x = [w for w in rows if w["bank"] == v and w["router"] == r and w["B"] == b
                             and w["objective"] == o and w["ref"] == ref]
                        if not x:
                            cells.append("–"); continue
                        w = x[0]
                        gap = w["test_gap_vs_R101"] if ref == "R101" else w["test_gap_vs_DINO"]
                        sv = w["lat_saving_vs_best_fixed"] if o == "latency" else w["en_saving_vs_best_fixed"]
                        cells.append(f"R {gap:+.2f} / {sv:+.1f}%" if w["locked"] == "routed" else f"F {w['best_fixed']}")
                    L.append(f"| {v} | {LABEL[r]} | " + " | ".join(cells) + " |")
            L.append("")
    routed = [w for w in rows if w["locked"] == "routed"]
    L += ["## Routed locks (detail)", "",
          "| ref | obj | bank | B | router | setting | cal cost vs best fixed | test gap vs R101 | vs DINO | "
          "saving vs best fixed (lat/en %) | lift vs random mix pp [draw range] | shares (test) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for w in sorted(routed, key=lambda w: (w["ref"], w["objective"], w["bank"], w["B"], w["router"])):
        L.append(f"| {w['ref']} | {w['objective']} | {w['bank']} | {w['B']} | {w['router']} | {w['best_routed']} | "
                 f"{w['best_routed_cal_rel'] / w['best_fixed_cal_rel']:.3f}x {w['best_fixed']} | "
                 f"{w['test_gap_vs_R101']:+.2f} | {w['test_gap_vs_DINO']:+.2f} | "
                 f"{w['lat_saving_vs_best_fixed']:+.1f} / {w['en_saving_vs_best_fixed']:+.1f} | "
                 f"{w['random_lift_pp']:+.2f} [{w['random_lift_draw_range'][0]:+.2f}, {w['random_lift_draw_range'][1]:+.2f}] | "
                 + ", ".join(f"{k} {100 * v:.0f}%" for k, v in sorted(w["test_shares"].items(), key=lambda kv: -kv[1]))
                 + " |")
    (OUT / "report_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(event="report_done", routed=len(routed), rows=len(rows))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="*", default=["scores", "cost", "evaluate", "report"])
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    for st in a.stages:
        {"scores": st_scores, "cost": st_cost, "evaluate": st_evaluate, "report": st_report}[st]()


if __name__ == "__main__":
    main()
