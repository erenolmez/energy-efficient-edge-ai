"""ImageNet router study, stage 2: data split, router training, and analysis.

Data roles (written by imagenet_collect.py under <collect>/<role>/):
  val            the 50k ILSVRC2012 validation images. Split here, class-stratified (50 per class):
                   router_train  30 per class (30k), nested: the first k per class form the k-k subset
                   calibration   10 per class (10k): isotonic fits, threshold/penalty locking
                   heldout       10 per class (10k): evaluated once policies are locked
  v2             ImageNetV2 matched-frequency (10k): second held-out set, never used for fitting
  train_control  ImageNet *train* images with model labels. The classifiers were trained on these, so
                 correctness labels are optimistic: used only as a labeled control (like the CIFAR 48k table)
  thumbs_train   ImageNet train thumbnails + true labels (no model labels). Legitimate extra data for the
                 *class* predictors of the lookup routers, whose tables still come from val router_train.

  split    (CPU)  Write split.json and the coarse (superclass) groups.
  train    (GPU)  Fit routers listed by --plan (direct correctness, class/coarse predictor, pairwise
                  MobileNetV3-Large-vs-ResNet101, linear probe on MobileNetV3-Small features).
  analyze  (CPU)  AUROC, score gaps, learning curves, selection methods A/B/C per image, batch-level
                  policies locked on calibration, same-share random mix, oracle bounds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from imagenet_collect import MODELS, REFERENCE, PROBE, require, sha256, write_json, log  # noqa: E402

PER_CLASS = {"router_train": 30, "calibration": 10, "heldout": 10}
MNL = "mobilenet_v3_large"
COARSE_K = 50
BUDGET_PP = 1.0
SHUFFLES = 20
TABLE_ALPHA = 5.0
SET_SEED = {"calibration": 1, "heldout": 2, "v2": 3, "train_control": 4}


# ----------------------------------------------------------------------------- split

def kmeans(x, k, seed, iters=100):
    rng = np.random.default_rng(seed)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    centers = [x[rng.integers(len(x))]]
    for _ in range(1, k):                       # k-means++ seeding
        d = np.min([((x - c) ** 2).sum(1) for c in centers], axis=0)
        centers.append(x[rng.choice(len(x), p=d / d.sum())])
    c = np.array(centers)
    for _ in range(iters):
        a = ((x[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        new = np.array([x[a == j].mean(0) if (a == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return a


def split(args):
    import torchvision
    col = Path(args.collect)
    out = Path(args.output)
    require(not (out / "split.json").exists(), f"Refusing to overwrite {out / 'split.json'}")
    lab = np.load(col / "val" / "labels.npz")["labels"].astype(int)
    counts = np.bincount(lab, minlength=1000)
    require(len(lab) == 50000 and (counts == 50).all(), "Expected the 50k val set with 50 images per class")
    rng = np.random.default_rng(args.seed)
    roles = {r: [] for r in PER_CLASS}
    order = []                                  # router_train order: rank-major so prefixes are nested
    for c in range(1000):
        idx = rng.permutation(np.flatnonzero(lab == c))
        roles["router_train"].append(idx[:30])
        roles["calibration"].append(idx[30:40])
        roles["heldout"].append(idx[40:50])
    rt = np.stack(roles["router_train"])         # (1000, 30)
    order = rt.T.reshape(-1)                     # first 1000 = one per class, first 2000 = two, ...
    w = torchvision.models.resnet101(weights=torchvision.models.ResNet101_Weights.IMAGENET1K_V2).fc.weight
    groups = kmeans(w.detach().numpy().astype(np.float64), COARSE_K, args.seed)
    obj = dict(seed=args.seed, val_labels_sha256=sha256(col / "val" / "labels.npz"),
               router_train=[int(i) for i in order],
               calibration=sorted(int(i) for i in np.concatenate(roles["calibration"])),
               heldout=sorted(int(i) for i in np.concatenate(roles["heldout"])),
               coarse_k=COARSE_K, coarse_groups=[int(g) for g in groups],
               coarse_note="k-means (cosine) of the ResNet101 IMAGENET1K_V2 classifier weight rows; uses no images")
    assert not set(obj["router_train"]) & set(obj["calibration"]) and not set(obj["calibration"]) & set(obj["heldout"])
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "split.json", obj)
    log(split=str(out / "split.json"), sha256=sha256(out / "split.json"),
        coarse_sizes=sorted(np.bincount(groups).tolist()))


def load_split(path):
    s = json.loads(Path(path).read_text())
    return s


# ----------------------------------------------------------------------------- data access

class Roles:
    def __init__(self, collect, split_path):
        self.col = Path(collect)
        self.split = load_split(split_path)
        require(sha256(self.col / "val" / "labels.npz") == self.split["val_labels_sha256"], "val labels changed")
        self._lab = {}

    def labels(self, role):
        if role not in self._lab:
            p = self.col / role
            if (p / "labels.npz").exists():
                z = np.load(p / "labels.npz")
                self._lab[role] = dict(labels=z["labels"].astype(int), correct=z["correct"], conf=z["conf"])
            else:
                self._lab[role] = dict(labels=np.load(p / "labels.npy").astype(int))
        return self._lab[role]

    def has(self, role):
        return (self.col / role / "done.json").exists()

    def thumbs(self, role):
        return np.load(self.col / role / "thumbs64.npy", mmap_mode="r")

    def feats(self, role):
        return np.load(self.col / role / "mnv3s_features.npy", mmap_mode="r")


def per_class_prefix(labels, k, seed):
    """k images per class, nested in k (same seed -> the 2-per-class set contains the 1-per-class set)."""
    rng = np.random.default_rng(seed)
    out = []
    for c in range(1000):
        idx = np.flatnonzero(labels == c)
        out.append(rng.permutation(idx)[:k])
    return np.sort(np.concatenate(out))


def source_indices(R, source):
    """'val:N' -> val router_train prefix; 'ctrl:N' / 'thumbs:N' -> N/1000 per class of that role (0 = all)."""
    kind, n = source.split(":")
    n = int(n)
    if kind == "val":
        require(n % 1000 == 0 and 1000 <= n <= 30000, source)
        return "val", np.array(R.split["router_train"][:n])
    role = {"ctrl": "train_control", "thumbs": "thumbs_train"}[kind]
    lab = R.labels(role)["labels"]
    if n == 0:
        return role, np.arange(len(lab))
    return role, per_class_prefix(lab, n // 1000, 1234)


def coarse_of(R):
    return np.array(R.split["coarse_groups"])


# ----------------------------------------------------------------------------- train

PLANS = {
    # Direct correctness routers: learning curve on honest val labels, three capacities.
    "direct": [("direct", a, f"val:{n}", s) for a in ("tiny32", "res64", "res64w")
               for n in (1000, 2000, 4000, 8000, 16000, 30000) for s in (0, 1, 2)],
    # Optimistic control: the same router trained on train-image labels, and pretrain-then-finetune.
    "control": [("direct", "res64", f"ctrl:{n}", s) for n in (30000, 100000) for s in (0, 1, 2)]
               + [("direct", "res64", "val:30000", s, f"direct-res64-ctrl100000-s{s}") for s in (0, 1, 2)],
    # Class / coarse predictors for the lookup routers, from val (small) up to all of ImageNet train.
    "class": [("class", a, src, s) for a in ("res64", "res64w")
              for src in ("val:30000", "thumbs:100000", "thumbs:300000", "thumbs:0") for s in (0, 1, 2)]
             + [("coarse", "res64", src, s) for src in ("val:30000", "thumbs:300000", "thumbs:0") for s in (0, 1, 2)],
    # Pairwise MobileNetV3-Large vs ResNet101 (target: ResNet101 right and MobileNetV3-Large wrong), and
    # a linear probe on MobileNetV3-Small features (diagnostic ceiling: needs a classifier forward pass).
    "pairwise": [("pairwise", a, f"val:{n}", s) for a in ("res64", "res64w") for n in (8000, 30000)
                 for s in (0, 1, 2)]
                + [("probe", "linear", f"val:{n}", s) for n in (1000, 4000, 30000) for s in (0, 1, 2)],
}
PLANS["smoke"] = [("direct", "tiny32", "val:1000", 0), ("direct", "tiny32", "val:2000", 1),
                  ("class", "tiny32", "val:2000", 0), ("class", "tiny32", "thumbs:2000", 0),
                  ("coarse", "tiny32", "val:2000", 0), ("pairwise", "tiny32", "val:2000", 0),
                  ("probe", "linear", "val:2000", 0), ("direct", "tiny32", "ctrl:2000", 0),
                  ("direct", "tiny32", "val:2000", 0, "direct-tiny32-ctrl2000-s0")]
PLANS["all"] = PLANS["direct"] + PLANS["control"] + PLANS["class"] + PLANS["pairwise"]


def family_name(kind, arch, source, init=None):
    return f"{kind}-{arch}-{source.replace(':', '')}" + ("-ft" if init else "")


def fit_name(kind, arch, source, seed, init=None):
    return family_name(kind, arch, source, init) + f"-s{seed}"


def targets(R, kind, role, idx):
    lab = R.labels(role)
    if kind in ("direct", "probe"):
        return lab["correct"][:, idx].T.astype(np.float32)
    if kind == "class":
        return lab["labels"][idx]
    if kind == "coarse":
        return coarse_of(R)[lab["labels"][idx]]
    if kind == "pairwise":
        c = lab["correct"]
        need = c[MODELS.index(REFERENCE), idx] & ~c[MODELS.index(MNL), idx]
        return need[:, None].astype(np.float32)
    raise ValueError(kind)


def train_one(R, out_dir, kind, arch, source, seed, init, args):
    import torch
    import torch.nn.functional as F
    from routers import build_router

    name = fit_name(kind, arch, source, seed, init)
    dest = out_dir / name
    if (dest / "meta.json").exists():
        log(fit=name, skipped="done")
        return
    dest.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # CPU only in the offline smoke test
    torch.manual_seed(seed)
    role, idx = source_indices(R, source)
    rng = np.random.default_rng(seed + 99)
    perm = rng.permutation(len(idx))
    nval = max(100, len(idx) // 10) if len(idx) < 200000 else 10000
    iv, it = np.sort(idx[perm[:nval]]), np.sort(idx[perm[nval:]])   # internal early-stopping split
    y_all = targets(R, kind, role, idx)
    pos = {int(v): i for i, v in enumerate(idx)}
    yt = torch.as_tensor(y_all[[pos[int(i)] for i in it]], device=dev)
    yv = torch.as_tensor(y_all[[pos[int(i)] for i in iv]], device=dev)
    nout = {"direct": 8, "probe": 8, "class": 1000, "coarse": COARSE_K, "pairwise": 1}[kind]
    classify = kind in ("class", "coarse")

    if kind == "probe":
        feats = torch.as_tensor(np.asarray(R.feats(role)[np.sort(idx)]), device=dev).float()
        fpos = {int(v): i for i, v in enumerate(np.sort(idx))}
        xt, xv = feats[[fpos[int(i)] for i in it]], feats[[fpos[int(i)] for i in iv]]
        mu, sd = xt.mean(0), xt.std(0) + 1e-4
        net = torch.nn.Sequential(torch.nn.Linear(576, nout)).to(dev)
        prep = lambda x, train: (x - mu) / sd
        params_count = sum(p.numel() for p in net.parameters())
    else:
        th = R.thumbs(role)
        # Whole subset resident on the GPU as uint8 (1.28M x 64x64x3 = 15.7 GB fits in 48 GB).
        xt = torch.empty((len(it), 3, 64, 64), dtype=torch.uint8, device=dev)
        for s in range(0, len(it), 50000):
            xt[s:s + 50000] = torch.as_tensor(np.asarray(th[it[s:s + 50000]]), device=dev)
        xv = torch.as_tensor(np.asarray(th[iv]), device=dev)
        net = build_router(arch, nout).to(dev).to(memory_format=torch.channels_last)
        if init:
            sd_ = torch.load(out_dir / init / "model.pt", map_location=dev)
            net.load_state_dict(sd_)
        size = net.input_size
        params_count = sum(p.numel() for p in net.parameters())

        def prep(x8, train):
            x = x8.float() / 255
            if train:
                b = x.shape[0]
                x = F.pad(x, (4, 4, 4, 4), mode="reflect")
                ox, oy = np.random.randint(0, 9, 2)
                x = x[:, :, oy:oy + 64, ox:ox + 64]
                flip = torch.rand(b, device=dev) < 0.5
                x = torch.where(flip[:, None, None, None], x.flip(3), x)
            if size != 64:
                x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
            return x.contiguous(memory_format=torch.channels_last)

    n = len(it)
    bs = 128 if n <= 50000 else 512
    steps_per_epoch = max(1, n // bs)
    if kind == "probe":
        epochs = 100
    elif n > 200000:
        epochs = args.big_epochs
    else:
        epochs = int(min(400, max(30, math.ceil(3000 / steps_per_epoch))))
    if init:
        epochs = max(10, epochs // 3)
    if args.max_epochs:
        epochs = min(epochs, args.max_epochs)
    total = epochs * steps_per_epoch
    lr = (2e-3 if bs == 128 else 4e-3) * (0.3 if init else 1.0)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    def loss_fn(logits, y):
        if classify:
            return F.cross_entropy(logits.float(), y.long(), label_smoothing=0.1 if kind == "class" else 0.0)
        return F.binary_cross_entropy_with_logits(logits.float(), y)

    def evaluate(x, y):
        net.eval()
        tot = 0.0
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
            for s in range(0, len(x), 2048):
                tot += float(loss_fn(net(prep(x[s:s + 2048], False)), y[s:s + 2048])) * len(x[s:s + 2048])
        net.train()
        return tot / len(x)

    evals = max(1, epochs // 40)                 # about 40 early-stopping checks per fit
    best, best_state, best_epoch, hist = float("inf"), None, -1, []
    t0 = time.time()
    net.train()
    for ep in range(epochs):
        order = torch.randperm(n, device=dev)
        for s in range(steps_per_epoch):
            b = order[s * bs:(s + 1) * bs]
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                loss = loss_fn(net(prep(xt[b], True)), yt[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if (ep + 1) % evals == 0 or ep == epochs - 1:
            v = evaluate(xv, yv)
            hist.append((ep + 1, round(v, 5)))
            if v < best:
                best, best_epoch = v, ep + 1
                best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()

    def score(role_, sel=None):
        if kind == "probe":
            x = torch.as_tensor(np.asarray(R.feats(role_)), device=dev).float()
        else:
            x = R.thumbs(role_)
        n_ = len(x)
        outs = []
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
            for s in range(0, n_, 4096):
                xb = x[s:s + 4096] if kind == "probe" else torch.as_tensor(np.asarray(x[s:s + 4096]), device=dev)
                z = net(prep(xb, False)).float()
                outs.append((z.softmax(1) if classify else z.sigmoid()).cpu().numpy().astype(np.float16))
        return np.concatenate(outs)

    saved = {"val": score("val"), "train_index": it, "internal_val_index": iv}
    for r in ("v2",):
        if R.has(r):
            saved[r] = score(r)
    if not classify and R.has("train_control"):
        saved["train_control"] = score("train_control")
    if role not in ("val", "train_control") and not classify:
        saved[role] = score(role)
    np.savez(dest / "scores.npz", **saved)
    if kind != "probe":
        torch.save(net.state_dict(), dest / "model.pt")
    meta = dict(fit=name, kind=kind, arch=arch, source=source, source_role=role, seed=seed, init=init,
                train_images=int(n), internal_val_images=int(len(iv)), epochs=epochs, batch=bs, lr=lr,
                best_epoch=best_epoch, best_internal_val_loss=best, history=hist, params=int(params_count),
                seconds=round(time.time() - t0, 1), gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu")
    write_json(dest / "meta.json", meta)
    log(**{k: v for k, v in meta.items() if k != "history"})


def train(args):
    import torch
    if not os.environ.get("IMAGENET_ROUTER_SMOKE"):
        require(os.environ.get("SLURM_JOB_ID"), "Run inside a Slurm allocation")
        require(torch.cuda.is_available(), "CUDA required")
        torch.ones(16, device="cuda").sum().item()
    torch.backends.cudnn.benchmark = True
    R = Roles(args.collect, args.split)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    plan = [p for name in args.plan for p in PLANS[name]]
    log(plan=args.plan, fits=len(plan))
    for p in plan:
        kind, arch, source, seed = p[:4]
        init = p[4] if len(p) > 4 else None
        if source.startswith("ctrl") and not R.has("train_control") or source.startswith("thumbs") and not R.has("thumbs_train"):
            log(fit=fit_name(kind, arch, source, seed, init), skipped="role not collected")
            continue
        train_one(R, out, kind, arch, source, seed, init, args)


# ----------------------------------------------------------------------------- metrics

def auroc(score, y):
    y = np.asarray(y, bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    _, inv, cnt = np.unique(np.asarray(score, np.float64), return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]     # average ranks for ties
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def isotonic_fit(s, y):
    """Pool-adjacent-violators; returns (knots_x, knots_y) for np.interp."""
    o = np.argsort(s, kind="mergesort")
    xs, ys = np.asarray(s, float)[o], np.asarray(y, float)[o]
    vals, wts, lo = [], [], []
    for x, v in zip(xs, ys):
        vals.append(v); wts.append(1.0); lo.append(x)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            wts[-2] = w
            vals.pop(); wts.pop(); lo.pop()
    # block boundaries -> knots at each block's first x
    return np.array(lo), np.array(vals)


def isotonic_apply(knots, s):
    kx, ky = knots
    return np.interp(s, kx, ky, left=ky[0], right=ky[-1])


def calibrate(scores_cal, correct_cal, scores_eval, seed=0):
    """Per model: 2-fold cross-fitted isotonic on calibration; full calibration fit for the eval set."""
    m, n = scores_cal.shape
    fold = np.random.default_rng(seed).permutation(n) % 2
    pc = np.zeros_like(scores_cal, dtype=float)
    pe = {}
    for k in range(m):
        for f in (0, 1):
            kn = isotonic_fit(scores_cal[k, fold != f], correct_cal[k, fold != f])
            pc[k, fold == f] = isotonic_apply(kn, scores_cal[k, fold == f])
        kn = isotonic_fit(scores_cal[k], correct_cal[k])
        for name, s in scores_eval.items():
            pe.setdefault(name, np.zeros_like(s, dtype=float))[k] = isotonic_apply(kn, s[k])
    return pc, pe


def lookup_table(correct, labels, groups=None, alpha=TABLE_ALPHA):
    """8 x C per-class accuracy with shrinkage toward each model's mean accuracy."""
    g = labels if groups is None else groups[labels]
    C = 1000 if groups is None else int(groups.max()) + 1
    k = np.stack([np.bincount(g, weights=correct[m].astype(float), minlength=C) for m in range(len(correct))])
    n = np.bincount(g, minlength=C)
    mean = correct.mean(1, keepdims=True)
    return (k + alpha * mean) / (n + alpha)


# ----------------------------------------------------------------------------- analysis

def load_costs(path):
    c = json.loads(Path(path).read_text())["summary"]
    lat = {n: {int(b): v["latency_ms"] for b, v in d.items()} for n, d in c.items()}
    en = {n: {int(b): v["energy_j"] for b, v in d.items()} for n, d in c.items()}
    return {"latency": lat, "energy": en}


def batch_stats(arrs, n, B, shuffles, seed):
    """Batch means of each (M, n) array for `shuffles` random batchings (drop remainder)."""
    out = {k: [] for k in arrs}
    nb = n // B
    for s in range(shuffles):
        p = np.random.default_rng([seed, B, s]).permutation(n)[:nb * B].reshape(nb, B)
        for k, a in arrs.items():
            out[k].append(a[..., p].mean(-1))          # (M, nb)
    return {k: np.stack(v) for k, v in out.items()}     # (S, M, nb)


def fixed_reference(correct_cal, cost, B):
    """Best fixed classifier by calibration accuracy, and the cheapest fixed one within the budget."""
    acc = correct_cal.mean(1) * 100
    best = int(acc.argmax())
    elig = [m for m in range(len(MODELS)) if acc[m] >= acc[best] - BUDGET_PP]
    cheapest = min(elig, key=lambda m: cost[MODELS[m]][B])
    return best, cheapest, acc


def choose_batch(rule, stat, param, cheap_order, ref):
    """stat: dict of (S, M, nb). Returns (S, nb) model index per batch."""
    if rule == "A":                                     # argmax mean P - lambda * relative cost
        P, rel = stat["P"], stat["rel"]
        return (P - param * rel[None, :, None]).argmax(1)
    if rule in ("B", "C"):                              # cheapest model passing the test, else reference
        key = "T" if rule == "B" else "P"
        X = stat[key]
        S, M, nb = X.shape
        out = np.full((S, nb), ref)
        done = np.zeros((S, nb), bool)
        for m in cheap_order:
            if m == ref:
                break
            ok = (X[:, m] >= (X[:, ref] - param if rule == "B" else param)) & ~done
            out[ok] = m
            done |= ok
        return out
    if rule == "pair":                                  # MobileNetV3-Large if mean P(need R101) <= tau
        q = stat["Q"][:, 0]
        return np.where(q <= param, MODELS.index(MNL), ref)
    raise ValueError(rule)


GRIDS = {"A": np.concatenate([[0], np.geomspace(1e-3, 2, 60)]),
         "B": np.linspace(-0.05, 0.3, 36), "C": np.linspace(0.5, 0.99, 50),
         "pair": np.linspace(0, 0.5, 51)}


def evaluate_choice(choice, acc_b, cost_vec, router_cost):
    """acc_b: (S, M, nb) true batch accuracy. Returns accuracy %, mean cost per batch, shares."""
    S, nb = choice.shape
    a = np.take_along_axis(acc_b, choice[:, None, :], 1)[:, 0]
    c = cost_vec[choice] + router_cost
    shares = np.bincount(choice.reshape(-1), minlength=len(MODELS)) / choice.size
    return 100 * a.mean(), float(c.mean()), shares, a


def random_mix(choice, acc_b, perms, seed):
    """Same-share random mix: permute each shuffle's batch->model assignment (keeps shares and cost)."""
    S, nb = choice.shape
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(perms):
        pc = np.stack([rng.permutation(choice[s]) for s in range(S)])
        vals.append(100 * np.take_along_axis(acc_b, pc[:, None, :], 1)[:, 0].mean())
    # exact expectation: each batch gets model m with probability share_m(within its shuffle)
    exact = 100 * float(np.mean([(np.bincount(choice[s], minlength=acc_b.shape[1]) / nb) @ acc_b[s].mean(1)
                                 for s in range(S)]))
    return exact, np.array(vals)


def per_image_counts(chosen_correct, ref_correct, mnl_correct):
    return dict(saves=int((chosen_correct & ~ref_correct).sum()), losses=int((~chosen_correct & ref_correct).sum()),
                rescues=int((chosen_correct & ~ref_correct & ~mnl_correct).sum()),
                rescue_pool=int((~ref_correct & ~mnl_correct).sum()))


def analyze(args):
    R = Roles(args.collect, args.split)
    fits_dir = Path(args.fits)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    costs = load_costs(args.costs)
    sp = R.split
    val = R.labels("val")
    cal, held = np.array(sp["calibration"]), np.array(sp["heldout"])
    rt = np.array(sp["router_train"])
    groups = coarse_of(R)
    sets = {"calibration": ("val", cal), "heldout": ("val", held)}
    if R.has("v2"):
        sets["v2"] = ("v2", None)
    if R.has("train_control"):
        sets["train_control"] = ("train_control", None)

    def corr(name):
        role, idx = sets[name]
        c = R.labels(role)["correct"]
        return c if idx is None else c[:, idx]

    def labs(name):
        role, idx = sets[name]
        l = R.labels(role)["labels"]
        return l if idx is None else l[idx]

    report = {"accuracy": {}, "auroc": [], "selection": [], "batch": [], "notes": []}
    for name in sets:
        report["accuracy"][name] = {m: round(100 * float(v), 3) for m, v in zip(MODELS, corr(name).mean(1))}
    report["accuracy"]["router_train"] = {m: round(100 * float(v), 3)
                                          for m, v in zip(MODELS, val["correct"][:, rt].mean(1))}

    tables = {"val30k": lookup_table(val["correct"][:, rt], val["labels"][rt]),
              "val30k_coarse": lookup_table(val["correct"][:, rt], val["labels"][rt], groups)}
    if R.has("train_control"):
        tc = R.labels("train_control")
        tables["train_control"] = lookup_table(tc["correct"], tc["labels"])   # optimistic control table

    # ---- score families: name -> dict(set -> (8, n) raw scores), plus metadata
    fams = {}
    for d in sorted(fits_dir.iterdir()):
        if not (d / "meta.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        z = np.load(d / "scores.npz")

        def pick(arr_val, name):
            role, idx = sets[name]
            if role == "val":
                return arr_val[idx]
            return z[role] if role in z.files else None

        kind = meta["kind"]
        variants = []
        if kind in ("direct", "probe"):
            variants.append(("score", lambda name: (lambda a: None if a is None else a.T.astype(float))(
                pick(z["val"], name))))
        elif kind in ("class", "coarse"):
            tnames = ["val30k_coarse"] if kind == "coarse" else ["val30k"] + (
                ["train_control"] if "train_control" in tables else [])
            for tn in tnames:
                T = tables[tn]
                variants.append((f"lookup[{tn}]", lambda name, T=T: (lambda p: None if p is None else
                                 T @ p.astype(float).T)(pick(z["val"], name))))
        elif kind == "pairwise":
            variants.append(("pair", lambda name: (lambda a: None if a is None else a.T.astype(float))(
                pick(z["val"], name))))
        for vname, fn in variants:
            key = family_name(kind, meta["arch"], meta["source"], meta["init"]) + (
                "" if vname == "score" else f"|{vname}")
            entry = fams.setdefault(key, dict(kind=kind, arch=meta["arch"], source=meta["source"],
                                              init=meta["init"], variant=vname, seeds={}))
            sc = {name: fn(name) for name in sets}
            if kind in ("class", "coarse"):
                p_val = z["val"].astype(np.float32)
                top = p_val.argmax(1)
                sc["_top_class"] = {name: (top[sets[name][1]] if sets[name][0] == "val" else
                                           (z[sets[name][0]].argmax(1) if sets[name][0] in z.files else None))
                                    for name in sets}
                truth = val["labels"] if kind == "class" else groups[val["labels"]]
                sc["_class_acc"] = {name: float((top[sets[name][1]] == truth[sets[name][1]]).mean())
                                    for name in ("calibration", "heldout")}
            # own-training-image AUROC (underfitting check), direct-type only
            if kind in ("direct", "probe") and meta["source_role"] in ("val", "train_control"):
                ti = z["train_index"]
                src = z["val"] if meta["source_role"] == "val" else z["train_control"]
                sc["_train_auroc"] = [auroc(src[ti, k], R.labels(meta["source_role"])["correct"][k, ti])
                                      for k in range(8)]
            entry["seeds"][meta["seed"]] = sc

    # MobileNetV3-Small max-softmax as a difficulty score for every model (diagnostic).
    fams["diag-mnv3s-maxsoftmax"] = dict(kind="diag", arch="-", source="-", init=None, variant="score",
                                         seeds={0: {name: np.repeat(R.labels(sets[name][0])["conf"][
                                             MODELS.index("mobilenet_v3_small")][sets[name][1] if sets[name][1] is not None else slice(None)][None].astype(float), 8, 0)
                                             for name in sets}})

    # ---- Part 1: AUROC and right-minus-wrong gap per model
    for key, f in sorted(fams.items()):
        if f["kind"] == "pairwise":
            for name in ("calibration", "heldout", "v2"):
                if name not in sets:
                    continue
                c = corr(name)
                need = c[MODELS.index(REFERENCE)] & ~c[MODELS.index(MNL)]
                vals = [auroc(s[name][0], need) for s in f["seeds"].values() if s[name] is not None]
                report["auroc"].append(dict(router=key, set=name, target="R101 right & MNv3-L wrong",
                                            auroc=vals))
            continue
        for name in sets:
            c = corr(name)
            per_seed = []
            for s in f["seeds"].values():
                if s.get(name) is None:
                    continue
                a = [auroc(s[name][k], c[k]) for k in range(8)]
                g = [float(s[name][k][c[k]].mean() - s[name][k][~c[k]].mean()) for k in range(8)]
                per_seed.append((a, g, s.get("_train_auroc")))
            if not per_seed:
                continue
            report["auroc"].append(dict(router=key, set=name, kind=f["kind"], arch=f["arch"], source=f["source"],
                                        per_model_auroc=[[x[0][k] for x in per_seed] for k in range(8)],
                                        per_model_gap=[[x[1][k] for x in per_seed] for k in range(8)],
                                        train_auroc=[x[2] for x in per_seed if x[2] is not None],
                                        class_acc=[s.get("_class_acc") for s in f["seeds"].values()]))

    # ---- Part 2 and 3: selection methods, locked on calibration, per objective
    eval_sets = [s for s in ("heldout", "v2") if s in sets]
    for objective in ("latency", "energy"):
        cost = costs[objective]
        for key, f in sorted(fams.items()):
            if f["kind"] == "diag" or not f["seeds"]:
                continue
            arch = f["arch"]
            rcost = cost.get(arch, {}) if arch in cost else {}
            for seed, s in sorted(f["seeds"].items()):
                if s.get("calibration") is None:
                    continue
                c_cal = corr("calibration")
                if f["kind"] == "pairwise":
                    P_cal, P_ev = None, None
                    Q_cal = s["calibration"]
                    Q_ev = {e: s[e] for e in eval_sets if s.get(e) is not None}
                else:
                    P_cal, P_ev = calibrate(s["calibration"], c_cal,
                                            {e: s[e] for e in eval_sets if s.get(e) is not None})
                T_sets = {}
                if "_top_class" in s:
                    T = tables["val30k_coarse"] if f["kind"] == "coarse" else tables["val30k"]
                    T_sets = {name: T[:, s["_top_class"][name]] for name in ["calibration"] + eval_sets
                              if s["_top_class"].get(name) is not None}
                rules = ["pair"] if f["kind"] == "pairwise" else (["A", "C"] + (["B"] if T_sets else []))
                if f["kind"] == "probe":
                    tag = "diagnostic ceiling (needs a MobileNetV3-Small pass; router cost not counted)"
                elif f["source"].startswith("ctrl") or f["init"]:
                    tag = "control (optimistic train-image labels)"
                elif "train_control" in f["variant"]:
                    tag = "control (optimistic train-image table)"
                else:
                    tag = "development"
                # -- per image (B=1 analysis; costs per image at batch 64)
                per_img = np.array([cost[m][64] / 64 for m in MODELS])
                ref_img = per_img[MODELS.index(REFERENCE)]
                r_img = (rcost.get(64, 0.0) / 64) if f["kind"] != "probe" else float("nan")
                for rule in rules:
                    if rule == "pair":
                        continue
                    for name, P, Tm in [("calibration", P_cal, T_sets.get("calibration"))] + \
                            [(e, P_ev.get(e), T_sets.get(e)) for e in eval_sets]:
                        if P is None or (rule == "B" and Tm is None):
                            continue
                        c = corr(name)
                        ref = MODELS.index(REFERENCE)
                        order = np.argsort(per_img)
                        if rule == "C":
                            ch = np.full(c.shape[1], ref)
                            done = np.zeros(c.shape[1], bool)
                            for m in order:
                                if m == ref:
                                    break
                                ok = (P[m] >= 0.5) & ~done
                                ch[ok] = m
                                done |= ok
                            choices = {0.5: ch}
                        else:
                            choices = {}
                            for prm in GRIDS[rule]:
                                if rule == "A":
                                    choices[prm] = (P - prm * (per_img / ref_img)[:, None]).argmax(0)
                                else:
                                    ch = np.full(c.shape[1], ref)
                                    done = np.zeros(c.shape[1], bool)
                                    for m in order:
                                        if m == ref:
                                            break
                                        ok = (Tm[m] >= Tm[ref] - prm) & ~done
                                        ch[ok] = m
                                        done |= ok
                                    choices[prm] = ch
                        s.setdefault("_img_choices", {})[(objective, rule, name)] = choices
                    # lock on calibration
                    chs = s["_img_choices"].get((objective, rule, "calibration"))
                    if chs is None:
                        continue
                    ref_acc = 100 * c_cal[MODELS.index(REFERENCE)].mean()
                    ok = [(per_img[ch].mean(), prm) for prm, ch in chs.items()
                          if 100 * c_cal[ch, np.arange(len(ch))].mean() >= ref_acc - BUDGET_PP]
                    locked = min(ok)[1] if ok else None
                    for name in ["calibration"] + eval_sets:
                        chd = s["_img_choices"].get((objective, rule, name))
                        if chd is None:
                            continue
                        c = corr(name)
                        prm = locked if locked is not None else (0.5 if rule == "C" else None)
                        if prm is None:
                            row = dict(router=key, seed=seed, objective=objective, rule=rule, set=name, tag=tag,
                                       locked=None, result="no setting meets the calibration budget")
                        else:
                            ch = chd[prm]
                            chosen = c[ch, np.arange(len(ch))]
                            row = dict(router=key, seed=seed, objective=objective, rule=rule, set=name, tag=tag,
                                       locked=float(prm), acc=100 * chosen.mean(),
                                       gap_pp=100 * (chosen.mean() - c[MODELS.index(REFERENCE)].mean()),
                                       saving_pct=100 * (1 - (per_img[ch].mean() + r_img) / ref_img),
                                       shares=(np.bincount(ch, minlength=8) / len(ch)).round(4).tolist(),
                                       meets_budget_on_calibration=bool(ok) or rule == "C",
                                       **per_image_counts(chosen, c[MODELS.index(REFERENCE)], c[MODELS.index(MNL)]))
                        report["selection"].append(row)

                # -- batch level (deployable: one classifier per batch)
                for B in PROBE:
                    cvec = np.array([cost[m][B] for m in MODELS])
                    rc = rcost.get(B, 0.0) if f["kind"] != "probe" else 0.0
                    best, cheapest_fixed, facc = fixed_reference(c_cal, cost, B)
                    ref = MODELS.index(REFERENCE)
                    cheap_order = list(np.argsort(cvec))
                    stats = {}
                    for name in ["calibration"] + eval_sets:
                        c = corr(name)
                        arr = {"acc": c.astype(float)}
                        if f["kind"] == "pairwise":
                            q = Q_cal if name == "calibration" else Q_ev.get(name)
                            if q is None:
                                continue
                            arr["Q"] = q
                        else:
                            P = P_cal if name == "calibration" else P_ev.get(name)
                            if P is None:
                                continue
                            arr["P"] = P
                            if name in T_sets:
                                arr["T"] = T_sets[name]
                        # same batchings for every router (paired comparison across routers)
                        st = batch_stats(arr, c.shape[1], B, SHUFFLES, seed=SET_SEED[name])
                        st["rel"] = cvec / cvec[ref]
                        stats[name] = st
                    for rule in rules:
                        if "calibration" not in stats or (rule == "B" and "T" not in stats["calibration"]):
                            continue
                        stc = stats["calibration"]
                        budget = facc[best] - BUDGET_PP
                        cands = []
                        for prm in GRIDS[rule]:
                            ch = choose_batch(rule, stc, prm, cheap_order, ref)
                            a, cc, _, _ = evaluate_choice(ch, stc["acc"], cvec, rc)
                            if a >= budget:
                                cands.append((cc, float(prm)))
                        baseline_cost = cvec[cheapest_fixed]
                        routed = bool(cands) and min(cands)[0] < baseline_cost
                        prm = min(cands)[1] if routed else None
                        for name, st in stats.items():
                            if rule == "B" and "T" not in st:
                                continue
                            c_ref_cost = cvec[ref]
                            if routed:
                                ch = choose_batch(rule, st, prm, cheap_order, ref)
                                a, cc, shares, _ = evaluate_choice(ch, st["acc"], cvec, rc)
                                rm_exact, rm = random_mix(ch, st["acc"], args.perms, seed=B) \
                                    if name != "calibration" else (float("nan"), np.array([np.nan]))
                            else:
                                ch = np.full((SHUFFLES, st["acc"].shape[2]), cheapest_fixed)
                                a, cc, shares, _ = evaluate_choice(ch, st["acc"], cvec, 0.0)
                                rm_exact, rm = float("nan"), np.array([np.nan])
                            ref_acc = 100 * st["acc"][:, ref].mean()
                            # oracle: per batch, cheapest model with batch accuracy >= ResNet101's (true labels)
                            acc_b = st["acc"]
                            orc = np.full(acc_b[:, 0].shape, ref)
                            dn = np.zeros(orc.shape, bool)
                            for m in cheap_order:
                                if m == ref:
                                    break
                                okm = (acc_b[:, m] >= acc_b[:, ref]) & ~dn
                                orc[okm] = m
                                dn |= okm
                            oa, oc, _, _ = evaluate_choice(orc, acc_b, cvec, 0.0)
                            report["batch"].append(dict(
                                router=key, seed=seed, objective=objective, rule=rule, batch=B, set=name, tag=tag,
                                status="routed" if routed else f"fallback to fixed {MODELS[cheapest_fixed]}",
                                locked=prm, acc=a, gap_pp=a - ref_acc, saving_pct=100 * (1 - cc / c_ref_cost),
                                shares=shares.round(4).tolist(),
                                random_mix_acc=rm_exact, random_mix_gap_pp=(a - rm_exact) if routed else None,
                                random_mix_p=float((rm >= a).mean()) if routed and name != "calibration" else None,
                                oracle_saving_pct=100 * (1 - oc / c_ref_cost), oracle_acc=oa,
                                best_fixed_on_cal=MODELS[best], cheapest_eligible_fixed=MODELS[cheapest_fixed]))

    write_json(out / "analysis.json", json.loads(json.dumps(report, default=lambda o: o.tolist()
                                                            if isinstance(o, np.ndarray) else float(o))))
    (out / "results.md").write_text(render(report), encoding="utf-8")
    log(analysis=str(out / "results.md"))


# ----------------------------------------------------------------------------- report

def mmm(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return "-"
    return f"{np.mean(v):.4f} [{min(v):.4f}, {max(v):.4f}]" if len(v) > 1 else f"{v[0]:.4f}"


def render(rep):
    L = ["# ImageNet router study (pretrained torchvision classifiers, no fine-tuning)", "",
         "Sets: router_train (30k val), calibration (10k val, locking only), heldout (10k val), v2 (ImageNetV2, "
         "second held-out), train_control (ImageNet train images: optimistic labels, control only).",
         "Seeds: mean [min, max]. AUROC 0.5 = chance.", "", "## Fixed classifier accuracy (%)", "",
         "| set | " + " | ".join(MODELS) + " |", "|---" * (len(MODELS) + 1) + "|"]
    for name, a in rep["accuracy"].items():
        L.append(f"| {name} | " + " | ".join(f"{a[m]:.2f}" for m in MODELS) + " |")
    L += ["", "## Per-model correctness AUROC and right-minus-wrong score gap (mean over the 8 models)", "",
          "| router | set | mean AUROC | mean gap | own-train AUROC | min/max model AUROC (seed mean) | class acc |",
          "|---|---|---|---|---|---|---|"]
    for r in rep["auroc"]:
        if "per_model_auroc" not in r:
            L.append(f"| {r['router']} | {r['set']} | {mmm(r['auroc'])} | - | - | target: {r['target']} | - |")
            continue
        pm = np.array(r["per_model_auroc"])            # (8, seeds)
        gp = np.array(r["per_model_gap"])
        tr = [float(np.mean(x)) for x in r["train_auroc"]]
        ca = [x.get(r["set"]) for x in r["class_acc"] if x] if r.get("class_acc") else []
        L.append(f"| {r['router']} | {r['set']} | {mmm(pm.mean(0).tolist())} | {mmm(gp.mean(0).tolist())} | "
                 f"{mmm(tr)} | {pm.mean(1).min():.3f} / {pm.mean(1).max():.3f} | {mmm([x for x in ca if x is not None])} |")
    for objective in ("latency", "energy"):
        L += ["", f"## Per-image selection, objective = {objective} (B=1 analysis, costs per image at B=64)", "",
              "| router | rule | set | tag | gap vs R101 pp | saving % | saves | losses | rescues/pool |",
              "|---|---|---|---|---|---|---|---|---|"]
        rows = [r for r in rep["selection"] if r["objective"] == objective and "acc" in r]
        groups = {}
        for r in rows:
            groups.setdefault((r["router"], r["rule"], r["set"], r["tag"]), []).append(r)
        for (rt, rule, st, tag), rs in sorted(groups.items()):
            L.append(f"| {rt} | {rule} | {st} | {tag} | {mmm([x['gap_pp'] for x in rs])} | "
                     f"{mmm([x['saving_pct'] for x in rs])} | {np.mean([x['saves'] for x in rs]):.0f} | "
                     f"{np.mean([x['losses'] for x in rs]):.0f} | {np.mean([x['rescues'] for x in rs]):.0f}/"
                     f"{rs[0]['rescue_pool']} |")
        L += ["", f"## Batch-level policies (one classifier per batch), objective = {objective}", "",
              "Locked on calibration with the 1 pp budget vs the best fixed classifier; fallback rows are not routing.",
              "", "| router | rule | B | set | routed seeds | gap vs R101 pp | saving % | routed minus same-share random pp | p | oracle saving % |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        rows = [r for r in rep["batch"] if r["objective"] == objective and r["set"] != "calibration"]
        groups = {}
        for r in rows:
            groups.setdefault((r["router"], r["rule"], r["batch"], r["set"]), []).append(r)
        for (rt, rule, B, st), rs in sorted(groups.items()):
            routed = [x for x in rs if x["status"] == "routed"]
            L.append(f"| {rt} | {rule} | {B} | {st} | {len(routed)}/{len(rs)} | "
                     f"{mmm([x['gap_pp'] for x in routed]) if routed else 'fallback'} | "
                     f"{mmm([x['saving_pct'] for x in routed]) if routed else '-'} | "
                     f"{mmm([x['random_mix_gap_pp'] for x in routed]) if routed else '-'} | "
                     f"{mmm([x['random_mix_p'] for x in routed]) if routed else '-'} | "
                     f"{np.mean([x['oracle_saving_pct'] for x in rs]):.1f} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("--collect", required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--seed", type=int, default=42)
    t = sub.add_parser("train")
    t.add_argument("--collect", required=True)
    t.add_argument("--split", required=True)
    t.add_argument("--output", required=True)
    t.add_argument("--plan", action="append", required=True, choices=sorted(PLANS))
    t.add_argument("--big-epochs", type=int, default=12)
    t.add_argument("--max-epochs", type=int, default=0, help="cap (smoke tests only)")
    a = sub.add_parser("analyze")
    a.add_argument("--collect", required=True)
    a.add_argument("--split", required=True)
    a.add_argument("--fits", required=True)
    a.add_argument("--costs", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--perms", type=int, default=500)
    args = p.parse_args(argv)
    {"split": split, "train": train, "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
