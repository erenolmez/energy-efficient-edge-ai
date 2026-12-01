"""Shared router suite: policy logic (numpy) and a backend-neutral GPU executor (torch).

Used by hpc/a40_routers2.py (A40, TensorRT engines) and pc_tests/cascades_pc_test.py (RTX 2060,
PyTorch FP16). One request = B images; a policy runs a FIRST stage on the whole request, then
optional sub-batches ("groups") on other bank models, then one ResNet101 sub-batch. Decisions are
made on the host from the first stage's outputs (and, for verify / chain policies, from the groups'
outputs), exactly as in the offline replay.

First-stage keys: a bank model index 0..7, "r8" (ResNet8 router, confidence only) or "r8w2"
(ResNet8 at 2x width with a correctness head: 100 logits + 9 P(correct) columns, bank 0..7 and its
own answer). The r8w2 router's own answer is answering model OWN = 8.

Families (all from hpc/a40_cascades.py plus the overnight PC routers):
  fixed, cascade, batch-rerun, greedy-r8, two-threshold (incl. agreement: t_hard=-1, t_mid=2,
  verify), jump-class                                   -- as in hpc/a40_cascades.py
  greedy        router r8w2 confidence; least-confident share -> ResNet101, rest -> MNv3-L
  head-8way     r8w2 head: per image the cheapest option (own answer first, then bank models by
                B1 cost) with P(option) >= P(ResNet101) - margin; one sub-batch per chosen model
  class-strength the same choice from a table T[router-predicted class, option] built on development
  chain3        R18 first; conf < t1 -> MNv3-L sub-batch; of those, MNv3-L conf < t2 -> ResNet101
  head-batch    r8w2 head summed over the request: the WHOLE request goes to the cheapest option with
                sum P(option) >= sum P(ResNet101) - margin * B (one model per request, no per-image
                split; the low-overhead batch-level router)
  class-batch   the same one-model-per-request rule, but the expected accuracy of option o on image i is
                sum_c p_router(c | i) * T[c, o], T = per-TRUE-class accuracy table built on development
                images (router class probabilities x class statistics)
"""
from __future__ import annotations

import time

import numpy as np

OWN = 8
# Dropped after the job 4/5 held-out runs (eren, 30 Nov): ResNet8 greedy (misses the 1 pp budget at most B; chain3 does the
# same job better) and the two-threshold cascade (chain3 and the good-enough jump do it better). Results stay in the summaries.
REMOVED_FAMILIES = ("greedy-r8", "greedy", "two-threshold")
BATCH_LEVEL = ("fixed", "batch-rerun", "head-batch", "class-batch")   # one decision per request: random control across the stream
MODEL_FIRST = ("cascade", "batch-rerun", "two-threshold", "jump-class", "chain3")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def first_of(pol, mnl):
    fam = pol["family"]
    if fam == "fixed":
        return int(pol["model"])
    if fam == "greedy-r8":
        return "r8"
    if fam == "greedy":
        return pol.get("router", "r8w2")
    if fam in ("head-8way", "class-strength", "head-batch", "class-batch", "class-8way"):
        return pol.get("router", "r8w2")          # any 109-column router (ResNet8x2 or a TinyCNN variant)
    return int(pol.get("first", mnl))


def option_choice(P, order, ref, margin):
    """P: b x 9 (bank 0..7, own 8). First option in cost `order` with P >= P[ref] - margin."""
    ok = P[:, order] >= P[:, [ref]] - margin - 1e-9
    return np.asarray(order)[ok.argmax(1)]


def good_enough_choice(T, order, margin):
    """Per class c: the first model in cost `order` with T[c, j] >= max_j T[c, j] - margin."""
    best = T[:, order].max(1, keepdims=True)
    ok = T[:, order] >= best - margin - 1e-12
    return np.asarray(order)[ok.argmax(1)]


def decide2(pol, L, ref, mnl):
    """L: first-stage outputs of one request: conf (b,), pred (b,), P (b x 9, r8w2 only).
    Returns (groups {model: idx}, direct mask -> ResNet101, verify, esc2 (model, t) or None)."""
    fam = pol["family"]
    conf = np.asarray(L["conf"], float)
    b = len(conf)
    groups, direct, verify, esc2 = {}, np.zeros(b, bool), False, None
    first = first_of(pol, mnl)
    if fam == "fixed":
        return groups, direct, False, None
    if fam in ("greedy-r8", "greedy"):
        up = np.zeros(b, bool)
        if b == 1:
            up[:] = conf < pol["t"]
        else:
            up[np.argsort(conf, kind="stable")[:int(round(pol["share"] * b))]] = True
        if (~up).any():
            groups[mnl] = np.flatnonzero(~up)
        return groups, up, False, None
    if fam == "cascade":
        direct = conf < pol["t"]
    elif fam == "batch-rerun":
        direct[:] = conf.mean() < pol["t"]
    elif fam == "two-threshold":
        direct = conf < pol["t_hard"]
        med = ~direct & (conf < pol["t_mid"])
        if med.any():
            groups[int(pol["mid"])] = np.flatnonzero(med)
        verify = bool(pol["verify"])
    elif fam == "jump-class":
        unc = conf < pol["t"]
        ch = np.asarray(pol["choice"])[np.asarray(L["pred"])]
        direct = unc & (ch == ref)
        for m in np.unique(ch[unc]):
            if int(m) not in (first, ref):
                groups[int(m)] = np.flatnonzero(unc & (ch == m))
        verify = bool(pol.get("verify", False))
    elif fam == "chain3":
        sel = conf < pol["t1"]
        if sel.any():
            groups[int(pol["mid"])] = np.flatnonzero(sel)
        esc2 = (int(pol["mid"]), float(pol["t2"]))
    elif fam in ("head-batch", "class-batch"):
        S = np.asarray(L["P"], float).sum(0)
        o = next(int(j) for j in pol["order"] if S[j] >= S[ref] - pol["margin"] * b - 1e-9)
        if o == ref:
            direct[:] = True
        elif o != OWN:
            groups[o] = np.arange(b)
    elif fam in ("head-8way", "class-strength", "class-8way"):
        if fam in ("head-8way", "class-8way"):
            ch = option_choice(np.asarray(L["P"], float), pol["order"], ref, pol["margin"])
        else:
            ch = np.asarray(pol["choice"])[np.asarray(L["pred"])]
        direct = ch == ref
        for m in np.unique(ch):
            if int(m) not in (OWN, ref):
                groups[int(m)] = np.flatnonzero(ch == m)
    else:
        raise ValueError(fam)
    return groups, direct, verify, esc2


def resolve2(first, groups, direct, verify, esc2, first_pred, gpred, gconf, ref):
    """Final ResNet101 mask and the answering model of every image (OWN = r8w2's own answer)."""
    r = np.asarray(direct, bool).copy()
    lab0 = first if isinstance(first, (int, np.integer)) else (-1 if first == "r8" else OWN)
    label = np.full(len(r), lab0)
    for m, idx in groups.items():
        label[idx] = m
        if verify:
            r[idx[np.asarray(gpred[m]) != np.asarray(first_pred)[idx]]] = True
        if esc2 is not None and m == esc2[0]:
            r[idx[np.asarray(gconf[m]) < esc2[1]]] = True
    label[r] = ref
    require((label >= 0).all(), "Every image needs an answering model")
    return r, label


def local_outputs(first, ix, preds, confs, P, pol=None, Q=None):
    """First-stage outputs of one request from the global arrays. preds/confs: dict key -> (n,).
    class-batch: P = router class probabilities Q (n x 100) times the policy's class table (100 x 9)."""
    if pol is not None and pol["family"] in ("class-batch", "class-8way"):
        require(Q is not None, "class-batch needs the router class probabilities Q")
        return dict(conf=confs[first][ix], pred=preds[first][ix], P=np.asarray(Q)[ix] @ np.asarray(pol["table"], float))
    if isinstance(P, dict):                      # one P matrix per router key
        P = P.get(first)
    return dict(conf=confs[first][ix], pred=preds[first][ix], P=None if P is None else P[ix])


def simulate2(pol, bt, preds, confs, P, ref, mnl, Q=None):
    """Offline replay. preds/confs: dict key (0..7, 'r8', 'r8w2') -> (n,). Returns calls
    [(first, [(model, n), ...], extra_sync)] and answering-model labels (nb x B)."""
    first = first_of(pol, mnl)
    calls, labels = [], np.zeros(bt.shape, int)
    for k, ix in enumerate(bt):
        L = local_outputs(first, ix, preds, confs, P, pol, Q)
        groups, direct, verify, esc2 = decide2(pol, L, ref, mnl)
        gp = {m: preds[m][ix[idx]] for m, idx in groups.items()}
        gc = {m: confs[m][ix[idx]] for m, idx in groups.items()}
        r, label = resolve2(first, groups, direct, verify, esc2, L["pred"], gp, gc, ref)
        sub = [(m, len(idx)) for m, idx in groups.items()] + ([(ref, int(r.sum()))] if r.any() else [])
        calls.append((first, sub, bool((verify or esc2 is not None) and groups)))
        labels[k] = label
    return calls, labels


def request_cost2(call, b, table, obj):
    first, sub, extra = call
    k = 0 if obj == "latency" else 1
    c = table["first"][str(first)][str(b)][k]
    for m, n in sub:
        c += table["sub"][str(m)][n][k]
    if extra:
        c += table["sync"][k]
    return c


# ------------------------------------------------------------------ executor (torch, backend-neutral)

class Executor:
    """backend: object with
         stream                 torch.cuda.Stream the work runs on
         prep128(raw) -> x      (b,3,128,128) on the GPU, raw = (b,32,32,3) uint8 on the GPU
         prep32(raw) -> x32
         bank(j, x) -> logits   (n,100), enqueued on the current stream
         router(key, x32) -> out  'r8': (n,100) logits; 'r8w2': (n,109) logits + P(correct)
       pad_to: optional {model: [size for n]} (TensorRT static-profile padding)."""

    def __init__(self, backend, ref, mnl, max_batch=128, pad_to=None):
        import torch
        self.t, self.be, self.ref, self.mnl, self.pad_to = torch, backend, ref, mnl, pad_to
        pin = dict(pin_memory=True)
        self.ids_h = torch.empty(max_batch, dtype=torch.int64, **pin)
        self.conf_h = torch.empty(max_batch, dtype=torch.float32, **pin)
        self.pred_h = torch.empty(max_batch, dtype=torch.int64, **pin)
        self.P_h = torch.empty((max_batch, 9), dtype=torch.float32, **pin)
        self.idx_h = torch.empty(4 * max_batch, dtype=torch.int64, **pin)
        self.idx_d = torch.empty(4 * max_batch, dtype=torch.int64, device="cuda")
        self.gp_h = torch.empty(max_batch, dtype=torch.int64, **pin)
        self.gc_h = torch.empty(max_batch, dtype=torch.float32, **pin)
        self.tables = {}

    def _first(self, first, raw, x, b, table=None):
        t = self.t
        if isinstance(first, str):
            out = self.be.router(first, self.be.prep32(raw)).float()
            q = out[:, :100].softmax(1)
            c, p = q.max(1)
            if table is not None:                      # class-batch: expected accuracy from class statistics
                key = id(table)
                if key not in self.tables:
                    self.tables[key] = t.tensor(np.asarray(table, np.float32), device="cuda")
                self.P_h[:b].copy_(q @ self.tables[key], non_blocking=True)
            elif first != "r8":
                self.P_h[:b].copy_(out[:, 100:109], non_blocking=True)
        else:
            c, p = self.be.bank(first, x).float().softmax(1).max(1)
        self.conf_h[:b].copy_(c, non_blocking=True)
        self.pred_h[:b].copy_(p, non_blocking=True)
        self.be.stream.synchronize()
        L = dict(conf=self.conf_h[:b].numpy().copy(), pred=self.pred_h[:b].numpy().copy(),
                 P=self.P_h[:b].numpy().copy() if isinstance(first, str) and first != "r8" else None)
        ans = p if first != "r8" else t.empty(b, dtype=t.int64, device="cuda")
        return L, ans

    def _sub(self, m, idx, x, off):
        """Gather idx from x (padded when cheaper), run model m; returns (pred tensor, conf tensor, new off)."""
        k = len(idx)
        up = self.pad_to[m][k] if self.pad_to else k
        arr = np.concatenate([idx, np.full(up - k, idx[0])]) if up != k else idx
        self.idx_h[off:off + up].copy_(self.t.from_numpy(np.ascontiguousarray(arr, dtype=np.int64)))
        d = self.idx_d[off:off + up]
        d.copy_(self.idx_h[off:off + up], non_blocking=True)
        c, p = self.be.bank(m, x.index_select(0, d)).float().softmax(1).max(1)
        return d[:k], p[:k], c[:k], off + up

    def serve(self, pol, raw, b):
        """Serve one request; returns the class IDs on the host (numpy)."""
        x = self.be.prep128(raw)
        first = first_of(pol, self.mnl)
        if pol["family"] == "fixed":
            self.ids_h[:b].copy_(self.be.bank(first, x).argmax(1), non_blocking=True)
            self.be.stream.synchronize()
            return self.ids_h[:b].numpy().copy()
        L, ans = self._first(first, raw, x, b, pol.get("table") if pol["family"] == "class-batch" else None)
        groups, direct, verify, esc2 = decide2(pol, L, self.ref, self.mnl)
        off, goff, slots = 0, 0, {}
        need = (verify or esc2 is not None) and bool(groups)
        for m, idx in groups.items():
            d, p, c, off = self._sub(m, idx, x, off)
            ans.index_copy_(0, d, p)
            if need:
                self.gp_h[goff:goff + len(idx)].copy_(p, non_blocking=True)
                self.gc_h[goff:goff + len(idx)].copy_(c, non_blocking=True)
                slots[m] = (goff, len(idx)); goff += len(idx)
        r = direct
        if need:
            self.be.stream.synchronize()
            gp = {m: self.gp_h[o:o + k].numpy() for m, (o, k) in slots.items()}
            gc = {m: self.gc_h[o:o + k].numpy() for m, (o, k) in slots.items()}
            r, _ = resolve2(first, groups, direct, verify, esc2, L["pred"], gp, gc, self.ref)
        ridx = np.flatnonzero(r)
        if len(ridx):
            d, p, _, off = self._sub(self.ref, ridx, x, off)
            ans.index_copy_(0, d, p)
        self.ids_h[:b].copy_(ans, non_blocking=True)
        self.be.stream.synchronize()
        return self.ids_h[:b].numpy().copy()


def measure_serial(step, nb, b, energy, min_seconds, warmup_seconds):
    """Warm up, then run requests 0..nb-1 at least once and until min_seconds. step(i) -> ids or None.
    Returns (times_s, energy_mJ or None, served (nb x b, -1 where none))."""
    t_end = time.perf_counter() + warmup_seconds
    i = 0
    while time.perf_counter() < t_end:
        step(i % nb); i += 1
    served = np.full((nb, b), -1)
    times = []
    e0 = energy() if energy else None
    start = time.perf_counter(); k = 0
    while k < nb or time.perf_counter() - start < min_seconds:
        t0 = time.perf_counter(); got = step(k % nb); times.append(time.perf_counter() - t0)
        if k < nb and got is not None:
            served[k] = got
        k += 1
    e1 = energy() if energy else None
    return times, (None if e0 is None else e1 - e0), served
