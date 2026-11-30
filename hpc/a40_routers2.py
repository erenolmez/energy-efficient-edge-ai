"""Job 5: the overnight PC routers on the A40, locked on calibration, then one held-out run.

Routers (hpc/router_suite.py has the exact rules):
  greedy          ResNet8 at 2x width (CIFAR-native 32 px, ~320k params, trained on the 40k
                  classifier_train images only) first; its least-confident share -> ResNet101, the
                  rest -> MNv3-L
  head-8way       the same router with a correctness head (MLP on its 128-d features + confidence ->
                  P(right) for the 8 bank models and its own answer), trained on DEVELOPMENT images;
                  per image the cheapest option with P >= P(ResNet101) - margin
  class-strength  the router's predicted class indexes a table of per-class accuracy of the 9 options,
                  built on development images (shrunk toward each option's overall accuracy)
  jump-good-enough MNv3-L first; its least-confident share jumps to, per MNv3-L predicted class, the
                  CHEAPEST bank model within `margin` of the best bank model on that class (table on
                  development uncertain images) -- not the best one, so more classes go to cheap models
  head-batch      the r8w2 head summed over the request picks ONE model for the whole request (cheapest
                  option with sum P >= sum P(ResNet101) - margin * B): no per-image split
  class-batch     ResNet8x2 class probabilities x per-true-class accuracy table of the 9 options (development)
                  -> expected accuracy per option per image, summed over the request; ONE model for the
                  whole request (cheapest with sum >= sum(ResNet101) - margin * B)
  chain3          R18 -> MNv3-L -> ResNet101 confidence chain (two shares)
  agree           MNv3-L and a second cheap model both run; agreement is answered, disagreement -> ResNet101
                  (R18 + MNv3-L, MNv3-S + MNv3-L)
  fixed           each bank model alone (fallback candidates)

Also a router ablation (hpc/router_ablation.py): TinyCNN pretrained on the same 40k images + the same head,
and TinyCNN trained on correctness labels only (8k / 3k), scored by AUROC/Brier and router latency.

Roles, lock rule, A40 measurement and labels are those of hpc/a40_cascades.py: development =
classifier_validation + router_train (thresholds, head, tables), calibration = router_calibration 2k
(one setting per family, B and objective: cheapest within 1 pp of ResNet101, and a no-loss point;
fixed classifiers compete, so fallback is explicit), held-out = official test 10k, once, with the lock
(a follow-up comparison: the test set has been seen before). The router + head is one TensorRT FP16
engine (100 logits + 9 probabilities); the bank engines are stage A's. Serial serving, one request in
flight, sub-batches padded to static profiles where the measured cost table says it is cheaper.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from hpc.a40_serving import make_stream, require, sha256, summarize_times, write, log
from hpc.a40_cascades import (threshold, class_table, accuracy_and_random, pad_size, boot_ci, lock_choice,
                              BATCHES, OBJECTIVES, REFERENCE, FIRST, MAX_BATCH, SIZE, STATIC, BUDGET_PP,
                              DEV_ROLES, CAL_ROLE, SHRINK, SHORT)
from hpc.router_suite import OWN, BATCH_LEVEL, REMOVED_FAMILIES, first_of, good_enough_choice, simulate2, request_cost2, Executor, measure_serial

SEED = 42
EPOCHS = 60
WIDTH = 2
GRID = {
    "greedy": [dict(share=s) for s in (0.25, 0.50, 0.75)],
    "head-8way": [dict(margin=m) for m in (0.0, 0.01, 0.02, 0.05)],
    "class-strength": [dict(margin=m) for m in (0.0, 0.02, 0.05)],
    "jump-good-enough": [dict(keep=k, margin=m) for k in (0.70, 0.80) for m in (0.0, 0.02, 0.05, 0.10)],   # 0.0 = best-class jump
    "cascade": [dict(share=s) for s in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)],
    "head-batch": [dict(margin=m) for m in (0.0, 0.01, 0.02, 0.05)],
    "class-batch": [dict(margin=m) for m in (0.0, 0.01, 0.02, 0.05)],
    "chain3": [dict(s1=a, s2=c) for a, c in ((0.25, 0.25), (0.35, 0.35), (0.5, 0.25), (0.5, 0.5))],
    "agree": [dict(mid="resnet18"), dict(mid="mobilenetv3_small")],
}
FAMILIES = tuple(f for f in GRID if f not in REMOVED_FAMILIES) + ("fixed",)   # greedy dropped


def family_own_locks(grid_rows, main_locked, families, batches, objectives=OBJECTIVES, budget_pp=BUDGET_PP):
    """Every router family gets its OWN locked setting per (B, objective), even when it loses calibration:
    the cheapest setting of that family within `budget_pp` of ResNet101 on calibration, else its most
    accurate setting (within_budget=False). selected=True when the main lock (family + fixed fallbacks)
    picked the same setting for that family and B; otherwise the arm is reported as 'not selected'."""
    chosen = {}
    for fam in families:
        for b in batches:
            rows = [r for r in grid_rows if r["family"] == fam and r["batch"] == b]
            if not rows:
                continue
            main = {v["policy"]["name"] for v in main_locked.values()
                    if v["family"] == fam and v["batch"] == b and not v["fallback"]}
            for o in objectives:
                ok = [r for r in rows if r["gap_pp"] >= -budget_pp - 1e-9]
                best = (min(ok, key=lambda r: (r["cost"][o], -r["acc"])) if ok
                        else max(rows, key=lambda r: (r["acc"], -r["cost"][o])))
                chosen[f"{fam}|{b}|{o}|family-own"] = dict(
                    family=fam, batch=b, objective=o, target="family-own", fallback=False, within_budget=bool(ok),
                    selected=best["policy"]["name"] in main, policy=best["policy"], cal_acc=best["acc"],
                    cal_gap_pp=best["gap_pp"], cal_lift_pp=best["lift_pp"], predicted_saving_pct=best["saving_pct"][o],
                    shares=best["shares"])
    return chosen


def router_net(width=WIDTH, classes=100):
    """CIFAR ResNet8 with channels 16w/32w/64w; features() = pooled penultimate."""
    from torch import nn
    import torch.nn.functional as F

    class Block(nn.Module):
        def __init__(self, cin, cout, s):
            super().__init__()
            self.c1 = nn.Conv2d(cin, cout, 3, s, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
            self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
            self.sc = (nn.Sequential() if s == 1 and cin == cout else
                       nn.Sequential(nn.Conv2d(cin, cout, 1, s, bias=False), nn.BatchNorm2d(cout)))

        def forward(self, x):
            return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.sc(x))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            c = [16 * width, 32 * width, 64 * width]
            self.dim = c[2]
            self.stem = nn.Sequential(nn.Conv2d(3, c[0], 3, 1, 1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU())
            self.layers = nn.Sequential(Block(c[0], c[0], 1), Block(c[0], c[1], 2), Block(c[1], c[2], 2))
            self.fc = nn.Linear(c[2], classes)

        def features(self, x):
            return F.adaptive_avg_pool2d(self.layers(self.stem(x)), 1).flatten(1)

        def forward(self, x):
            return self.fc(self.features(x))

    return Net()


def head_net(dim, hidden=64, outputs=9):
    from torch import nn
    import torch

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mu", torch.zeros(dim + 1)); self.register_buffer("sd", torch.ones(dim + 1))
            self.mlp = nn.Sequential(nn.Linear(dim + 1, hidden), nn.ReLU(), nn.Linear(hidden, outputs))

        def forward(self, z):
            return self.mlp((z - self.mu) / self.sd)

    return Head()


def fused_net(net, head):
    from torch import nn
    import torch

    class Fused(nn.Module):
        def __init__(self):
            super().__init__()
            self.net, self.head = net, head

        def forward(self, x):
            h = self.net.features(x)
            lg = self.net.fc(h)
            c = lg.softmax(1).max(1, keepdim=True).values
            return torch.cat([lg, self.head(torch.cat([h, c], 1)).sigmoid()], 1)

    return Fused()


def train_router(args):
    """Both 40k-pretrained routers: ResNet8x2 (the router) and TinyCNN (the pretraining ablation)."""
    from hpc.router_ablation import tiny_net
    out = args.output / "router"
    metas = {}
    for key, ck, build, arch in (("router", out / f"resnet8w{WIDTH}-s{SEED}.pt", router_net, f"cifar_resnet8_w{WIDTH}"),
                                 ("tinycnn_pre40k", out / f"tinycnn-pre40k-s{SEED}.pt", tiny_net, "tinycnn48")):
        metas[key] = _train_classifier(args, ck, build, arch)
    write(out / "router.json", dict(metas["router"], tinycnn_pre40k=metas["tinycnn_pre40k"]))


def _train_classifier(args, ck, build, arch):
    import torch
    import torch.nn.functional as F
    from torchvision.datasets import CIFAR100
    from hpc.clean_protocol import validate_split
    from hpc.scratch_recipes import make_plan

    out = ck.parent
    if ck.exists():
        log(event="train_skip", checkpoint=str(ck))
        return dict(torch.load(ck, map_location="cpu", weights_only=False)["meta"], checkpoint=str(ck), sha256=sha256(ck))
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads((args.base / "split_seed42.json").read_text())
    ds = CIFAR100(args.data, train=True, download=False)  # never the test set
    validate_split(split, ds.targets)
    labels = np.asarray(ds.targets)
    tr = np.asarray(split["indices"]["classifier_train"]); va = np.asarray(split["indices"]["classifier_validation"])
    plan = make_plan()
    mu = torch.tensor(plan["normalization_mean"], device="cuda").view(1, 3, 1, 1)
    sd = torch.tensor(plan["normalization_std"], device="cuda").view(1, 3, 1, 1)
    data = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    net = build().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=EPOCHS * (len(tr) // 128), pct_start=0.15, anneal_strategy="cos")
    scaler = torch.amp.GradScaler()
    Xtr, Ytr = data[tr].cuda(), torch.as_tensor(labels[tr], device="cuda")

    def prep(xb, aug):
        x = xb.float().div_(255)
        if aug:
            x = F.pad(x, (4, 4, 4, 4), mode="reflect")
            i, j = rng.integers(0, 9, 2)
            x = x[:, :, i:i + 32, j:j + 32]
            flip = torch.rand(len(x), device="cuda") < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
        return ((x - mu) / sd).contiguous(memory_format=torch.channels_last)

    t0 = time.time()
    for ep in range(EPOCHS):
        net.train()
        for idx in torch.randperm(len(tr), device="cuda").split(128):
            if len(idx) < 128:
                continue
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(net(prep(Xtr[idx], True)), Ytr[idx])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        if ep % 10 == 9:
            log(event="train", epoch=ep + 1, loss=float(loss), seconds=time.time() - t0)
    net.eval()
    with torch.inference_mode():
        pv = torch.cat([net(prep(data[va[s:s + 1000]].cuda(), False)).argmax(1).cpu() for s in range(0, len(va), 1000)])
    meta = dict(architecture=arch, params=sum(p.numel() for p in net.parameters()), seed=SEED,
                epochs=EPOCHS, train_role="classifier_train", images=len(tr),
                classifier_validation_accuracy=100 * float((pv.numpy() == labels[va]).mean()),
                recipe="as hpc/a40_cascades.py ResNet8 (SGD nesterov one-cycle 0.1, wd 5e-4, crop+flip, FP16 autocast, last epoch)")
    tmp = ck.with_suffix(".tmp")
    torch.save(dict(state={k: v.float().cpu() for k, v in net.state_dict().items()}, meta=meta), tmp)
    tmp.replace(ck)
    log(event="train_done", **meta)
    return dict(meta, checkpoint=str(ck), sha256=sha256(ck))


def train_head(feats, conf, targets, dev_mask, seed=SEED, epochs=400):
    """MLP head on development images only: inputs (features, confidence), 9 BCE targets."""
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    z = torch.as_tensor(np.concatenate([feats, conf[:, None]], 1)[dev_mask], dtype=torch.float32, device="cuda")
    y = torch.as_tensor(targets[:, dev_mask].T, dtype=torch.float32, device="cuda")
    head = head_net(feats.shape[1]).cuda()
    head.mu.copy_(z.mean(0)); head.sd.copy_(z.std(0).clamp_min(1e-6))
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        for idx in torch.randperm(len(z), device="cuda").split(512):
            loss = F.binary_cross_entropy_with_logits(head(z[idx]), y[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return head.eval(), float(loss)


def auroc(score, y):
    y = np.asarray(y, bool); s = np.asarray(score, float)
    r = np.argsort(np.argsort(s)) + 1.0
    npos, nneg = y.sum(), (~y).sum()
    return float((r[y].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1))


def run(args):
    import torch
    import torch.nn.functional as F
    from torchvision.datasets import CIFAR100
    import tensorrt as trt
    import pynvml
    import inspect

    from hpc.a40_engines import match_device
    from hpc.clean_protocol import validate_split
    from hpc.scratch_recipes import make_plan

    heldout = args.phase in ("heldout", "family-locks", "tiny-trt", "no-r101")
    nor = args.phase == "no-r101"              # ResNet101 removed from the bank: refit on dev, lock on cal, test, all in one run
    extra = args.phase in ("family-locks", "tiny-trt")   # test-set follow-up of every family's own lock not already timed
    tiny_trt = args.phase == "tiny-trt"        # the same TinyCNN locks, re-timed with TensorRT FP16 router engines
    require(os.environ.get("SLURM_JOB_ID"), "Run on a Slurm allocation, not a login node")
    require(torch.cuda.is_available(), "Needs the A40")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.cuda.get_device_name(0)
    require("A40" in gpu or args.allow_other_gpu, f"Expected an A40, got {gpu}")
    out = args.output / ("heldout_no_r101" if nor else "heldout_tiny_trt" if tiny_trt else "heldout_family_locks" if extra else "heldout" if heldout else "calibration")
    require(not out.exists(), f"{out} exists; each phase runs once")
    code_sha = {p.name: sha256(p) for p in (Path(__file__), Path(__file__).with_name("router_suite.py"),
                                            Path(__file__).with_name("router_ablation.py"))}
    engines_json = json.loads((args.stage_a / "engines.json").read_text())
    names = [m["model"] for m in engines_json["engines"]]
    require(len(names) == 8 and REFERENCE in names and FIRST in names, "Stage A must hold all eight engines")
    require(engines_json["device"]["name"] == gpu, "GPU model differs from stage A")
    ref, mnl = names.index(REFERENCE), names.index(FIRST)
    r_ck = args.output / "router" / f"resnet8w{WIDTH}-s{SEED}.pt"
    require(r_ck.exists(), f"Router checkpoint missing: {r_ck} (run --phase train)")
    lock = None
    if heldout:
        lock = json.loads((args.output / "calibration" / "lock.json").read_text())
        require(lock.get("phase") == "calibration" and lock.get("test_evaluated") is False, "Not a calibration lock")
        for path, digest in lock["files"].items():
            require(sha256(path) == digest, f"Locked file changed: {path}")
        if extra or nor:   # policy code may have grown since the lock; only the locked files (engines, head) must match
            code_note = {k: ("same" if lock["code_sha256"].get(k) == v else "changed since lock") for k, v in code_sha.items()}
            log(event="code_vs_lock", **code_note)
        else:
            require(lock["code_sha256"] == code_sha, "Router code changed since the lock")
    out.mkdir(parents=True)
    (out / "engines").mkdir()

    split = json.loads((args.base / "split_seed42.json").read_text())
    plan = make_plan()
    if heldout:
        ds = CIFAR100(args.data, train=False, download=False)
        require(len(ds) == 10000, "Expected the official 10k CIFAR-100 test set")
        images, labels = np.ascontiguousarray(ds.data), np.asarray(ds.targets, int)
        role = np.full(len(labels), 2)
        if extra or nor:   # also router_calibration 2k (same draws as the main lock); no-r101 also refits on development
            dtr = CIFAR100(args.data, train=True, download=False)
            validate_split(split, dtr.targets)
            rl = (DEV_ROLES + (CAL_ROLE,)) if nor else (CAL_ROLE,)
            parts = [np.asarray(split["indices"][r]) for r in rl]
            ci_ = np.concatenate(parts)
            images = np.ascontiguousarray(np.concatenate([dtr.data[ci_], images]))
            labels = np.concatenate([np.asarray(dtr.targets, int)[ci_], labels])
            role = np.concatenate([np.full(len(p_), 1 if r == CAL_ROLE else 0) for r, p_ in zip(rl, parts)] + [role])
    else:
        ds = CIFAR100(args.data, train=True, download=False)  # never the test set here
        validate_split(split, ds.targets)
        parts = [np.asarray(split["indices"][r]) for r in DEV_ROLES + (CAL_ROLE,)]
        img_index = np.concatenate(parts)
        role = np.concatenate([np.full(len(p), 0 if i < len(DEV_ROLES) else 1) for i, p in enumerate(parts)])
        images = np.ascontiguousarray(ds.data[img_index]); labels = np.asarray(ds.targets, int)[img_index]
    n = len(labels)
    log(event="data", phase=args.phase, images=n, test=heldout)

    pynvml.nvmlInit()
    props = torch.cuda.get_device_properties(0)
    devices = [(i, pynvml.nvmlDeviceGetUUID(h), pynvml.nvmlDeviceGetPciInfo(h).busId)
               for i in range(pynvml.nvmlDeviceGetCount()) for h in [pynvml.nvmlDeviceGetHandleByIndex(i)]]
    nvml_index, method = match_device(devices, getattr(props, "uuid", None))
    handle = pynvml.nvmlDeviceGetHandleByIndex(nvml_index)
    energy = lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)

    logger = trt.Logger(trt.Logger.WARNING)
    stream = torch.cuda.Stream()
    ALLOC = getattr(trt, "ExecutionContextAllocationStrategy", None)
    if ALLOC is not None and not hasattr(ALLOC, "ON_PROFILE_CHANGE"):
        ALLOC = None

    class Engine:
        def __init__(self, blob, profiles, out_cols=100):
            self.runtime = trt.Runtime(logger)
            self.engine = self.runtime.deserialize_cuda_engine(blob)
            require(self.engine is not None, "Engine deserialization failed")
            io = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
            self.inp = next(x for x in io if self.engine.get_tensor_mode(x) == trt.TensorIOMode.INPUT)
            self.outp = next(x for x in io if self.engine.get_tensor_mode(x) == trt.TensorIOMode.OUTPUT)
            self.output = torch.empty((MAX_BATCH, out_cols), device="cuda", dtype=torch.float32)
            self.ctx, self.shape = {}, {}
            for k, (lo, _, hi) in enumerate(profiles):
                c = (self.engine.create_execution_context(ALLOC.ON_PROFILE_CHANGE) if ALLOC
                     else self.engine.create_execution_context())
                require(c is not None, "Execution context allocation failed")
                require(c.set_optimization_profile_async(k, stream.cuda_stream), "Profile select failed")
                c.set_tensor_address(self.outp, self.output.data_ptr())
                self.ctx[lo if lo == hi else "dynamic"] = c
                self.shape[id(c)] = None
            stream.synchronize()

        def __call__(self, x):
            b = x.shape[0]
            c = self.ctx[b] if b in self.ctx else self.ctx["dynamic"]
            if self.shape[id(c)] != b:
                require(c.set_input_shape(self.inp, tuple(x.shape)), "Input shape rejected")
                self.shape[id(c)] = b
            c.set_tensor_address(self.inp, x.data_ptr())
            require(c.execute_async_v3(torch.cuda.current_stream().cuda_stream), "TensorRT execution failed")
            return self.output[:b]

    files = {}
    E = []
    for nm in names:
        m = next(e for e in engines_json["engines"] if e["model"] == nm)
        p = Path(m["engine"])
        require(sha256(p) == m["engine_sha256"], f"Stage A engine changed: {p}")
        files[str(p)] = m["engine_sha256"]
        E.append(Engine(p.read_bytes(), [tuple(x) for x in m["profiles"]]))
    mu = torch.tensor(plan["normalization_mean"], device="cuda").view(1, 3, 1, 1)
    sd = torch.tensor(plan["normalization_std"], device="cuda").view(1, 3, 1, 1)
    raw_dev = torch.empty((MAX_BATCH, 32, 32, 3), dtype=torch.uint8, device="cuda")
    x128_dev = torch.empty((MAX_BATCH, 3, SIZE, SIZE), dtype=torch.float32, device="cuda")
    x32_dev = torch.empty((MAX_BATCH, 3, 32, 32), dtype=torch.float32, device="cuda")

    def prep128(raw):
        b = raw.shape[0]
        y = F.interpolate(raw.permute(0, 3, 1, 2).float(), size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        y = y.round_().clamp_(0, 255).div_(255)
        x = x128_dev[:b]
        torch.sub(y, mu, out=x)
        return x.div_(sd)

    def prep32(raw):
        b = raw.shape[0]
        x = x32_dev[:b]
        torch.sub(raw.permute(0, 3, 1, 2).float().div_(255), mu, out=x)
        return x.div_(sd)

    # ---- pass 1: bank engines (pred, conf) + router features in PyTorch FP32
    host_all = torch.from_numpy(images).pin_memory()
    ck = torch.load(r_ck, map_location="cpu", weights_only=False)
    net = router_net().cuda().eval()
    net.load_state_dict(ck["state"], strict=True)
    preds = {j: np.zeros(n, np.int64) for j in range(8)}
    confs = {j: np.zeros(n) for j in range(8)}
    feats = np.zeros((n, net.dim), np.float32)
    rconf_t, rpred_t = np.zeros(n), np.zeros(n, np.int64)
    with torch.inference_mode(), torch.cuda.stream(stream):
        for a in range(0, n, MAX_BATCH):
            h = host_all[a:a + MAX_BATCH]
            raw = raw_dev[:len(h)]
            raw.copy_(h, non_blocking=True)
            x = prep128(raw)
            for j in range(8):
                c_, p_ = E[j](x).float().softmax(1).max(1)
                preds[j][a:a + len(h)] = p_.cpu().numpy(); confs[j][a:a + len(h)] = c_.cpu().numpy()
            f_ = net.features(prep32(raw))
            c_, p_ = net.fc(f_).softmax(1).max(1)
            feats[a:a + len(h)] = f_.cpu().numpy(); rconf_t[a:a + len(h)] = c_.cpu().numpy(); rpred_t[a:a + len(h)] = p_.cpu().numpy()
        stream.synchronize()
    bank_correct = np.stack([preds[j] == labels for j in range(8)])
    targets = np.concatenate([bank_correct, (rpred_t == labels)[None]], 0)   # 9 x n
    log(event="pass", fixed_accuracy={nm: 100 * float(c.mean()) for nm, c in zip(names, bank_correct)},
        router_accuracy=100 * float(targets[8].mean()))

    # ---- head (development only) and the fused router engine (TensorRT FP16, 109 columns)
    head_path = (args.output / "calibration" / "head.pt") if not heldout else Path(lock["head"])
    if heldout:
        hk = torch.load(head_path, map_location="cpu", weights_only=False)
        head = head_net(net.dim).cuda().eval(); head.load_state_dict(hk["state"])
        head_info = hk["meta"]
        eng_path = Path(lock["router_engine"])
    else:
        head, last_loss = train_head(feats, rconf_t, targets, role == 0)
        torch.save(dict(state={k: v.cpu() for k, v in head.state_dict().items()}, meta=dict(last_loss=last_loss)), head_path)
        head_info = dict(last_loss=last_loss)
        fused = fused_net(net, head).cuda().eval()
        onnx_path, eng_path = out / "engines" / "router.onnx", out / "engines" / "router_fp16.engine"
        kw = dict(input_names=["input"], output_names=["out"], opset_version=17,
                  dynamic_axes={"input": {0: "batch"}, "out": {0: "batch"}})
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            kw["dynamo"] = False
        with torch.no_grad():
            torch.onnx.export(fused, torch.zeros(1, 3, 32, 32, device="cuda"), str(onnx_path), **kw)
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        require(parser.parse(onnx_path.read_bytes()), "Router ONNX parse failed")
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 * 1024 ** 2)
        config.set_flag(trt.BuilderFlag.FP16)
        for lo, opt, hi in [(b, b, b) for b in STATIC] + [(1, 32, MAX_BATCH)]:
            prof = builder.create_optimization_profile()
            prof.set_shape("input", (lo, 3, 32, 32), (opt, 3, 32, 32), (hi, 3, 32, 32))
            config.add_optimization_profile(prof)
        blob = builder.build_serialized_network(network, config)
        require(blob is not None, "Router engine build failed")
        eng_path.write_bytes(bytes(blob))
        del builder, network, parser, config, blob
    fused = fused_net(net, head).cuda().eval()
    RW = Engine(eng_path.read_bytes(), [(b, b, b) for b in STATIC] + [(1, 32, MAX_BATCH)], out_cols=109)
    files[str(r_ck)] = sha256(r_ck); files[str(head_path)] = sha256(head_path); files[str(eng_path)] = sha256(eng_path)

    # ---- pass 2: router engine outputs (used everywhere) + parity vs PyTorch
    P = np.zeros((n, 9)); rconf = np.zeros(n); rpred = np.zeros(n, np.int64)
    Q = np.zeros((n, 100), np.float32)                                          # router class probabilities
    agree, dP = [], 0.0
    with torch.inference_mode(), torch.cuda.stream(stream):
        for a in range(0, n, MAX_BATCH):
            h = host_all[a:a + MAX_BATCH]
            raw = raw_dev[:len(h)]
            raw.copy_(h, non_blocking=True)
            x32 = prep32(raw)
            o = RW(x32).float()
            ot = fused(x32).float()
            q_ = o[:, :100].softmax(1)
            c_, p_ = q_.max(1)
            Q[a:a + len(h)] = q_.cpu().numpy()
            P[a:a + len(h)] = o[:, 100:].cpu().numpy(); rconf[a:a + len(h)] = c_.cpu().numpy(); rpred[a:a + len(h)] = p_.cpu().numpy()
            agree.append((ot[:, :100].argmax(1) == p_).float().mean().item())
            dP = max(dP, float((ot[:, 100:] - o[:, 100:]).abs().max()))
        stream.synchronize()
    parity = dict(argmax_agreement=float(np.mean(agree)), max_prob_abs_diff=dP)
    require(parity["argmax_agreement"] >= 0.99 and dP < 0.05, f"Router engine parity failed: {parity}")
    preds["r8w2"], confs["r8w2"] = rpred, rconf
    correct = np.concatenate([bank_correct, (rpred == labels)[None]], 0)        # 9 x n, row OWN = router
    head_auroc = {(names[j] if j < 8 else "own"): auroc(P[role == (1 if not heldout else 2), j],
                                                         correct[j, role == (1 if not heldout else 2)]) for j in range(9)}
    log(event="router", parity=parity, accuracy=100 * float(correct[OWN].mean()), head_auroc=head_auroc)

    # ---- router ablation (40k pretraining vs architecture vs correctness-only training); fit on dev only
    from hpc import router_ablation as RA
    ablation = None
    if not extra and not nor:
        t_ck = args.output / "router" / f"tinycnn-pre40k-s{SEED}.pt"
        require(t_ck.exists(), f"TinyCNN checkpoint missing: {t_ck} (run --phase train)")
        tiny = RA.tiny_net().cuda().eval()
        tiny.load_state_dict(torch.load(t_ck, map_location="cpu", weights_only=False)["state"], strict=True)
        abl_path = (args.output / "calibration" / "ablation.pt") if not heldout else Path(lock["ablation"])
        if heldout:
            r3k = np.zeros(n, bool)
        else:
            r3k = np.concatenate([np.full(len(p_), i == DEV_ROLES.index("router_train")) for i, p_ in enumerate(parts)])
        ablation, abl_state = RA.run_ablation(
            images, labels, bank_correct, dict(dev8k=role == 0, r3k=r3k), role == (1 if not heldout else 2), fused, tiny,
            head_net, mu, sd, names, BATCHES, saved=(torch.load(abl_path, map_location="cpu", weights_only=False) if heldout else None),
            train_head=train_head)
        if not heldout:
            torch.save(abl_state, abl_path)
        files[str(t_ck)] = sha256(t_ck); files[str(abl_path)] = sha256(abl_path)
        log(event="ablation", **{k: dict(mean_auroc=v["mean_auroc"], mean_brier=v["mean_brier"]) for k, v in ablation["routers"].items()})

    Pd = {"r8w2": P}                                        # P(correct) per 109-column router key
    r101 = names.index(REFERENCE)
    if nor:   # reference and escalation target = the best remaining model on calibration
        allowed = [j for j in range(8) if j != r101]
        cal_acc = {j: 100 * float(correct[j, role == 1].mean()) for j in allowed}
        ref = max(allowed, key=lambda j: cal_acc[j])
        if mnl == ref:
            mnl = names.index("resnet18")
        log(event="no_r101", reference=names[ref], first=names[mnl], cal_accuracy={names[j]: v for j, v in cal_acc.items()})
    TR = {}
    if extra:   # TinyCNN routers as full routers (same 109-column layout; e2e nets have no own answer)
        from hpc import router_ablation as RA
        t_ck = args.output / "router" / f"tinycnn-pre40k-s{SEED}.pt"
        abl = torch.load(Path(lock["ablation"]), map_location="cpu", weights_only=False)
        tiny = RA.tiny_net().cuda().eval()
        tiny.load_state_dict(torch.load(t_ck, map_location="cpu", weights_only=False)["state"], strict=True)
        th = head_net(RA.TINY_DIM).cuda().eval(); th.load_state_dict(abl["tiny_head"])
        TR["tinypre"] = fused_net(tiny, th).cuda().eval()

        class E2E(torch.nn.Module):
            def __init__(self, net):
                super().__init__(); self.net = net

            def forward(self, x):
                p8 = self.net(x).float().sigmoid()
                z1 = p8[:, :1] * 0                     # batch-dynamic zeros (ONNX-exportable)
                return torch.cat([z1.expand(-1, 100), p8, z1], 1)

        for key, sk in (("tiny8k", "tinycnn-e2e-dev8k"), ("tiny3k", "tinycnn-e2e-3k")):
            net_ = RA.tiny_net(outputs=8).cuda().eval(); net_.load_state_dict(abl[sk])
            TR[key] = E2E(net_).cuda().eval()
        if tiny_trt:   # same weights, exported to ONNX and built as TensorRT FP16 engines like the ResNet8x2 router
            tiny_parity = {}
            for key in list(TR):
                onnx_t, eng_t = out / "engines" / f"{key}.onnx", out / "engines" / f"{key}_fp16.engine"
                kw = dict(input_names=["input"], output_names=["out"], opset_version=17,
                          dynamic_axes={"input": {0: "batch"}, "out": {0: "batch"}})
                if "dynamo" in inspect.signature(torch.onnx.export).parameters:
                    kw["dynamo"] = False
                with torch.no_grad():
                    torch.onnx.export(TR[key], torch.zeros(2, 3, 32, 32, device="cuda"), str(onnx_t), **kw)
                builder = trt.Builder(logger)
                network = builder.create_network(0)
                parser = trt.OnnxParser(network, logger)
                require(parser.parse(onnx_t.read_bytes()), f"{key} ONNX parse failed")
                config = builder.create_builder_config()
                config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 * 1024 ** 2)
                config.set_flag(trt.BuilderFlag.FP16)
                profs = [(b, b, b) for b in STATIC] + [(1, 32, MAX_BATCH)]
                for lo, opt, hi in profs:
                    prof = builder.create_optimization_profile()
                    prof.set_shape("input", (lo, 3, 32, 32), (opt, 3, 32, 32), (hi, 3, 32, 32))
                    config.add_optimization_profile(prof)
                blob = builder.build_serialized_network(network, config)
                require(blob is not None, f"{key} engine build failed")
                eng_t.write_bytes(bytes(blob))
                del builder, network, parser, config, blob
                eng = Engine(eng_t.read_bytes(), profs, out_cols=109)
                with torch.inference_mode(), torch.cuda.stream(stream):
                    raw = raw_dev[:MAX_BATCH]; raw.copy_(host_all[:MAX_BATCH], non_blocking=True)
                    x32 = prep32(raw)
                    d = float((eng(x32).float()[:, 100:109] - TR[key](x32).float()[:, 100:109]).abs().max())
                stream.synchronize()
                tiny_parity[key] = d
                require(d < 0.05, f"{key} TensorRT parity failed: max |dP| = {d}")
                TR[key] = eng
            log(event="tiny_trt_parity", **tiny_parity)
        with torch.inference_mode(), torch.cuda.stream(stream):
            for key, mdl in TR.items():
                pk, ck_, Pk = np.zeros(n, np.int64), np.zeros(n), np.zeros((n, 9))
                for a in range(0, n, MAX_BATCH):
                    h = host_all[a:a + MAX_BATCH]
                    raw = raw_dev[:len(h)]
                    raw.copy_(h, non_blocking=True)
                    with torch.autocast("cuda", dtype=torch.float16):
                        o = mdl(prep32(raw)).float()
                    c_, p_ = o[:, :100].softmax(1).max(1)
                    pk[a:a + len(h)] = p_.cpu().numpy(); ck_[a:a + len(h)] = c_.cpu().numpy(); Pk[a:a + len(h)] = o[:, 100:109].cpu().numpy()
                preds[key], confs[key], Pd[key] = pk, ck_, Pk
            stream.synchronize()
        log(event="tiny_routers", auroc_test={k: float(np.mean([auroc(Pd[k][role == 2, j], bank_correct[j, role == 2]) for j in range(8)]))
                                              for k in Pd})

    # ---- cost table (calibration) or the locked one
    backend = type("B", (), {})()
    backend.stream, backend.prep128, backend.prep32 = stream, prep128, prep32
    backend.bank = lambda j, x: E[j](x)
    def _router(key, x32):
        if key == "r8w2" or tiny_trt:
            return (RW if key == "r8w2" else TR[key])(x32)
        with torch.autocast("cuda", dtype=torch.float16):     # TinyCNN routers: PyTorch FP16 (no TensorRT engine)
            return TR[key](x32)
    backend.router = _router
    ex0 = Executor(backend, ref, mnl, MAX_BATCH)
    rng = np.random.default_rng(args.seed)

    def window(step, seconds, warm):
        with torch.inference_mode(), torch.cuda.stream(stream):
            t, e, _ = measure_serial(lambda i: (step(), None)[1], 1, 1, energy, seconds, warm)
        return [1000 * float(np.median(t)), e / len(t)]

    if heldout:
        table = json.loads(json.dumps(lock["cost_table"]))
        if extra:
            with torch.inference_mode(), torch.cuda.stream(stream):
                raw_dev.copy_(host_all[:MAX_BATCH])
            stream.synchronize()
            for b in BATCHES:
                for key in TR:
                    def step(key=key):
                        raw = raw_dev[:b]; raw.copy_(host_all[:b], non_blocking=True)
                        ex0._first(key, raw, prep128(raw), b)
                    table["first"].setdefault(key, {})[str(b)] = window(step, 1.0, 0.2)
                log(event="cost_first_tiny", batch=b, **{k: table["first"][k][str(b)][0] for k in list(TR) + ["r8w2"]})
    else:
        table = dict(first={}, sub={}, sub_pad={}, note="per request / per call: [median ms, mean mJ]")
        with torch.inference_mode(), torch.cuda.stream(stream):
            raw_dev.copy_(host_all[:MAX_BATCH]); prep128(raw_dev)
        stream.synchronize()
        for j in range(8):
            table["sub"][str(j)], table["sub_pad"][str(j)] = [None], [None]
            for k in range(1, MAX_BATCH + 1):
                idx = np.sort(rng.choice(MAX_BATCH, k, replace=False))
                up = next(s for s in STATIC if s >= k)
                dyn = window(lambda: (ex0._sub(j, idx, x128_dev, 0), stream.synchronize()), args.cost_seconds, 0.03)
                if up == k:
                    padc = dyn
                else:
                    ex0.pad_to = {j: [0] + [next(s for s in STATIC if s >= q) for q in range(1, MAX_BATCH + 1)]}
                    padc = window(lambda: (ex0._sub(j, idx, x128_dev, 0), stream.synchronize()), args.cost_seconds, 0.03)
                    ex0.pad_to = None
                table["sub"][str(j)].append(dyn); table["sub_pad"][str(j)].append(padc)
            log(event="cost_sub", model=names[j], ms_1=table["sub"][str(j)][1][0], ms_128=table["sub"][str(j)][128][0])
        table["sync"] = window(lambda: stream.synchronize(), 0.5, 0.05)
        for b in BATCHES:
            for key in list(range(8)) + ["r8w2"]:
                def step(key=key):
                    raw = raw_dev[:b]; raw.copy_(host_all[:b], non_blocking=True)
                    ex0._first(key, raw, prep128(raw), b)
                table["first"].setdefault(str(key), {})[str(b)] = window(step, 1.0, 0.2)
            for j in range(8):
                pol = dict(family="fixed", model=j)
                def stepf(pol=pol):
                    raw = raw_dev[:b]; raw.copy_(host_all[:b], non_blocking=True)
                    ex0.serve(pol, raw, b)
                table["first"].setdefault(f"fixed{j}", {})[str(b)] = window(stepf, 1.0, 0.2)
            log(event="cost_first", batch=b, **{k: v[str(b)][0] for k, v in table["first"].items()})
    pad_to = {j: [0] + [pad_size(k, table["sub"][str(j)][k][0], table["sub_pad"][str(j)][k][0]) for k in range(1, MAX_BATCH + 1)]
              for j in range(8)}
    tab = dict(table)
    tab["sub"] = {str(j): [None] + [table["sub_pad"][str(j)][k] if pad_to[j][k] != k else table["sub"][str(j)][k]
                                    for k in range(1, MAX_BATCH + 1)] for j in range(8)}
    fixed_cost = lambda j, b, o: table["first"][f"fixed{j}"][str(b)][0 if o == "latency" else 1]

    def cost_of(pol, calls, b, o):
        if pol["family"] == "fixed":                     # a fixed model: its plain pipeline
            return fixed_cost(int(pol["model"]), b, o) / b
        return sum(request_cost2(c, b, tab, o) for c in calls) / len(calls) / b

    def corr_for(pol):
        """9 x n correctness with row OWN = the answering router's own answer (TinyCNN routers differ from r8w2)."""
        k = first_of(pol, mnl)
        if isinstance(k, str) and k not in ("r8", "r8w2"):
            return np.concatenate([correct[:8], (preds[k] == labels)[None]], 0)
        return correct

    order_b1 = [OWN] + [int(j) for j in np.argsort([table["first"][f"fixed{j}"]["1"][0] for j in range(8)], kind="stable")
                        if not (nor and j == r101)]

    # ---- fit (development) and lock (calibration)
    if not heldout or nor:
        dev, cal = role == 0, role == 1
        fit = dict(greedy={str(g["share"]): threshold(rconf[dev], g["share"]) for g in GRID["greedy"]}, order=order_b1)
        T, n_c = class_table(correct, rpred, dev, shrink=SHRINK)                 # 100 x 9, by router class
        fit["class_table"] = T.round(4).tolist()
        Ttrue, _ = class_table(correct, labels, dev, shrink=SHRINK)            # 100 x 9, by TRUE class
        fit["true_class_table"] = Ttrue.round(5).tolist()
        fit["class-strength"] = {}
        for g in GRID["class-strength"]:
            ch = np.array([next(o for o in order_b1 if T[c, o] >= T[c, ref] - g["margin"] - 1e-12) for c in range(100)])
            fit["class-strength"][str(g["margin"])] = ch.tolist()
        bank_order = [j for j in order_b1 if j != OWN]
        fit["jump-good-enough"] = {}
        for k_ in sorted({g["keep"] for g in GRID["jump-good-enough"]}):
            t = threshold(confs[mnl][dev], 1 - k_)
            Tj, nj = class_table(correct[:8], preds[mnl], dev & (confs[mnl] < t), shrink=SHRINK)
            for m_ in sorted({g["margin"] for g in GRID["jump-good-enough"]}):
                ch = good_enough_choice(Tj, bank_order, m_)
                fit["jump-good-enough"][f"{k_}/{m_}"] = dict(t=t, choice=ch.tolist(),
                                                             classes_per_model={names[j]: int((ch == j).sum()) for j in range(8)})
            log(event="fit-good-enough", keep=k_, images_per_class_median=float(np.median(nj)),
                classes={m_: fit["jump-good-enough"][f"{k_}/{m_}"]["classes_per_model"]
                         for m_ in sorted({g["margin"] for g in GRID["jump-good-enough"]})})
        r18 = names.index("resnet18")
        chain_mid = mnl
        if chain_mid in (r18, ref):   # no-r101 with MNv3-L as the reference: the best remaining middle model on dev
            chain_mid = max((j for j in range(8) if j not in (r18, ref, r101)), key=lambda j: correct[j, dev].mean())
        fit["cascade"] = {str(g["share"]): threshold(confs[mnl][dev], g["share"]) for g in GRID["cascade"]}
        fit["chain3"] = {}
        for g in GRID["chain3"]:
            t1 = threshold(confs[r18][dev], g["s1"])
            t2 = threshold(confs[chain_mid][dev & (confs[r18] < t1)], g["s2"])
            fit["chain3"][f"{g['s1']}/{g['s2']}"] = [t1, t2]

        def policies(fam, b):
            res = []
            for g in (GRID[fam] if fam != "fixed" else [dict(model=j) for j in range(8) if not (nor and j == r101)]):
                if fam == "agree" and names.index(g["mid"]) in (mnl, ref):
                    continue
                if fam == "fixed":
                    pol = dict(family="fixed", model=g["model"], name=f"fixed {names[g['model']]}")
                elif fam == "greedy":
                    pol = dict(family="greedy", router="r8w2", share=g["share"], t=fit["greedy"][str(g["share"])],
                               name=f"share={g['share']}")
                elif fam == "head-8way":
                    pol = dict(family="head-8way", margin=g["margin"], order=order_b1, name=f"margin={g['margin']}")
                elif fam == "class-strength":
                    pol = dict(family="class-strength", choice=fit["class-strength"][str(g["margin"])], name=f"margin={g['margin']}")
                elif fam == "jump-good-enough":
                    f_ = fit["jump-good-enough"][f"{g['keep']}/{g['margin']}"]
                    pol = dict(family="jump-class", first=mnl, t=f_["t"], choice=f_["choice"], verify=False,
                               name=f"keep={g['keep']}, margin={g['margin']}")
                elif fam == "class-batch":
                    pol = dict(family="class-batch", margin=g["margin"], order=order_b1, table=fit["true_class_table"],
                               name=f"class-stats batch margin={g['margin']}")
                elif fam == "head-batch":
                    pol = dict(family="head-batch", margin=g["margin"], order=order_b1, name=f"batch margin={g['margin']}")
                elif fam == "chain3":
                    t1, t2 = fit["chain3"][f"{g['s1']}/{g['s2']}"]
                    pol = dict(family="chain3", first=r18, mid=chain_mid, t1=t1, t2=t2,
                               name=f"R18 {g['s1']}, {SHORT[names[chain_mid]]} {g['s2']}")
                elif fam == "cascade":
                    pol = dict(family="cascade", first=mnl, t=fit["cascade"][str(g["share"])],
                               name=f"{SHORT[names[mnl]]} -> {SHORT[names[ref]]} share={g['share']}")
                else:
                    pol = dict(family="two-threshold", first=mnl, mid=names.index(g["mid"]), t_hard=-1.0, t_mid=2.0,
                               verify=True, name=f"agree {SHORT[names[mnl]]} + {SHORT[g['mid']]}")
                pol["suite_family"] = fam
                res.append(pol)
            return res

        ci = np.flatnonzero(cal)
        crng = np.random.default_rng(args.seed + 11)
        grid_rows, locked = [], {}
        for b in BATCHES:
            draws = [ci[make_stream(len(ci), b, crng)[0]] for _ in range(1 if b == 1 else args.draws)]
            cands = {}
            for fam in FAMILIES:
                cands[fam] = []
                for pol in policies(fam, b):
                    accs, rnds, cost = [], [], {o: [] for o in OBJECTIVES}
                    shares = np.zeros(9)
                    for bt in draws:
                        calls, lab = simulate2(pol, bt, preds, confs, Pd, ref, mnl, Q)
                        got, rnd = accuracy_and_random(correct, bt, lab, b == 1 or pol["family"] in BATCH_LEVEL)
                        accs.append(100 * got.mean()); rnds.append(100 * rnd.mean())
                        shares += np.bincount(lab.ravel(), minlength=9) / lab.size
                        for o in OBJECTIVES:
                            cost[o].append(cost_of(pol, calls, b, o))
                    row = dict(batch=b, family=fam, policy=pol, acc=float(np.mean(accs)), random_acc=float(np.mean(rnds)),
                               cost={o: float(np.mean(cost[o])) for o in OBJECTIVES}, shares=(shares / len(draws)).tolist())
                    row["lift_pp"] = row["acc"] - row["random_acc"]
                    row["saving_pct"] = {o: 100 * (1 - row["cost"][o] * b / fixed_cost(ref, b, o)) for o in OBJECTIVES}
                    cands[fam].append(row); grid_rows.append(row)
            ref_row = next(r for r in cands["fixed"] if r["policy"]["model"] == ref)
            for fam in FAMILIES:
                for row in cands[fam]:
                    row["gap_pp"] = row["acc"] - ref_row["acc"]
            for fam in FAMILIES[:-1]:
                for o in OBJECTIVES:
                    for target, budget in (("budget", BUDGET_PP), ("no-loss", 0.0)):
                        best = lock_choice(cands[fam] + cands["fixed"], ref_row["acc"], o, budget) or ref_row
                        key = f"{fam}|{b}|{o}|{target}"
                        locked[key] = dict(family=fam, batch=b, objective=o, target=target, fallback=best["family"] == "fixed",
                                           policy=best["policy"], cal_acc=best["acc"], cal_gap_pp=best["gap_pp"],
                                           cal_lift_pp=best["lift_pp"], predicted_saving_pct=best["saving_pct"][o], shares=best["shares"])
                        log(event="lock", key=key, name=best["policy"]["name"], gap=best["gap_pp"], saving=best["saving_pct"][o])
        locked.update(family_own_locks(grid_rows, dict(locked), FAMILIES[:-1], BATCHES))   # every family gets an arm
        cal_info = dict(fit=fit, grid=grid_rows, locked=locked, head=head_info, head_auroc_calibration=head_auroc,
                        class_table_images_per_class_median=float(np.median(n_c)))
    elif tiny_trt:   # the TinyCNN locks made by the family-locks run (PyTorch costs), unchanged; only re-timed
        prev = json.loads((args.output / "heldout_family_locks" / "routers2_family-locks.json").read_text())
        locked = {k: v for k, v in prev["locked"].items() if k.split("|")[0].startswith("tiny")}
        require(locked, "No TinyCNN locks in the family-locks result")
        cal_info = dict(source="heldout_family_locks/routers2_family-locks.json (TinyCNN locks only)")
    elif extra:
        grid = json.loads((args.output / "calibration" / "routers2_calibrate.json").read_text())["calibration"]["grid"]
        fams = sorted({r["family"] for r in grid} - {"fixed"} - set(REMOVED_FAMILIES))
        own = family_own_locks(grid, lock["locked"], fams, BATCHES)
        locked, cal_info = {k: v for k, v in own.items() if not v["selected"]}, dict(family_own=own)
        # TinyCNN routers as full head routers: per-image (head-8way) and one model per request (head-batch),
        # margins as for ResNet8x2, locked on router_calibration 2k exactly like the main lock (+ family-own)
        tiny_grid, cands_all = [], {}
        ci = np.flatnonzero(role == 1)
        crng = np.random.default_rng(args.seed + 11)
        bank_order = [j for j in order_b1 if j != OWN]
        for b in BATCHES:
            draws = [ci[make_stream(len(ci), b, crng)[0]] for _ in range(1 if b == 1 else args.draws)]
            rows_b = {}
            pols = [("fixed", dict(family="fixed", model=j, name=f"fixed {names[j]}")) for j in range(8)]
            for key in TR:
                order = order_b1 if key == "tinypre" else bank_order
                for g in GRID["head-8way"]:
                    pols.append((f"{key} head-8way", dict(family="head-8way", router=key, margin=g["margin"], order=order,
                                                          name=f"{key} margin={g['margin']}")))
                for g in GRID["head-batch"]:
                    pols.append((f"{key} head-batch", dict(family="head-batch", router=key, margin=g["margin"], order=order,
                                                           name=f"{key} batch margin={g['margin']}")))
            for fam, pol in pols:
                pol["suite_family"] = fam
                accs, rnds, cost = [], [], {o: [] for o in OBJECTIVES}
                shares = np.zeros(9)
                for bt in draws:
                    calls, lab = simulate2(pol, bt, preds, confs, Pd, ref, mnl, Q)
                    got, rnd = accuracy_and_random(corr_for(pol), bt, lab, b == 1 or pol["family"] in BATCH_LEVEL)
                    accs.append(100 * got.mean()); rnds.append(100 * rnd.mean())
                    shares += np.bincount(lab.ravel(), minlength=9) / lab.size
                    for o in OBJECTIVES:
                        cost[o].append(cost_of(pol, calls, b, o))
                row = dict(batch=b, family=fam, policy=pol, acc=float(np.mean(accs)), random_acc=float(np.mean(rnds)),
                           cost={o: float(np.mean(cost[o])) for o in OBJECTIVES}, shares=(shares / len(draws)).tolist())
                row["lift_pp"] = row["acc"] - row["random_acc"]
                row["saving_pct"] = {o: 100 * (1 - row["cost"][o] * b / fixed_cost(ref, b, o)) for o in OBJECTIVES}
                rows_b.setdefault(fam, []).append(row)
            ref_row = next(r for r in rows_b["fixed"] if r["policy"]["model"] == ref)
            for fam, rs in rows_b.items():
                for r in rs:
                    r["gap_pp"] = r["acc"] - ref_row["acc"]
                if fam != "fixed":
                    tiny_grid += rs
            main_t = {}
            for fam in rows_b:
                if fam == "fixed":
                    continue
                for o in OBJECTIVES:
                    for target, budget in (("budget", BUDGET_PP), ("no-loss", 0.0)):
                        best = lock_choice(rows_b[fam] + rows_b["fixed"], ref_row["acc"], o, budget) or ref_row
                        main_t[f"{fam}|{b}|{o}|{target}"] = dict(
                            family=fam, batch=b, objective=o, target=target, fallback=best["family"] == "fixed",
                            policy=best["policy"], cal_acc=best["acc"], cal_gap_pp=best["gap_pp"], cal_lift_pp=best["lift_pp"],
                            predicted_saving_pct=best["saving_pct"][o], shares=best["shares"])
            own_t = family_own_locks(tiny_grid, main_t, sorted(f for f in rows_b if f != "fixed"), [b])
            locked.update(main_t)
            locked.update({k: v for k, v in own_t.items() if not v["selected"]})
        cal_info["tiny_grid"] = tiny_grid
        log(event="tiny_locks", arms=sum(1 for k in locked if k.split("|")[0].startswith("tiny")))
        log(event="family_locks", arms=len(locked), selected_already_timed=sum(v["selected"] for v in own.values()))
    else:
        locked, cal_info = lock["locked"], None

    # ---- timing and accuracy on the evaluation stream (calibration 2k or test 10k)
    ex = Executor(backend, ref, mnl, MAX_BATCH, pad_to=pad_to if args.pad else None)
    eval_idx = np.flatnonzero(role == (1 if not heldout else 2))
    ref_arm = "fixed-resnet101" if names[ref] == "resnet101" else f"fixed-{names[ref]} (reference)"
    srng, brng = np.random.default_rng(args.seed + 1), np.random.default_rng(args.seed + 3)
    timing, offline = [], []
    for b in BATCHES:
        bt = eval_idx[make_stream(len(eval_idx), b, srng, None)[0]]
        nb = len(bt)
        host = torch.from_numpy(np.ascontiguousarray(images[bt.reshape(-1)])).pin_memory()
        arms = {ref_arm: dict(family="fixed", model=ref, name=f"fixed {names[ref]}"),
                f"fixed-{names[mnl]}": dict(family="fixed", model=mnl, name=f"fixed {names[mnl]}")}
        if nor:
            arms["fixed-resnet101 (context, not in the bank)"] = dict(family="fixed", model=r101, name="fixed resnet101")
        keys_of = {}
        for key, Lk in locked.items():
            if Lk["batch"] == b and not Lk["fallback"]:
                nm = f"{Lk['family']}: {Lk['policy']['name']}"
                if not Lk.get("selected", True):
                    nm += " [not selected" + ("" if Lk.get("within_budget", True) else "; outside 1 pp on cal") + "]"
                arms.setdefault(nm, Lk["policy"]); keys_of.setdefault(nm, []).append(key)
        for nm, pol in arms.items():
            calls, lab = simulate2(pol, bt, preds, confs, Pd, ref, mnl, Q)
            got, rnd = accuracy_and_random(corr_for(pol), bt, lab, b == 1 or pol["family"] in BATCH_LEVEL)
            refc = correct[ref][bt].astype(float)
            offline.append(dict(batch=b, arm=nm, locks=keys_of.get(nm, []), accuracy=100 * float(got.mean()),
                                gap_pp=100 * float(got.mean() - refc.mean()),
                                gap_ci=[100 * v for v in boot_ci(got.astype(float) - refc, brng, args.boot)],
                                lift_pp=100 * float(got.mean() - rnd.mean()),
                                lift_ci=[100 * v for v in boot_ci(got.astype(float) - rnd, brng, args.boot)],
                                shares=(np.bincount(lab.ravel(), minlength=9) / lab.size).tolist(),
                                models_over_5pct=int((np.bincount(lab.ravel(), minlength=9) / lab.size > 0.05).sum()),
                                predicted_saving_pct={o: 100 * (1 - cost_of(pol, calls, b, o) * b / fixed_cost(ref, b, o)) for o in OBJECTIVES}))
            log(event="offline", **{k: v for k, v in offline[-1].items() if k != "shares"})
            arms[nm] = (pol, lab)

        def load(i):
            raw = raw_dev[:b]; raw.copy_(host[i * b:(i + 1) * b], non_blocking=True); return raw

        def router_only(i):
            raw = load(i); ex._first("r8w2", raw, None, b); return None

        plan_arms = ([(nm, pl) for nm, pl in arms.items()] + [("router-only resnet8w2+head", "r8w2")]
                     + [(f"router-only {k} ({'TensorRT' if tiny_trt else 'PyTorch'})", k) for k in TR])
        for rep in range(args.repeats):
            order = list(range(len(plan_arms)))
            np.random.default_rng([args.seed, b, rep]).shuffle(order)
            for o_ in order:
                nm, pl = plan_arms[o_]
                if isinstance(pl, str):
                    step = (lambda i, key=pl: (ex._first(key, load(i), None, b), None)[1])
                else:
                    step = (lambda i, pol=pl[0]: ex.serve(pol, load(i), b))
                with torch.inference_mode(), torch.cuda.stream(stream):
                    times, e, served = measure_serial(step, nb, b, energy, args.min_seconds, args.warmup_seconds)
                row = summarize_times(times, e, b * len(times))
                row.update(batch=b, arm=nm, repeat=rep)
                if not isinstance(pl, str):
                    row["served_accuracy"] = 100 * float((served == labels[bt]).mean())
                    lab = pl[1]
                    ok_ = first_of(pl[0], mnl)
                    ok_ = ok_ if isinstance(ok_, str) and ok_ != "r8" else "r8w2"
                    exp = np.where(lab == OWN, preds[ok_][bt], np.take_along_axis(np.stack([preds[j][bt] for j in range(8)] + [preds["r8w2"][bt]]), lab[None], 0)[0])
                    row["served_vs_offline_mismatch"] = int((served != exp).sum())
                timing.append(row); log(event="timing", **row)
        write(out / "partial.json", dict(timing=timing, offline=offline))

    agg = []
    for b in BATCHES:
        rows_b = {}
        for t in timing:
            if t["batch"] == b:
                rows_b.setdefault(t["arm"], []).append(t)
        made = []
        for a, rs in rows_b.items():
            med = {k: float(np.median([r[k] for r in rs if r.get(k) is not None]))
                   for k in ("latency_ms", "latency_p90_ms", "ms_per_image", "energy_mj_per_image", "served_accuracy")
                   if any(r.get(k) is not None for r in rs)}
            made.append(dict(batch=b, arm=a, repeats=len(rs), **med, mismatch=max(r.get("served_vs_offline_mismatch", 0) for r in rs)))
        refrow = next(r for r in made if r["arm"] == ref_arm)
        for row in made:
            row["latency_saving_pct"] = 100 * (1 - row["ms_per_image"] / refrow["ms_per_image"])
            row["p90_saving_pct"] = 100 * (1 - row["latency_p90_ms"] / refrow["latency_p90_ms"])
            if row.get("energy_mj_per_image") and refrow.get("energy_mj_per_image"):
                row["energy_saving_pct"] = 100 * (1 - row["energy_mj_per_image"] / refrow["energy_mj_per_image"])
        agg += made
    free, total = torch.cuda.mem_get_info()
    label = (f"NO-RESNET101 (follow-up comparison on the already-seen test 10k): ResNet101 removed from the bank; reference and "
             f"escalation target = {names[ref]} (best remaining on calibration), first stage {names[mnl]}; refit on development, "
             f"locked on router_calibration 2k within 1 pp of {names[ref]}, gaps and savings below are vs {names[ref]}" if nor else
             "HELD-OUT TINYCNN ROUTERS ON TENSORRT (follow-up comparison on the already-seen test 10k): the TinyCNN locks of the "
             "family-locks run, unchanged, served with TensorRT FP16 router engines" if tiny_trt else
             "HELD-OUT FAMILY LOCKS (follow-up comparison on the already-seen test 10k): each router family's own calibration lock "
             "that the main lock did not select" if extra else
             "HELD-OUT (follow-up comparison: this test set has been seen before), official CIFAR-100 test 10k, locked policies"
             if heldout else "CALIBRATION: thresholds/head/tables from classifier_validation + router_train, lock on router_calibration 2k; test not opened")
    result = dict(label=label, phase=args.phase, test_evaluated=heldout, gpu=gpu, job=os.environ.get("SLURM_JOB_ID"), code_sha256=code_sha,
                  models=names + ["router own answer"],
                  fixed_accuracy={nm: 100 * float(correct[j, eval_idx].mean()) for j, nm in enumerate(names + ["router own answer"])},
                  router=dict(ck["meta"], parity=parity, head_auroc=head_auroc),
                  vram=dict(free_gib=free / 2 ** 30, total_gib=total / 2 ** 30, loads_evictions=0),
                  locked=locked, calibration=cal_info, ablation=ablation, offline=offline, timing=agg, timing_raw=timing, pad=args.pad)
    write(out / f"routers2_{args.phase}.json", result)
    (out / f"routers2_{args.phase}.md").write_text(markdown(result) + "\n")
    (out / "partial.json").unlink(missing_ok=True)
    if not heldout:
        write(out / "lock.json", dict(phase="calibration", test_evaluated=False, code_sha256=code_sha, locked=locked, cost_table=table,
                                      router_engine=str(eng_path), head=str(head_path), ablation=str(abl_path),
                                      tiny_checkpoint=str(t_ck), router_checkpoint=str(r_ck), files=files, models=names,
                                      pad=args.pad, job=os.environ.get("SLURM_JOB_ID")))
    print(markdown(result), flush=True)


def markdown(res):
    nm9 = [SHORT.get(m, "own") for m in res["models"]]
    sh = lambda v: ", ".join(f"{a} {100 * x:.0f}%" for a, x in zip(nm9, v) if x >= 0.005)
    L = [f"# Overnight routers on the A40: {res['phase']}", "", res["label"] + ".", "",
         "Accuracy on this split: " + ", ".join(f"{SHORT.get(k, 'router')} {v:.2f}%" for k, v in res["fixed_accuracy"].items()), "",
         f"Router: {res['router']['architecture']}, {res['router']['params']} params; engine parity {res['router']['parity']}; "
         "head AUROC on this split: " + ", ".join(f"{SHORT.get(k, k)} {v:.2f}" for k, v in res["router"]["head_auroc"].items()), ""]
    cal = res.get("calibration") or {}
    if cal.get("family_own") or cal.get("locked"):
        L += ["## Calibration lock (router_calibration 2k)", "",
              "| B | family | objective | target | locked setting | cal gap | cal lift | predicted saving | shares |", "|---|---|---|---|---|---|---|---|---|"]
        for v in (cal.get("locked") or res["locked"]).values():
            st = ("FALLBACK " if v["fallback"] else "") + v["policy"]["name"]
            if v["target"] == "family-own":
                st += (" (selected)" if v["selected"] else " (not selected)") + ("" if v["within_budget"] else ", outside 1 pp")
            L.append(f"| {v['batch']} | {v['family']} | {v['objective']} | {v['target']} | {st} | {v['cal_gap_pp']:+.2f} pp | "
                     f"{v['cal_lift_pp']:+.2f} pp | {v['predicted_saving_pct']:+.1f}% | {sh(v['shares'])} |")
    L += ["", "## Accuracy on the timed stream (gap vs R101, lift vs same-count random; 95% bootstrap over requests)", "",
          "| B | arm | locks | accuracy | gap [CI] | lift [CI] | models > 5% | shares |", "|---|---|---|---|---|---|---|---|"]
    for r in res["offline"]:
        L.append(f"| {r['batch']} | {r['arm']} | {len(r['locks'])} | {r['accuracy']:.2f}% | {r['gap_pp']:+.2f} [{r['gap_ci'][0]:+.2f}, {r['gap_ci'][1]:+.2f}] | "
                 f"{r['lift_pp']:+.2f} [{r['lift_ci'][0]:+.2f}, {r['lift_ci'][1]:+.2f}] | {r['models_over_5pct']} | {sh(r['shares'])} |")
    L += ["", "## Measured A40 serving (median over repeats; savings vs fixed ResNet101 on the same stream)", "",
          "| B | arm | latency / request (p90) | ms / image | mJ / image | throughput saving | p90 saving | energy saving | served acc | served != offline |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["timing"]:
        e = r.get("energy_mj_per_image")
        es = f"{r['energy_saving_pct']:+.1f}%" if "energy_saving_pct" in r else "-"
        acc = f"{r['served_accuracy']:.2f}% | {r['mismatch']}" if "served_accuracy" in r else "- | -"
        L.append(f"| {r['batch']} | {r['arm']} | {r['latency_ms']:.3f} ({r['latency_p90_ms']:.3f}) ms | {r['ms_per_image']:.4f} | "
                 f"{'-' if e is None else f'{e:.2f}'} | {r['latency_saving_pct']:+.1f}% | {r['p90_saving_pct']:+.1f}% | {es} | {acc} |")
    if res.get("ablation"):
        from hpc.router_ablation import markdown as abl_md
        L += ["", abl_md(res["ablation"], "Router ablation: 40k pretraining vs architecture (bank P(correct) on this split)")]
    L += ["", "'served != offline' counts images whose served answer differs from the batch-128 replay; fixed ResNet101 shows the "
              "same effect (TensorRT FP16 kernels differ per batch profile), so small counts are not routing errors."]
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=("train", "calibrate", "heldout", "family-locks", "tiny-trt", "no-r101"), required=True)
    p.add_argument("--stage-a", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--draws", type=int, default=30)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--min-seconds", type=float, default=3.0)
    p.add_argument("--warmup-seconds", type=float, default=0.5)
    p.add_argument("--cost-seconds", type=float, default=0.12)
    p.add_argument("--no-pad", dest="pad", action="store_false")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-other-gpu", action="store_true")
    args = p.parse_args(argv)
    if args.phase == "train":
        train_router(args)
    else:
        run(args)


if __name__ == "__main__":
    sys.exit(main())
