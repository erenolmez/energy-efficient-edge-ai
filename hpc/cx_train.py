"""Shared-trunk expert systems for designs (1) and (2), plus the dense control, all from the verified MNv3-L checkpoint.

Model: MNv3-L stem + blocks[:split] = trunk (runs once per image); K branches = copies of blocks[split:] + head
(conv_head, act, classifier); gate = 1x1 conv + pool + linear on the trunk feature map (no separate router input).
At inference each image goes to exactly one branch, so compute is about one MNv3-L plus the gate.

Modes (--mode):
  moe      learned partition: Gumbel-softmax straight-through hard routing; only the chosen branch gets the task loss,
           plus alpha * (mean CE of all branches) so every branch stays usable, plus a Switch-style load-balance term
           K * sum_k f_k P_k. Branches all cost the same, so no expected-cost term is needed (cost is fixed by design).
  groups   class-group partition (groups.json from hpc/cx_offline.py --phase groups, development data only): the image
           trains the branch of its true group (plus alpha * all branches); the gate learns the group with CE.
  dense    K = 1: the same trunk + one branch fine-tuned with the same recipe and epochs. Control: separates gains from
           extra training / representation learning from gains from routing.

Recipe (v2, after the PC 6-epoch prototype: fine-tuning the whole converged MNv3-L with AdamW lowered validation
accuracy 83.1 -> 81.7% for MoE and dense alike, and the gate collapsed onto one branch because identical CIFAR-tuned
branches all fit the 40k training images almost perfectly, so the routed training loss carried no signal):
  trunk frozen (weights and BN statistics of the verified MNv3-L), branches = MNv3-L's ImageNet-initialized
  blocks[split:] + head with a new 100-class classifier per branch (own seed), SGD-Nesterov lr 0.03, wd 5e-4, cosine,
  1-epoch warm-up, 40 epochs; gate Adam 1e-3; load balance beta = 1.0. --trunk finetune / --branch-init cifar restore v1.
Training data: classifier_train 40k (GPU-resident uint8, pad-crop-flip augmentation, the timed 128px resize).
Checkpoint selection: classifier_validation 5k (as for the bank). Nothing here touches router_train, calibration or test,
except --phase dump, which writes system outputs for dev/cal (system_devcal.npz) and test (system_test.npz, opened by
hpc/cx_offline.py only after the calibration lock).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import signal
import time

import numpy as np

from hpc import cx_common as C

SEED = 42


def build(base, K, split, branch_base=None, branch_seed=None):
    """Trunk from `base`; branches from `branch_base` (default `base`). With branch_seed, each branch's 100-class
    classifier is re-initialized with its own seed (breaks the symmetry of identical branches)."""
    import torch
    from torch import nn
    bb = base if branch_base is None else branch_base

    class Branch(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.Sequential(*copy.deepcopy(list(bb.blocks)[split:]))
            self.conv_head = copy.deepcopy(bb.conv_head)
            self.norm_head = copy.deepcopy(getattr(bb, "norm_head", nn.Identity()))
            self.act2 = copy.deepcopy(bb.act2)
            self.classifier = copy.deepcopy(bb.classifier)

        def forward(self, f):
            y = self.blocks(f).mean((2, 3), keepdim=True)
            return self.classifier(self.act2(self.norm_head(self.conv_head(y))).flatten(1))

    class System(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(copy.deepcopy(base.conv_stem), copy.deepcopy(base.bn1))
            self.trunk = nn.Sequential(*copy.deepcopy(list(base.blocks)[:split]))
            with torch.no_grad():
                ch = self.trunk(self.stem(torch.zeros(1, 3, 64, 64))).shape[1]
            self.branches = nn.ModuleList(Branch() for _ in range(K))
            if branch_seed is not None:
                for k, b in enumerate(self.branches):
                    torch.manual_seed(branch_seed + 1000 * k)
                    b.classifier.reset_parameters()
            self.gate = nn.Sequential(nn.Conv2d(ch, 128, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                      nn.Linear(128, K))
            nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)
            self.K, self.split, self.channels = K, split, ch

        def trunk_out(self, x):
            f = self.trunk(self.stem(x))
            return f, self.gate(f)

        def forward(self, x):
            """Export/eval form: gate logits (n,K) and all branch logits (K,n,100)."""
            f, g = self.trunk_out(x)
            return g, torch.stack([b(f) for b in self.branches])

    return System()


def base_model(args):
    models, receipts = C.load_bank(args.base, ["mobilenetv3_large"])
    return models["mobilenetv3_large"], receipts[0]


def tau_at(epoch, epochs, t0=2.0, t1=0.5):
    """Gumbel temperature: linear from t0 to t1 over the first 60% of epochs, then t1."""
    frac = min(1.0, (epoch - 1) / max(1, 0.6 * epochs))
    return t0 + (t1 - t0) * frac


def evaluate(model, raw, lab, prep, bs=256):
    import torch
    model.eval()
    gl, lg = [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for a in range(0, len(lab), bs):
            g, l = model(prep.p128(raw[a:a + bs]))
            gl.append(g.float()); lg.append(l.float())
    g = torch.cat(gl); l = torch.cat(lg, 1)
    y = torch.as_tensor(lab, device=g.device)
    corr = l.argmax(2) == y[None]                       # K,n
    route = g.argmax(1)
    routed = corr.gather(0, route[None])[0]
    soft = (g.softmax(1).T[:, :, None] * l.softmax(2)).sum(0).argmax(1) == y
    K = l.shape[0]
    return dict(routed=100 * routed.float().mean().item(), soft=100 * soft.float().mean().item(),
                oracle=100 * corr.any(0).float().mean().item(),
                branch=[100 * c.float().mean().item() for c in corr],
                shares=(torch.bincount(route, minlength=K).float() / len(y)).tolist(),
                branch_on_own=[100 * corr[k][route == k].float().mean().item() if (route == k).any() else None
                               for k in range(K)])


def train(args):
    import torch
    import torch.nn.functional as F
    gpu = C.check_env()
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    K = 1 if args.mode == "dense" else args.experts
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    latest, best_p = out / "latest.pt", out / "best.pt"
    if (out / "train.json").exists() and json.loads((out / "train.json").read_text()).get("status") == "complete":
        C.log(event="already_complete", out=str(out)); return
    base, receipt = base_model(args)
    branch_base, branch_receipt = (C.load_initial(args.base, "mobilenetv3_large") if args.branch_init == "imagenet"
                                   else (base, receipt))
    model = build(base, K, args.split, branch_base, branch_seed=args.seed if args.branch_init == "imagenet" else None).cuda()
    frozen = args.trunk == "frozen"
    if frozen:
        for p_ in list(model.stem.parameters()) + list(model.trunk.parameters()):
            p_.requires_grad_(False)
    group_of = None
    if args.mode == "groups":
        gj = json.loads(args.groups.read_text())
        group_of = torch.as_tensor(gj["group_of_class"], device="cuda")
        C.require(int(group_of.max()) + 1 == K, f"groups.json has {int(group_of.max()) + 1} groups, --experts {K}")
    config = dict(mode=args.mode, K=K, split=args.split, epochs=args.epochs, batch=args.batch, lr=args.lr,
                  gate_lr=args.gate_lr, weight_decay=args.weight_decay, alpha=args.alpha, beta=args.beta,
                  seed=args.seed, init=receipt, gpu=gpu, trunk=args.trunk, branch_init=args.branch_init,
                  branch_init_receipt=branch_receipt, optimizer="sgd-nesterov (branches[, trunk]) + adam (gate)",
                  groups=None if group_of is None else dict(file=str(args.groups), sha256=C.sha256(args.groups)))
    gate_p = list(model.gate.parameters())
    gid = {id(p) for p in gate_p}
    net_p = [p for p in model.parameters() if id(p) not in gid and p.requires_grad]
    opt = torch.optim.SGD(net_p, lr=args.lr, momentum=0.9, nesterov=True, weight_decay=args.weight_decay)
    gopt = torch.optim.Adam(gate_p, lr=args.gate_lr)
    steps_per_epoch = 40000 // args.batch
    total = args.epochs * steps_per_epoch
    warm = steps_per_epoch
    lam = lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    gsched = torch.optim.lr_scheduler.LambdaLR(gopt, lam)
    scaler = torch.amp.GradScaler("cuda")
    prep = C.Prep()
    raw, lab, _, _ = C.role_images(args.base, args.data, ("classifier_train",))
    vraw, vlab, _, _ = C.role_images(args.base, args.data, ("classifier_validation",))
    raw, lab_t = torch.from_numpy(raw).cuda(), torch.from_numpy(lab).cuda()
    vraw = torch.from_numpy(vraw).cuda()
    history, best, start = [], None, 1
    if latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        C.require(ck["config"] == config, "Resume config differs")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        gopt.load_state_dict(ck["gopt"]); gsched.load_state_dict(ck["gsched"])
        scaler.load_state_dict(ck["scaler"]); history, best, start = ck["history"], ck["best"], ck["epoch"] + 1
        C.log(event="resumed", epoch=ck["epoch"])
    else:
        v0 = evaluate(model, vraw, vlab, prep)
        C.log(event="epoch0", val=v0)
        history.append(dict(epoch=0, val=v0))
    stop = []
    for s in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.append(1))
    gen = torch.Generator(device="cuda")
    for epoch in range(start, args.epochs + 1):
        gen.manual_seed(args.seed * 1000 + epoch)
        model.train()
        if frozen:
            model.stem.eval(); model.trunk.eval()          # frozen BN statistics
        tau = tau_at(epoch, args.epochs)
        perm = torch.randperm(len(lab_t), device="cuda", generator=gen)
        t0 = time.time()
        agg = torch.zeros(4, device="cuda"); used = torch.zeros(K, device="cuda")
        for i in range(steps_per_epoch):
            idx = perm[i * args.batch:(i + 1) * args.batch]
            x = prep.p128(prep.augment(raw[idx], gen)); y = lab_t[idx]
            with torch.autocast("cuda", dtype=torch.float16):
                with torch.set_grad_enabled(not frozen):
                    f = model.trunk(model.stem(x))
                gl = model.gate(f)
                lg = torch.stack([b(f) for b in model.branches])
            n = len(y)
            ce = F.cross_entropy(lg.float().reshape(K * n, 100), y.repeat(K), reduction="none").view(K, n).T
            gl = gl.float()
            if args.mode == "dense":
                loss = ce.mean(); h = torch.ones_like(ce); lb = torch.zeros((), device="cuda")
            elif args.mode == "moe":
                h = F.gumbel_softmax(gl, tau=tau, hard=True)
                lb = K * (h.mean(0).detach() * gl.softmax(1).mean(0)).sum()
                loss = (h * ce).sum(1).mean() + args.alpha * ce.mean() + args.beta * lb
            else:
                g = group_of[y]
                h = F.one_hot(g, K).float()
                lb = F.cross_entropy(gl, g)
                loss = (h * ce).sum(1).mean() + args.alpha * ce.mean() + lb
            opt.zero_grad(set_to_none=True); gopt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            if K > 1:
                scaler.step(gopt)
            scaler.update(); sched.step(); gsched.step()
            agg += torch.stack([loss.detach(), (h * ce).sum(1).mean().detach(), ce.mean().detach(), lb.detach()])
            used += h.detach().sum(0)
        if not torch.isfinite(agg).all():
            raise RuntimeError("Non-finite loss; latest checkpoint stays as it was")
        v = evaluate(model, vraw, vlab, prep)
        key = v["branch"][0] if K == 1 else v["routed"]
        row = dict(epoch=epoch, tau=tau, seconds=time.time() - t0,
                   loss=dict(zip(("total", "routed_ce", "all_ce", "balance_or_gate"),
                                 (agg / steps_per_epoch).tolist())),
                   train_shares=(used / used.sum()).tolist(), val=v)
        history.append(row)
        if best is None or key > best["val_key"]:
            best = dict(epoch=epoch, val_key=key, val=v)
            tmp = best_p.with_name("best.pt.tmp")
            torch.save(dict(model=model.state_dict(), config=config, epoch=epoch, val=v), tmp)
            os.replace(tmp, best_p)
        tmp = latest.with_name("latest.pt.tmp")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        gopt=gopt.state_dict(), gsched=gsched.state_dict(),
                        scaler=scaler.state_dict(), history=history, best=best, epoch=epoch, config=config), tmp)
        os.replace(tmp, latest)
        C.log(event="epoch", **row)
        C.write(out / "train.json", dict(status="running", config=config, best=best, history=history))
        if stop:
            C.log(event="stopping_for_signal", epoch=epoch); return
    C.write(out / "train.json", dict(status="complete", config=config, best=best, history=history,
                                     best_sha256=C.sha256(best_p)))


def dump(args):
    """System outputs on dev/cal and on test (separate file), from best.pt."""
    import torch
    C.check_env()
    out = args.output
    tj = json.loads((out / "train.json").read_text())
    C.require(tj["status"] == "complete", "Training not complete")
    C.require(C.sha256(out / "best.pt") == tj["best_sha256"], "best.pt changed since training")
    cfg = tj["config"]
    base, _ = base_model(args)
    model = build(base, cfg["K"], cfg["split"]).cuda().eval()
    model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=False)["model"])
    prep = C.Prep()
    raw, lab, role, _ = C.role_images(args.base, args.data, C.DEV_ROLES + (C.CAL_ROLE,))
    traw, tlab = C.test_images(args.data)
    files = {}
    for fname, (r, y, ro) in {"system_devcal.npz": (raw, lab, role),
                              "system_test.npz": (traw, tlab, np.full(len(tlab), 3, np.int8))}.items():
        if (out / fname).exists():
            files[fname] = C.sha256(out / fname); continue
        gl, lg = [], []
        with torch.inference_mode():
            for a in range(0, len(y), C.MAX_BATCH):
                g, l = model(prep.p128(torch.from_numpy(r[a:a + C.MAX_BATCH]).cuda()))
                gl.append(g.float().cpu().numpy()); lg.append(l.float().cpu().numpy())
        C.save_npz(out / fname, gate=np.concatenate(gl).astype(np.float32),
                   logits=np.concatenate(lg, 1).astype(np.float16), labels=y, role=ro)
        files[fname] = C.sha256(out / fname)
        C.log(event="system_dumped", file=fname)
    C.write(out / "dump.json", dict(config=cfg, best=tj["best"], files=files))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("train", "dump"), default="train")
    p.add_argument("--mode", choices=("moe", "groups", "dense"), default="moe")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--groups", type=Path, default=None)
    p.add_argument("--experts", type=int, default=4)
    p.add_argument("--split", type=int, default=5, help="MNv3-L blocks[:split] = trunk (5: branches = 160+960 ch stages)")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--trunk", choices=("frozen", "finetune"), default="frozen",
                   help="frozen: the verified MNv3-L trunk with frozen weights and BN statistics")
    p.add_argument("--branch-init", choices=("imagenet", "cifar"), default="imagenet",
                   help="imagenet: branches start from MNv3-L's ImageNet weights (initial_<case>.pt) with a new "
                        "100-class head per branch (own seed), so they have real training loss to specialize on")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.03, help="SGD lr for branches (and trunk when fine-tuned)")
    p.add_argument("--gate-lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--alpha", type=float, default=0.05, help="weight of the all-branch CE")
    p.add_argument("--beta", type=float, default=1.0, help="load-balance weight (moe)")
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args(argv)
    if a.mode == "groups":
        C.require(a.groups is not None and a.groups.exists(), "--groups groups.json required for --mode groups")
    (train if a.phase == "train" else dump)(a)


if __name__ == "__main__":
    main()
