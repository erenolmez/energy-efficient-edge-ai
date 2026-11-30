"""Router ablation: does the correctness router need a 40k-image classification pretraining?

Four routers predict, per image, P(correct) of the 8 bank models (and, where they classify, of their
own answer). All see the same 32 px CIFAR image and are scored on the same bank models:

  resnet8x2+head      ResNet8 at 2x width pretrained as a 100-class classifier on the 40k
                      classifier_train images, frozen; MLP head on (features, confidence)
  tinycnn-pre40k+head the historical TinyCNN (depthwise, 48-d) pretrained the same way on the same
                      40k images, frozen; the same MLP head
  tinycnn-e2e-dev8k   the same TinyCNN trained end to end on correctness labels only (development 8k)
  tinycnn-e2e-3k      the same, router_train 3k only (the earlier PC TinyCNN setting)

Heads and end-to-end nets are fitted on development images only (classifier_validation + router_train,
or router_train alone); metrics on the evaluation split (router_calibration 2k, or the official test
set as a follow-up comparison). Pretraining vs architecture: resnet8x2 vs tinycnn-pre40k isolates the
architecture; tinycnn-pre40k vs tinycnn-e2e isolates pretraining. Cost: parameters and PyTorch FP16
latency of the router forward per batch on this GPU (one request in flight, CUDA events).
"""
from __future__ import annotations

import numpy as np

ROUTERS = ("resnet8x2+head", "tinycnn-pre40k+head", "tinycnn-e2e-dev8k", "tinycnn-e2e-3k")
TINY_DIM = 48


def tiny_net(outputs=100):
    """Historical TinyCNN (pc_tests correctness_router_suite.SuiteTinyCNN, 32 px), with features()."""
    from torch import nn

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.dim = TINY_DIM
            self.body = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                nn.Conv2d(16, 16, 3, padding=1, groups=16), nn.Conv2d(16, 24, 1), nn.BatchNorm2d(24), nn.ReLU(),
                nn.Conv2d(24, 24, 3, stride=2, padding=1, groups=24), nn.Conv2d(24, 32, 1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.Conv2d(32, 32, 3, stride=2, padding=1, groups=32), nn.Conv2d(32, 48, 1), nn.BatchNorm2d(48), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.fc = nn.Linear(TINY_DIM, outputs)

        def features(self, x):
            return self.body(x)

        def forward(self, x):
            return self.fc(self.features(x))

    return Tiny()


def auroc(score, y):
    y = np.asarray(y, bool); s = np.asarray(score, float)
    if y.all() or not y.any():
        return float("nan")
    r = np.argsort(np.argsort(s, kind="stable"), kind="stable") + 1.0
    npos, nneg = y.sum(), (~y).sum()
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def metrics(P, correct, names):
    """P: n x 8 probabilities, correct: 8 x n bool. Per-model AUROC and Brier, plus means."""
    P = np.asarray(P, float); C = np.asarray(correct, float)
    au = {nm: auroc(P[:, j], C[j]) for j, nm in enumerate(names)}
    br = {nm: float(np.mean((P[:, j] - C[j]) ** 2)) for j, nm in enumerate(names)}
    return dict(auroc=au, brier=br, mean_auroc=float(np.nanmean(list(au.values()))),
                mean_brier=float(np.mean(list(br.values()))))


def _prep(images, mu, sd, idx, aug=False, rng=None):
    import torch
    import torch.nn.functional as F
    x = torch.from_numpy(np.ascontiguousarray(images[idx])).cuda().permute(0, 3, 1, 2).float().div_(255)
    if aug:
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        i, j = rng.integers(0, 9, 2)
        x = x[:, :, i:i + 32, j:j + 32]
        flip = torch.rand(len(x), device=x.device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
    return (x - mu) / sd


def train_e2e(images, targets, mask, mu, sd, seed=42, epochs=120):
    """TinyCNN trained end to end with BCE on the 8 bank-correctness labels of `mask` images only."""
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    idx = np.flatnonzero(mask)
    y_all = torch.as_tensor(np.asarray(targets, np.float32).T, device="cuda")
    net = tiny_net(outputs=targets.shape[0]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = epochs * max(1, len(idx) // 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.15)
    done = 0
    for _ in range(epochs):
        net.train()
        for part in np.array_split(rng.permutation(idx), max(1, len(idx) // 128)):
            loss = F.binary_cross_entropy_with_logits(net(_prep(images, mu, sd, part, True, rng)), y_all[part])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if done < steps - 1:
                sched.step(); done += 1
    return net.eval(), float(loss)


def router_probs(kind, model, images, mu, sd, batch=256):
    """n x 8 bank P(correct) (+ own accuracy prediction ignored) in FP32 PyTorch."""
    import torch
    out = []
    with torch.inference_mode():
        for a in range(0, len(images), batch):
            x = _prep(images, mu, sd, np.arange(a, min(a + batch, len(images))))
            o = model(x).float()
            out.append((o[:, 100:108] if kind.endswith("+head") else o[:, :8].sigmoid()).cpu().numpy())
    return np.concatenate(out)


def time_router(model, mu, sd, batches, iters=200, warm=30):
    """Median and p90 latency (ms) of one router forward per batch size, FP16 autocast, CUDA events."""
    import torch
    res = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for b in batches:
            x = torch.randn(b, 3, 32, 32, device="cuda")
            for _ in range(warm):
                model(x)
            ts = []
            for _ in range(iters):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record(); model(x); e.record(); e.synchronize()
                ts.append(s.elapsed_time(e))
            res[str(b)] = dict(median_ms=float(np.median(ts)), p90_ms=float(np.quantile(ts, 0.9)))
    return res


def run_ablation(images, labels, bank_correct, masks, eval_mask, r8_fused, tiny_pre, head_fn, mu, sd,
                 names, batches, saved=None, train_head=None):
    """masks: dict dev8k / r3k (fit images). r8_fused: ResNet8x2+head (109 outputs). tiny_pre: frozen
    pretrained TinyCNN. head_fn(dim) -> head module; train_head(feats, conf, targets, mask) -> (head, loss).
    saved: state dicts from a calibration run (held-out / PC: nothing is refitted).
    Returns (result dict, state dict to save)."""
    import torch
    from hpc.a40_routers2 import fused_net
    state, fit_info = {}, {}
    tiny_pre = tiny_pre.cuda().eval()
    # TinyCNN-pre head: features + confidence of the frozen pretrained net
    with torch.inference_mode():
        f, c, p = [], [], []
        for a in range(0, len(images), 256):
            x = _prep(images, mu, sd, np.arange(a, min(a + 256, len(images))))
            h = tiny_pre.features(x); lg = tiny_pre.fc(h).float().softmax(1)
            f.append(h.float().cpu().numpy()); cv, pv = lg.max(1); c.append(cv.cpu().numpy()); p.append(pv.cpu().numpy())
        feats, conf, pred = np.concatenate(f), np.concatenate(c), np.concatenate(p)
    own = (pred == labels)
    if saved is None:
        head, loss = train_head(feats, conf, np.concatenate([bank_correct, own[None]], 0), masks["dev8k"])
        fit_info["tinycnn-pre40k+head"] = dict(head_last_loss=loss)
    else:
        head = head_fn(TINY_DIM).cuda().eval(); head.load_state_dict(saved["tiny_head"])
    state["tiny_head"] = {k: v.cpu() for k, v in head.state_dict().items()}
    models = {"resnet8x2+head": r8_fused.eval(), "tinycnn-pre40k+head": fused_net(tiny_pre, head).cuda().eval()}
    for nm, mk in (("tinycnn-e2e-dev8k", "dev8k"), ("tinycnn-e2e-3k", "r3k")):
        if saved is None:
            net, loss = train_e2e(images, bank_correct, masks[mk], mu, sd)
            fit_info[nm] = dict(last_loss=loss, fit_images=int(np.sum(masks[mk])))
        else:
            net = tiny_net(outputs=8).cuda().eval(); net.load_state_dict(saved[nm])
        state[nm] = {k: v.cpu() for k, v in net.state_dict().items()}
        models[nm] = net
    rows = {}
    for nm in ROUTERS:
        P = router_probs(nm, models[nm], images, mu, sd)
        m = metrics(P[eval_mask], bank_correct[:, eval_mask], names)
        m["params"] = int(sum(q.numel() for q in models[nm].parameters()))
        m["latency"] = time_router(models[nm], mu, sd, batches)
        rows[nm] = m
    result = dict(routers=rows, fit=fit_info, eval_images=int(np.sum(eval_mask)),
                  tinycnn_pre40k_accuracy_eval=100 * float(own[eval_mask].mean()))
    return result, state


def markdown(res, title):
    L = [f"## {title}", "", f"Evaluated on {res['eval_images']} images. TinyCNN-pre40k's own 100-class accuracy: "
         f"{res['tinycnn_pre40k_accuracy_eval']:.2f}%.", "",
         "| router | params | mean AUROC (8 bank models) | mean Brier | AUROC R101 | AUROC MNv3-L | B1 ms | B32 ms | B128 ms |",
         "|---|---|---|---|---|---|---|---|---|"]
    for nm, r in res["routers"].items():
        lat = lambda b: f"{r['latency'][b]['median_ms']:.3f}" if b in r["latency"] else "-"
        L.append(f"| {nm} | {r['params']:,} | {r['mean_auroc']:.3f} | {r['mean_brier']:.4f} | "
                 f"{r['auroc'].get('resnet101', float('nan')):.3f} | {r['auroc'].get('mobilenetv3_large', float('nan')):.3f} | "
                 f"{lat('1')} | {lat('32')} | {lat('128')} |")
    return "\n".join(L)
