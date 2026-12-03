"""Route-then-batch serving loop on the PC GPU (RTX 2060, PyTorch FP16 autocast), measured end to end.

Design under test: a cheap router scores each arriving image and puts it in the queue of the classifier it picks;
a queue is dispatched when it holds B images (one classifier per GPU batch, chosen before inference). A queue whose
oldest image has waited TIMEOUT x B arrivals is flushed as a partial batch. All bank models stay resident.

Data: official CIFAR-100 test 10k (a follow-up comparison: it has been read before), one fixed random arrival order.
Decisions: the per-image model choices of the calibration-locked policies (blended TinyCNN router, lb lock, q5 bank),
exported offline to rtb_test_assignments.npz. The router network still runs in the loop at full cost
(TinyCNN pre40k backbone + an MLP head of the deployed shape + the 100 x M lookup matmul, then a device->host copy of
the decision), so its time and energy are paid; its outputs are not used for the decisions.
LCNet-075 weights are only on the HPC: the network runs with random weights (timing only, same architecture), and
the accuracy of images routed to it comes from its saved test logits. Accuracy of HPC-model images comes from the
in-loop predictions; agreement with the saved predictions is reported as a check.

Arms per B: fixed_r101, fixed_mnl, rtb_bank9 (R18/R101/MNv3-L), rtb_bank10 (+LCNet-075), and rtb_bank10_norouter
(the same queues without the router forward, to isolate router overhead).
Timing: wall clock over the whole stream (sync after every dispatch), NVML whole-GPU energy counter (laptop: noisy),
per-image sojourn = batch finish time - arrival-chunk time. Round 0 is warm-up (also cudnn autotune of partial sizes);
rounds 1..R are kept, arm order rotated per round, medians reported.

Run on the PC (PowerShell), from C:\\Users\\Eren\\Desktop\\tez\\eeai-bankx:
  ..\\energy-efficient-edge-ai\\.cuda-venv\\Scripts\\python.exe -m pc_tests.route_then_batch_pc
Cloud CPU smoke test: python -m pc_tests.route_then_batch_pc --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TEZ = ROOT.parent
MAIN = TEZ / "energy-efficient-edge-ai"
NAMES17 = ["R18", "R34", "R50", "R101", "MNv3-S", "MNv3-L", "EffB0", "Shuf", "MViT-S", "LCNet-075", "DINO-RN50"]
ARCH = {0: "resnet18", 3: "resnet101", 5: "mobilenetv3_large"}
R18, R101, MNL, LCN = 0, 3, 5, 9


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--assign", type=Path, default=ROOT / "artifacts/route_then_batch/rtb_test_assignments.npz")
    p.add_argument("--bank-json", type=Path, default=MAIN / "artifacts/router6_hpc128_v1/development/bank.json")
    p.add_argument("--bank-dir", type=Path, default=MAIN / "pc_tests/model_pipeline/artifacts/imagenet128_hpc")
    p.add_argument("--locks", type=Path, default=TEZ / "eeai-pcrun/pc_locks")
    p.add_argument("--cifar", type=Path, default=TEZ / "brand_new_pearl/data")
    p.add_argument("--output", type=Path, default=ROOT / "artifacts/route_then_batch_pc")
    p.add_argument("--batches", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    p.add_argument("--objective", default="latency", choices=["latency", "energy"])
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--timeout", type=float, default=4.0)
    p.add_argument("--dry-run", action="store_true", help="CPU, random weights, 512 images, no NVML")
    a = p.parse_args(argv)

    import torch
    import torch.nn.functional as F
    from hpc.router_ablation import tiny_net, TINY_DIM
    from hpc.a40_routers2 import head_net
    from hpc.scratch_recipes import make_plan
    from model_pipeline.models import create_classifier
    import timm

    dry = a.dry_run
    dev = "cpu" if dry else "cuda"
    out = a.output / ("dry" if dry else a.objective)
    if out.exists() and not dry:
        sys.exit(f"{out} exists; move it or give a new --output")
    out.mkdir(parents=True, exist_ok=True)
    Z = np.load(a.assign)
    saved_correct = Z["fixed_correct"].astype(bool)            # 10000 x 17, saved test predictions == label
    ASSIGN = {f"rtb_{bk}": {b: Z[f"{bk}_{a.objective}_B{b}"].astype(np.int64) for b in a.batches} for bk in ("bank9", "bank10")}

    # ---------------- models (all resident)
    torch.backends.cudnn.benchmark = not dry
    nets = {}
    if not dry:
        bank = {m["architecture"]: m for m in json.loads(a.bank_json.read_text())}
    for j, arch in ARCH.items():
        net = create_classifier(arch, pretrained=False)
        if not dry:
            f = a.bank_dir / bank[arch]["file"]
            if hashlib.sha256(f.read_bytes()).hexdigest() != bank[arch]["sha256"]:
                sys.exit(f"checkpoint hash mismatch: {f}")
            net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        nets[j] = net.to(dev).eval().to(memory_format=torch.channels_last)
    nets[LCN] = timm.create_model("lcnet_075", pretrained=False, num_classes=100).to(dev).eval().to(memory_format=torch.channels_last)
    tiny = tiny_net()
    if not dry:
        tiny.load_state_dict(torch.load(a.locks / "tinycnn-pre40k-s42.pt", map_location="cpu", weights_only=False)["state"])
    tiny = tiny.to(dev).eval()
    head = head_net(TINY_DIM, hidden=64, outputs=17).to(dev).eval()   # deployed shape; weights irrelevant (timing)
    table = torch.rand(100, 17, device=dev)                            # 100-class x 17-model lookup (timing)

    def router(x32):
        h = tiny.features(x32)
        probs = tiny.fc(h).float().softmax(1)
        z = torch.cat([h.float(), probs.max(1, keepdim=True).values], 1)
        s = 0.5 * probs @ table + 0.5 * head(z).sigmoid()
        return s.argmax(1).cpu()                                       # decision leaves the GPU (sync), as deployed

    # ---------------- data
    from torchvision.datasets import CIFAR100
    if dry:
        n = 512
        images = np.random.default_rng(0).integers(0, 255, (n, 32, 32, 3), dtype=np.uint8)
        labels = np.random.default_rng(1).integers(0, 100, n)
    else:
        ds = CIFAR100(str(a.cifar), train=False, download=False)
        images, labels = np.ascontiguousarray(ds.data), np.asarray(ds.targets, int)
        n = len(labels)
        assert n == 10000
    order = np.random.default_rng(0).permutation(n)                   # fixed arrival order
    plan = make_plan()
    mu = torch.tensor(plan["normalization_mean"], device=dev).view(1, 3, 1, 1)
    sd = torch.tensor(plan["normalization_std"], device=dev).view(1, 3, 1, 1)
    host = torch.from_numpy(images[order])
    host = host if dry else host.pin_memory()
    lab = labels[order]
    sc = saved_correct[order] if not dry else np.zeros((n, 17), bool)
    asg = {k: {b: v[b][order] if not dry else np.random.default_rng(b).choice([R18, R101, MNL, LCN], n, p=[.05, .74, .14, .07])
               for b in v} for k, v in ASSIGN.items()}

    def prep128(raw):
        y = F.interpolate(raw.permute(0, 3, 1, 2).float(), size=(128, 128), mode="bilinear", align_corners=False)
        return ((y.round_().clamp_(0, 255).div_(255) - mu) / sd).contiguous(memory_format=torch.channels_last)

    def prep32(raw):
        return (raw.permute(0, 3, 1, 2).float().div_(255) - mu) / sd

    sync = (lambda: None) if dry else torch.cuda.synchronize
    energy = None
    if not dry:
        try:
            import pynvml
            pynvml.nvmlInit(); hnd = pynvml.nvmlDeviceGetHandleByIndex(0)
            energy = lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(hnd)
            energy()
        except Exception as exc:
            print(f"NVML energy unavailable: {exc!r}", flush=True)

    # ---------------- one pass of one arm over the stream
    def run(arm, B):
        pred = np.full(n, -1, np.int64); used = np.full(n, -1, np.int64)
        arrive = np.zeros(n); finish = np.zeros(n)
        launches = {}; partial = 0
        fixed = {"fixed_r101": R101, "fixed_mnl": MNL}.get(arm)
        key = arm.replace("_norouter", "")
        A = asg[key][B] if fixed is None else None
        queues = {}                                                     # m -> list of (idx tensor-able list, x128 slices)

        def dispatch(m, idx, xs):
            nonlocal partial
            x = xs[0] if len(xs) == 1 else torch.cat(xs)
            q = nets[m](x).argmax(1).cpu().numpy()                      # .cpu() syncs: results returned
            t = time.perf_counter()
            pred[idx], used[idx], finish[idx] = q, m, t
            launches[m] = launches.get(m, 0) + 1
            partial += len(idx) if len(idx) < B else 0

        t0 = time.perf_counter()
        with torch.inference_mode(), torch.autocast(dev, dtype=torch.float16 if not dry else torch.bfloat16):
            for s in range(0, n, B):
                e = min(s + B, n)
                raw = host[s:e].to(dev, non_blocking=True)
                arrive[s:e] = time.perf_counter()
                x = prep128(raw)
                if fixed is not None:
                    dispatch(fixed, np.arange(s, e), [x]); continue
                if not arm.endswith("_norouter"):
                    router(prep32(raw))
                ch = A[s:e]
                for m in np.unique(ch):
                    loc = np.flatnonzero(ch == m)
                    Q = queues.setdefault(int(m), [[], []])
                    Q[0].extend((s + loc).tolist()); Q[1].append(x[torch.as_tensor(loc, device=dev)])
                for m, Q in queues.items():
                    while len(Q[0]) >= B:                               # full batches
                        allx = torch.cat(Q[1]) if len(Q[1]) > 1 else Q[1][0]
                        dispatch(m, np.asarray(Q[0][:B]), [allx[:B]])
                        Q[0], Q[1] = Q[0][B:], ([allx[B:]] if len(Q[0]) > B else [])
                    if Q[0] and (e - 1 - Q[0][0]) >= a.timeout * B:     # timeout flush (partial batch)
                        dispatch(m, np.asarray(Q[0]), Q[1]); Q[0], Q[1] = [], []
            for m, Q in queues.items():                                 # end of stream
                if Q[0]:
                    dispatch(m, np.asarray(Q[0]), Q[1]); Q[0], Q[1] = [], []
        sync()
        wall = time.perf_counter() - t0
        assert (used >= 0).all()
        ok = pred == lab
        lc = used == LCN
        ok[lc] = sc[lc, LCN]                                            # random-weight LCNet: saved correctness
        hpc = ~lc
        agree = float((ok[hpc] == sc[hpc, used[hpc]]).mean()) if not dry else float("nan")
        soj = 1000 * (finish - arrive)
        return dict(ms_per_img=1000 * wall / n, acc=100 * float(ok.mean()), agree_with_saved=agree,
                    sojourn_ms_p50=float(np.median(soj)), sojourn_ms_p95=float(np.percentile(soj, 95)),
                    launches={NAMES17[m]: c for m, c in launches.items()}, partial_frac=partial / n,
                    shares={NAMES17[m]: float((used == m).mean()) for m in np.unique(used)})

    arms = ["fixed_r101", "fixed_mnl", "rtb_bank9", "rtb_bank10", "rtb_bank10_norouter"]
    res = {}
    for B in a.batches:
        rows = {k: [] for k in arms}
        for rnd in range(a.rounds + 1):
            for arm in arms[rnd % len(arms):] + arms[:rnd % len(arms)]:
                sync(); time.sleep(0 if dry else 2)
                e0 = energy() if energy else None
                r = run(arm, B)
                if energy:
                    r["mj_per_img"] = (energy() - e0) / n
                if rnd > 0:
                    rows[arm].append(r)
        summ = {}
        for arm in arms:
            rr = rows[arm]
            summ[arm] = {k: float(np.median([x[k] for x in rr])) for k in ("ms_per_img", "sojourn_ms_p50", "sojourn_ms_p95")
                         + (("mj_per_img",) if energy else ())}
            summ[arm].update(acc=rr[0]["acc"], agree_with_saved=rr[0]["agree_with_saved"], partial_frac=rr[0]["partial_frac"],
                             launches=rr[0]["launches"], shares=rr[0]["shares"],
                             ms_range=[min(x["ms_per_img"] for x in rr), max(x["ms_per_img"] for x in rr)])
        ref = summ["fixed_r101"]
        for arm in arms:
            s = summ[arm]
            s["gap_vs_r101_pp"] = s["acc"] - ref["acc"]
            s["latency_saving_vs_r101_pct"] = 100 * (1 - s["ms_per_img"] / ref["ms_per_img"])
            if energy:
                s["energy_saving_vs_r101_pct"] = 100 * (1 - s["mj_per_img"] / ref["mj_per_img"])
        res[B] = dict(summary=summ, rounds=rows)
        print(f"B{B}", json.dumps({k: dict(acc=round(v["acc"], 2), lat=round(v["latency_saving_vs_r101_pct"], 1),
                                           en=round(v.get("energy_saving_vs_r101_pct", float("nan")), 1),
                                           p95ms=round(v["sojourn_ms_p95"], 1)) for k, v in summ.items()}), flush=True)
        (out / "results.json").write_text(json.dumps(dict(meta=__doc__, gpu=None if dry else torch.cuda.get_device_name(0),
                                                          objective=a.objective, timeout=a.timeout, rows=res), indent=1, default=float))
    print(f"wrote {out / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
