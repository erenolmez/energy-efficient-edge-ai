"""PC (RTX 2060) follow-up test of every A40-locked router policy: the job-4 cascades and the job-5 routers.

The policies are NOT re-locked here: thresholds, tables, heads and chosen settings come from the A40
calibration locks (hpc/a40_cascades.py, hpc/a40_routers2.py), so the PC shows how the same locked
policies serve on a laptop GPU. Bank = the eight 128 px HPC checkpoints (PyTorch, FP16 autocast, all
resident); routers = the HPC-trained ResNet8 and ResNet8x2 + head. Data = the official CIFAR-100 test set
(10k), a follow-up comparison: it has been seen before. One request in flight; latency = host wall time per
request; energy = NVML whole-GPU counter (laptop GPU: indicative).

Run from the repository root on the PC (PowerShell):
  .\\.cuda-venv\\Scripts\\python.exe -m pc_tests.cascades_pc_test --locks <folder with the files copied from HPC>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from hpc.a40_serving import make_stream, summarize_times
from hpc.a40_cascades import accuracy_and_random, boot_ci, resnet8_model, SHORT
from hpc.a40_routers2 import router_net, head_net, fused_net
from hpc.router_suite import OWN, BATCH_LEVEL, REMOVED_FAMILIES, simulate2, Executor, measure_serial

NAMES = ["resnet18", "resnet34", "resnet50", "resnet101", "mobilenetv3_small", "mobilenetv3_large",
         "efficientnet_b0", "shufflenetv2_x1_0"]
BATCHES = (1, 8, 16, 32, 64, 128)
REPO = Path(__file__).resolve().parents[1]
DEFAULT_BANK_JSON = REPO / "artifacts" / "router6_hpc128_v1" / "development" / "bank.json"
DEFAULT_BANK_DIR = REPO / "pc_tests" / "model_pipeline" / "artifacts" / "imagenet128_hpc"
DEFAULT_CIFAR = REPO.parent / "brand_new_pearl" / "data"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--locks", type=Path, required=True,
                   help="folder with cascades_lock.json, resnet8-s42.pt, routers2_lock.json, resnet8w2-s42.pt, head.pt, "
                        "tinycnn-pre40k-s42.pt, ablation.pt")
    p.add_argument("--bank-json", type=Path, default=DEFAULT_BANK_JSON)
    p.add_argument("--bank-dir", type=Path, default=DEFAULT_BANK_DIR)
    p.add_argument("--cifar", type=Path, default=DEFAULT_CIFAR)
    p.add_argument("--output", type=Path, default=REPO / "artifacts" / "pc_locked_test_v1")
    p.add_argument("--batches", type=int, nargs="+", default=list(BATCHES))
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--min-seconds", type=float, default=2.0)
    p.add_argument("--warmup-seconds", type=float, default=0.5)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    import torch
    import torch.nn.functional as F
    from torchvision.datasets import CIFAR100
    from hpc.scratch_recipes import make_plan
    from model_pipeline.models import create_classifier

    out = args.output
    if out.exists():
        sys.exit(f"{out} exists; give a new --output")
    lock1 = json.loads((args.locks / "cascades_lock.json").read_text())
    lock2 = json.loads((args.locks / "routers2_lock.json").read_text())
    if lock2.get("models") and lock2["models"] != NAMES:
        sys.exit(f"Bank order differs from the A40 lock: {lock2['models']}")
    ref, mnl = NAMES.index("resnet101"), NAMES.index("mobilenetv3_large")
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    gpu = torch.cuda.get_device_name(0)

    bank = {m["architecture"]: m for m in json.loads(args.bank_json.read_text())}
    nets = []
    for nm in NAMES:
        f = args.bank_dir / bank[nm]["file"]
        if hashlib.sha256(f.read_bytes()).hexdigest() != bank[nm]["sha256"]:
            sys.exit(f"Checkpoint hash mismatch: {f}")
        net = create_classifier(nm, pretrained=False)
        net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        nets.append(net.to(dev).eval().to(memory_format=torch.channels_last))
    r8 = resnet8_model().to(dev).eval()
    r8.load_state_dict(torch.load(args.locks / "resnet8-s42.pt", map_location="cpu", weights_only=False)["state"])
    rn = router_net().to(dev).eval()
    rn.load_state_dict(torch.load(args.locks / "resnet8w2-s42.pt", map_location="cpu", weights_only=False)["state"])
    hk = torch.load(args.locks / "head.pt", map_location="cpu", weights_only=False)
    hd = head_net(rn.dim).to(dev).eval(); hd.load_state_dict(hk["state"])
    fused = fused_net(rn, hd).to(dev).eval()
    print(f"GPU {gpu}; bank, ResNet8 and ResNet8x2+head loaded", flush=True)

    ds = CIFAR100(str(args.cifar), train=False, download=False)
    images, labels = np.ascontiguousarray(ds.data), np.asarray(ds.targets, int)
    assert len(labels) == 10000
    plan = make_plan()
    mu = torch.tensor(plan["normalization_mean"], device=dev).view(1, 3, 1, 1)
    sd = torch.tensor(plan["normalization_std"], device=dev).view(1, 3, 1, 1)
    stream = torch.cuda.Stream()

    def prep128(raw):
        y = F.interpolate(raw.permute(0, 3, 1, 2).float(), size=(128, 128), mode="bilinear", align_corners=False)
        return ((y.round_().clamp_(0, 255).div_(255) - mu) / sd).contiguous(memory_format=torch.channels_last)

    def prep32(raw):
        return (raw.permute(0, 3, 1, 2).float().div_(255) - mu) / sd

    be = type("B", (), {})()
    be.stream, be.prep128, be.prep32 = stream, prep128, prep32
    be.bank = lambda j, x: nets[j](x)
    be.router = lambda key, x32: r8(x32) if key == "r8" else fused(x32)
    ex = Executor(be, ref, mnl, 128)

    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        energy = lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
        energy()
    except Exception as exc:  # energy is optional on the laptop
        print(f"NVML energy unavailable: {exc!r}", flush=True)
        energy = None

    # ---- one pass (batch 128): every model's prediction and confidence, router outputs
    n = len(labels)
    preds = {j: np.zeros(n, np.int64) for j in range(8)}
    confs = {j: np.zeros(n) for j in range(8)}
    for k in ("r8", "r8w2"):
        preds[k], confs[k] = np.zeros(n, np.int64), np.zeros(n)
    P = np.zeros((n, 9))
    Q = np.zeros((n, 100), np.float32)
    host_all = torch.from_numpy(images).pin_memory()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16), torch.cuda.stream(stream):
        for a in range(0, n, 128):
            raw = host_all[a:a + 128].to(dev, non_blocking=True)
            x, x32 = prep128(raw), prep32(raw)
            for j in range(8):
                c, q = nets[j](x).float().softmax(1).max(1)
                preds[j][a:a + 128], confs[j][a:a + 128] = q.cpu().numpy(), c.cpu().numpy()
            c, q = r8(x32).float().softmax(1).max(1)
            preds["r8"][a:a + 128], confs["r8"][a:a + 128] = q.cpu().numpy(), c.cpu().numpy()
            o = fused(x32).float()
            Q[a:a + 128] = o[:, :100].softmax(1).cpu().numpy()
            c, q = o[:, :100].softmax(1).max(1)
            preds["r8w2"][a:a + 128], confs["r8w2"][a:a + 128] = q.cpu().numpy(), c.cpu().numpy()
            P[a:a + 128] = o[:, 100:].cpu().numpy()
        stream.synchronize()
    correct = np.stack([preds[j] == labels for j in range(8)] + [preds["r8w2"] == labels])
    fixed_acc = {nm: 100 * float(c.mean()) for nm, c in zip(NAMES + ["router own answer"], correct)}
    print("fixed accuracy", json.dumps({k: round(v, 2) for k, v in fixed_acc.items()}), flush=True)

    # ---- the locked policies per B (fallbacks are fixed ResNet101 and add no arm)
    locked = [("job4 " + k, v) for k, v in lock1["locked"].items()] + [("job5 " + k, v) for k, v in lock2["locked"].items()]
    grid_path = args.locks / "routers2_calibrate.json"
    if grid_path.exists():   # every job-5 family's own calibration lock, also when the main lock did not select it
        from hpc.a40_routers2 import family_own_locks
        grid = json.loads(grid_path.read_text())["calibration"]["grid"]
        fams = sorted({r["family"] for r in grid} - {"fixed"} - set(REMOVED_FAMILIES))
        own = family_own_locks(grid, lock2["locked"], fams, BATCHES)
        locked += [("job5 " + k, v) for k, v in own.items() if not v["selected"] and k not in lock2["locked"]]
    else:
        print("No routers2_calibrate.json in --locks: only the selected job-5 locks are served", flush=True)
    out.mkdir(parents=True)

    # ---- router ablation (A40-fitted heads and nets, nothing refitted): AUROC/Brier on test + PC latency
    ablation = None
    if (args.locks / "ablation.pt").exists():
        from hpc import router_ablation as RA
        tiny = RA.tiny_net().to(dev).eval()
        tiny.load_state_dict(torch.load(args.locks / "tinycnn-pre40k-s42.pt", map_location="cpu", weights_only=False)["state"])
        ablation, _ = RA.run_ablation(images, labels, correct[:8], {}, np.ones(n, bool), fused, tiny, head_net, mu, sd,
                                      NAMES, args.batches,
                                      saved=torch.load(args.locks / "ablation.pt", map_location="cpu", weights_only=False))
        (out / "router_ablation.md").write_text(RA.markdown(ablation, f"Router ablation on the PC ({gpu}), test set follow-up") + "\n")
        print(RA.markdown(ablation, "Router ablation"), flush=True)
    else:
        print("No ablation.pt in --locks: router ablation skipped", flush=True)
    srng, brng = np.random.default_rng(args.seed + 1), np.random.default_rng(args.seed + 3)
    offline, timing = [], []
    for b in args.batches:
        bt = make_stream(n, b, srng, None)[0]
        nb = len(bt)
        host = torch.from_numpy(np.ascontiguousarray(images[bt.reshape(-1)])).pin_memory()
        raw_dev = torch.empty((b, 32, 32, 3), dtype=torch.uint8, device=dev)
        arms = {"fixed-resnet101": dict(family="fixed", model=ref), "fixed-mnv3l": dict(family="fixed", model=mnl)}
        keys_of = {}
        for key, Lk in locked:
            if Lk["family"] in REMOVED_FAMILIES:          # dropped routers: not served on the PC
                continue
            if Lk["batch"] == b and not Lk["fallback"]:
                nm = f"{key.split()[0]} {Lk['family']}: {Lk['policy']['name']}"
                if not Lk.get("selected", True):
                    nm += " [not selected" + ("" if Lk.get("within_budget", True) else "; outside 1 pp on cal") + "]"
                arms.setdefault(nm, Lk["policy"]); keys_of.setdefault(nm, []).append(key)
        labs = {}
        for nm, pol in arms.items():
            _, lab = simulate2(pol, bt, preds, confs, P, ref, mnl, Q)
            labs[nm] = lab
            got, rnd = accuracy_and_random(correct, bt, lab, b == 1 or pol["family"] in BATCH_LEVEL)
            refc = correct[ref][bt].astype(float)
            offline.append(dict(batch=b, arm=nm, locks=keys_of.get(nm, []), accuracy=100 * float(got.mean()),
                                gap_pp=100 * float(got.mean() - refc.mean()),
                                gap_ci=[100 * v for v in boot_ci(got.astype(float) - refc, brng, args.boot)],
                                lift_pp=100 * float(got.mean() - rnd.mean()),
                                lift_ci=[100 * v for v in boot_ci(got.astype(float) - rnd, brng, args.boot)],
                                shares=(np.bincount(lab.ravel(), minlength=9) / lab.size).tolist()))
        allp = np.stack([preds[j][bt] for j in range(8)] + [preds["r8w2"][bt]])
        names_arms = list(arms) + ["router-only resnet8", "router-only resnet8w2+head"]
        for rep in range(args.repeats):
            order = list(range(len(names_arms)))
            np.random.default_rng([args.seed, b, rep]).shuffle(order)
            for o_ in order:
                nm = names_arms[o_]

                def load(i):
                    raw_dev.copy_(host[i * b:(i + 1) * b], non_blocking=True); return raw_dev

                if nm.startswith("router-only"):
                    key = "r8" if nm.endswith("resnet8") else "r8w2"
                    step = lambda i, key=key: (ex._first(key, load(i), None, b), None)[1]
                else:
                    step = lambda i, pol=arms[nm]: ex.serve(pol, load(i), b)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16), torch.cuda.stream(stream):
                    times, e, served = measure_serial(step, nb, b, energy, args.min_seconds, args.warmup_seconds)
                row = summarize_times(times, e, b * len(times))
                row.update(batch=b, arm=nm, repeat=rep)
                if not nm.startswith("router-only"):
                    row["served_accuracy"] = 100 * float((served == labels[bt]).mean())
                    exp = np.take_along_axis(allp, labs[nm][None], 0)[0]
                    row["served_vs_offline_mismatch"] = int((served != exp).sum())
                timing.append(row)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        (out / "partial.json").write_text(json.dumps(dict(timing=timing, offline=offline), default=float))

    agg = []
    for b in args.batches:
        rows = {}
        for t in timing:
            if t["batch"] == b:
                rows.setdefault(t["arm"], []).append(t)
        made = []
        for a, rs in rows.items():
            med = {k: float(np.median([r[k] for r in rs if r.get(k) is not None]))
                   for k in ("latency_ms", "latency_p90_ms", "ms_per_image", "energy_mj_per_image", "served_accuracy")
                   if any(r.get(k) is not None for r in rs)}
            made.append(dict(batch=b, arm=a, **med, mismatch=max(r.get("served_vs_offline_mismatch", 0) for r in rs)))
        refrow = next(r for r in made if r["arm"] == "fixed-resnet101")
        for r in made:
            r["latency_saving_pct"] = 100 * (1 - r["ms_per_image"] / refrow["ms_per_image"])
            r["p90_saving_pct"] = 100 * (1 - r["latency_p90_ms"] / refrow["latency_p90_ms"])
            if r.get("energy_mj_per_image") and refrow.get("energy_mj_per_image"):
                r["energy_saving_pct"] = 100 * (1 - r["energy_mj_per_image"] / refrow["energy_mj_per_image"])
        agg += made
    res = dict(label="PC (laptop GPU) follow-up on the already-seen CIFAR-100 test set; A40-locked policies, not re-locked on PC costs",
               gpu=gpu, fixed_accuracy=fixed_acc, ablation=ablation, offline=offline, timing=agg, timing_raw=timing)
    (out / "pc_locked_test.json").write_text(json.dumps(res, indent=1, default=float))
    off = {(o["batch"], o["arm"]): o for o in offline}
    L = [f"# A40-locked routers on the PC ({gpu}): test set follow-up", "", res["label"] + ".", "",
         "Accuracy: " + ", ".join(f"{SHORT.get(k, 'router')} {v:.2f}%" for k, v in fixed_acc.items()), "",
         "| B | arm | served acc | gap [CI] | lift [CI] | throughput saving | p90 saving | energy saving | served != offline |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in agg:
        o = off.get((r["batch"], r["arm"]))
        g = f"{o['gap_pp']:+.2f} [{o['gap_ci'][0]:+.2f}, {o['gap_ci'][1]:+.2f}]" if o else "-"
        l = f"{o['lift_pp']:+.2f} [{o['lift_ci'][0]:+.2f}, {o['lift_ci'][1]:+.2f}]" if o else "-"
        es = f"{r['energy_saving_pct']:+.1f}%" if "energy_saving_pct" in r else "-"
        acc = f"{r['served_accuracy']:.2f}%" if "served_accuracy" in r else "-"
        L.append(f"| {r['batch']} | {r['arm']} | {acc} | {g} | {l} | {r['latency_saving_pct']:+.1f}% | {r['p90_saving_pct']:+.1f}% | {es} | {r['mismatch']} |")
    (out / "pc_locked_test.md").write_text("\n".join(L) + "\n")
    (out / "partial.json").unlink(missing_ok=True)
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    sys.exit(main())
