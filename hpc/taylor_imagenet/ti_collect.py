"""Stage 1 (GPU/CPU Slurm job): per-image predictions of the 14 candidate CNNs on the 50k ILSVRC2012 validation images, and per-model costs.
  manifest  <val_dir> <manifest.csv>          write the fixed image order (login node ok)
  models                                      load all 14 (needs internet), print the mapping paper-model -> weights, parameter counts
  predict   --manifest M --out D [--models ..] top-5 class ids per image per model, FP32 (TF32 off), model's own preprocessing. Resumable per model.
  costs     --device cuda|cpu --out costs.json  batch-1 forward time (median) per model; cuda: NVML energy (total and idle-subtracted); cpu: --threads
Costs use random normalised input of the model's size: forward only, no image decoding or resizing (paper: model load excluded, same here)."""
import argparse, json, time, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from ti_common import *

def cmd_models(a):
    import torch
    rep = {}
    for n in PAPER_ORDER:
        m, tf, sz, sid, ex = load_model(n); p = sum(x.numel() for x in m.parameters()) / 1e6
        rep[n] = dict(weights=sid, exact_tf_port=ex, input=sz, params_m=round(p, 2)); print(f"{n:18s} -> {sid:45s} input {sz} params {p:.1f}M exact={ex}", flush=True)
    Path(a.out).write_text(json.dumps(rep, indent=1)) if a.out else None

def cmd_predict(a):
    import torch
    from PIL import Image
    paths, labels = read_manifest(a.manifest); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False; dev = "cuda" if torch.cuda.is_available() else "cpu"
    class DS(torch.utils.data.Dataset):
        def __init__(s, tf): s.tf = tf
        def __len__(s): return len(paths)
        def __getitem__(s, i): return s.tf(Image.open(paths[i]).convert("RGB"))
    meta = {}
    for n in (a.models or PAPER_ORDER):
        f = out / f"pred_{n}.npy"
        if f.exists(): print("skip", n, flush=True); continue
        m, tf, sz, sid, ex = load_model(n); m = m.to(dev); t0 = time.time(); res = []
        dl = torch.utils.data.DataLoader(DS(tf), batch_size=a.batch, num_workers=a.workers, shuffle=False)
        with torch.no_grad():
            for i, x in enumerate(dl):
                res.append(m(x.to(dev)).float().topk(5, 1).indices.cpu().numpy().astype(np.int16))
                if i % 50 == 0: print(f"{n} {i*a.batch}/{len(paths)} {time.time()-t0:.0f}s", flush=True)
        P = np.concatenate(res); atomic_save(f, P)
        print(f"DONE {n} {sid} top1 {100*(P[:,0]==labels).mean():.2f} top5 {100*(P==labels[:,None]).any(1).mean():.2f} in {time.time()-t0:.0f}s", flush=True)
        meta[n] = dict(weights=sid, exact_tf_port=ex, input=sz, top1=float(100 * (P[:, 0] == labels).mean()))
        (out / f"meta_{n}.json").write_text(json.dumps(meta[n]))
        del m; torch.cuda.empty_cache()

def cmd_costs(a):
    import torch
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    cuda = a.device == "cuda"
    if not cuda: torch.set_num_threads(a.threads)
    nv = None
    if cuda:
        try:
            import pynvml; pynvml.nvmlInit(); nv = pynvml.nvmlDeviceGetHandleByIndex(0)
            print("GPU", pynvml.nvmlDeviceGetName(nv), flush=True)
        except Exception as e: print("NVML unavailable:", e, flush=True)
    idle_w = None
    if nv:
        time.sleep(3); v = []
        for _ in range(50): v.append(pynvml.nvmlDeviceGetPowerUsage(nv) / 1e3); time.sleep(0.1)
        idle_w = float(np.median(v)); print(f"idle power {idle_w:.1f} W", flush=True)
    res = {}
    for n in PAPER_ORDER:
        m, tf, sz, sid, ex = load_model(n)
        x = torch.randn(1, 3, sz, sz)
        if cuda: m, x = m.cuda(), x.cuda()
        with torch.no_grad():
            for _ in range(30 if cuda else 3): m(x)
            if cuda: torch.cuda.synchronize()
            reps = a.reps if cuda else max(10, a.reps // 10); ts = []
            for _ in range(reps):
                t = time.perf_counter(); m(x)
                if cuda: torch.cuda.synchronize()
                ts.append(1e3 * (time.perf_counter() - t))
            r = dict(weights=sid, input=sz, ms=float(np.median(ts)), ms_mean=float(np.mean(ts)), ms_p10=float(np.percentile(ts, 10)), ms_p90=float(np.percentile(ts, 90)))
            if nv:   # energy: counter delta over a back-to-back loop (idle power subtracted as in the paper's measurement and also kept total)
                loops = max(300, a.reps); torch.cuda.synchronize(); e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(nv); t = time.perf_counter()
                for _ in range(loops): m(x)
                torch.cuda.synchronize(); dt = time.perf_counter() - t; e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(nv)
                tot = (e1 - e0) / loops; r.update(mj_total=float(tot), mj_active=float(tot - idle_w * 1e3 * dt / loops), loop_ms=1e3 * dt / loops)
        res[n] = r; print(n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        del m
    Path(a.out).write_text(json.dumps(dict(device=a.device, idle_w=idle_w, threads=None if cuda else a.threads, models=res), indent=1))

if __name__ == "__main__":
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("manifest"); q.add_argument("val_dir"); q.add_argument("out")
    q = s.add_parser("models"); q.add_argument("--out")
    q = s.add_parser("predict"); q.add_argument("--manifest", required=True); q.add_argument("--out", required=True); q.add_argument("--models", nargs="+")
    q.add_argument("--batch", type=int, default=250); q.add_argument("--workers", type=int, default=10)
    q = s.add_parser("costs"); q.add_argument("--device", choices=["cuda", "cpu"], required=True); q.add_argument("--out", required=True)
    q.add_argument("--reps", type=int, default=300); q.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if a.cmd == "manifest": print(len(make_manifest(a.val_dir, a.out)), "images")
    else: {"models": cmd_models, "predict": cmd_predict, "costs": cmd_costs}[a.cmd](a)
