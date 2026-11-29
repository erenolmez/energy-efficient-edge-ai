"""ImageNet router study, stage 1: per-image labels of the eight pretrained classifiers, and A40 costs.

Separate from the CIFAR-100 study. The eight classifiers are the torchvision ImageNet-1k pretrained
weights, used as released (no fine-tuning). Because those weights were trained on ImageNet *train*,
correctness labels on train images are optimistic; they are collected only as a labeled control.
Router fitting, calibration and held-out evaluation all come from the 50k ILSVRC2012 validation set
(split later by imagenet_router.py), plus ImageNetV2 as an extra held-out set.

  manifest   (login/CPU)  Build a CSV manifest (path,label) from an image folder. Label indices follow
                          torchvision's order: sorted WordNet ids (n01440764 = 0). ImageNetV2 folders
                          are named 0..999 and are mapped by int(name), never by string sort.
  weights    (login)      Download the eight torchvision weight files into TORCH_HOME.
  collect    (GPU, Slurm) Decode every image once (resize 256, center crop 224, bilinear), run the eight
                          models in FP32 (TF32 off), and save per image: label, top-1 prediction,
                          max softmax, true-class probability of every model, a 64x64 uint8 router
                          thumbnail of the same 224 crop, and MobileNetV3-Small pooled features (used
                          only as a diagnostic ceiling, not a deployable router).
  costs      (GPU, Slurm) A40 latency and NVML GPU energy per classifier and batch size, all eight
                          models resident, FP16 autocast, channels_last; plus router-network costs.

Nothing here selects policies or reads held-out results.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

MODELS = ("resnet18", "resnet34", "resnet50", "resnet101",
          "mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0", "shufflenet_v2_x1_0")
# Best released torchvision weights for each architecture.
WEIGHTS = {"resnet18": "ResNet18_Weights.IMAGENET1K_V1", "resnet34": "ResNet34_Weights.IMAGENET1K_V1",
           "resnet50": "ResNet50_Weights.IMAGENET1K_V2", "resnet101": "ResNet101_Weights.IMAGENET1K_V2",
           "mobilenet_v3_small": "MobileNet_V3_Small_Weights.IMAGENET1K_V1",
           "mobilenet_v3_large": "MobileNet_V3_Large_Weights.IMAGENET1K_V2",
           "efficientnet_b0": "EfficientNet_B0_Weights.IMAGENET1K_V1",
           "shufflenet_v2_x1_0": "ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1"}
REFERENCE = "resnet101"
PROBE = (8, 16, 32, 64, 128)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
THUMB = 64
IMG_EXT = (".jpeg", ".jpg", ".png")


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def log(**row):
    print(json.dumps(row), flush=True)


# ----------------------------------------------------------------------------- manifest

def wnid_order(train_dir=None, wnid_file=None):
    if wnid_file:
        wnids = [w.strip() for w in Path(wnid_file).read_text().split() if w.strip()]
    else:
        wnids = sorted(d.name for d in Path(train_dir).iterdir() if d.is_dir())
    require(len(wnids) == 1000 and len(set(wnids)) == 1000 and all(w.startswith("n") for w in wnids),
            f"Expected 1000 WordNet ids, got {len(wnids)}")
    return sorted(wnids)


def build_manifest(args):
    root = Path(args.root)
    rows = []
    if args.layout == "wnid":            # root/<wnid>/*.JPEG (train, or val reorganised)
        order = {w: i for i, w in enumerate(wnid_order(root, args.wnids))}
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            require(d.name in order, f"Unknown class folder {d.name}")
            files = sorted(f for f in d.iterdir() if f.suffix.lower() in IMG_EXT)
            if args.per_class:
                rng = np.random.default_rng([args.seed, order[d.name]])
                files = [files[i] for i in sorted(rng.choice(len(files), args.per_class, replace=False))]
            rows += [(str(f), order[d.name]) for f in files]
    elif args.layout in ("v2", "index"):  # root/<0..999>/*: folder name = class index (ImageNetV2, fetch_data.py)
        dirs = [p for p in root.iterdir() if p.is_dir()]
        require(sorted(int(p.name) for p in dirs) == list(range(1000)), "Need class folders 0..999")
        for d in sorted(dirs, key=lambda p: int(p.name)):
            rows += [(str(f), int(d.name)) for f in sorted(d.iterdir()) if f.suffix.lower() in IMG_EXT]
    elif args.layout == "flat-csv":      # root/*.JPEG + Kaggle LOC_val_solution.csv (ImageId,PredictionString)
        order = {w: i for i, w in enumerate(wnid_order(wnid_file=args.wnids))}
        with open(args.labels, newline="") as f:
            for r in csv.DictReader(f):
                wnid = r["PredictionString"].split()[0]
                path = root / f"{r['ImageId']}.JPEG"
                require(path.exists(), f"Missing {path}")
                rows.append((str(path), order[wnid]))
        rows.sort()
    else:
        raise ValueError(args.layout)
    labels = np.array([r[1] for r in rows])
    counts = np.bincount(labels, minlength=1000)
    require(len(rows) > 0 and counts.min() > 0, "Some classes have no images")
    out = Path(args.out)
    require(not out.exists(), f"Refusing to overwrite {out}")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label"])
        w.writerows(rows)
    log(manifest=str(out), images=len(rows), per_class_min=int(counts.min()), per_class_max=int(counts.max()),
        sha256=sha256(out))


def read_manifest(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["path"] for r in rows], np.array([int(r["label"]) for r in rows], dtype=np.int16)


# ----------------------------------------------------------------------------- models

def load_models(device="cpu"):
    import torchvision
    nets = {}
    for name in MODELS:
        weights = torchvision.models.get_weight(WEIGHTS[name])
        net = getattr(torchvision.models, name)(weights=weights).eval().to(device)
        nets[name] = (net, weights)
    return nets


def download_weights(args):
    nets = load_models("cpu")
    out = {n: dict(weights=WEIGHTS[n], url=w.url, released_acc1=w.meta["_metrics"]["ImageNet-1K"]["acc@1"],
                   params=sum(p.numel() for p in net.parameters()))
           for n, (net, w) in nets.items()}
    print(json.dumps(out, indent=2))


# ----------------------------------------------------------------------------- collect

class Decoded:
    """PIL decode -> resize 256 (bilinear) -> center crop 224 -> uint8 CHW. One crop shared by all models."""

    def __init__(self, paths, labels):
        self.paths, self.labels = paths, labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import torch
        from PIL import Image
        from torchvision.transforms import functional as F
        from torchvision.transforms import InterpolationMode
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB")
            im = F.resize(im, 256, interpolation=InterpolationMode.BILINEAR, antialias=True)
            im = F.center_crop(im, 224)
            x = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1)
        return x, int(self.labels[i]), i


def collect(args):
    import torch
    import torch.nn.functional as Fn
    from torch.utils.data import DataLoader

    smoke = bool(os.environ.get("IMAGENET_ROUTER_SMOKE"))   # offline CPU test only
    require(smoke or os.environ.get("SLURM_JOB_ID"), "Run inside a Slurm allocation")
    require(smoke or torch.cuda.is_available(), "CUDA required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.ones(16, device=dev).sum().item()   # preflight: catches busy/unavailable GPUs early

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    nets = load_models(dev)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    # MobileNetV3-Small pooled features for the diagnostic ceiling.
    mns = nets["mobilenet_v3_small"][0]

    receipt = {"models": {n: WEIGHTS[n] for n in MODELS}, "preprocess": "resize256 bilinear antialias, "
               "center crop 224, ImageNet mean/std, FP32, TF32 off", "thumb": THUMB,
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
               "host": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID"), "roles": {}}
    for spec in args.role:
        role, manifest = spec.split("=", 1)
        dest = out / role
        if (dest / "done.json").exists():
            log(role=role, skipped="already complete")
            receipt["roles"][role] = json.loads((dest / "done.json").read_text())
            continue
        dest.mkdir(parents=True, exist_ok=True)
        paths, labels = read_manifest(manifest)
        n = len(paths)
        thumbs_only = role.startswith("thumbs_")   # class-predictor data: thumbnails + true labels only
        loader = DataLoader(Decoded(paths, labels), batch_size=args.batch, num_workers=args.workers,
                            pin_memory=True, shuffle=False, persistent_workers=False)
        pred = np.zeros((len(MODELS), n), np.int16)
        conf = np.zeros((len(MODELS), n), np.float16)
        ptrue = np.zeros((len(MODELS), n), np.float16)
        thumbs = np.lib.format.open_memmap(dest / "thumbs64.npy", mode="w+", dtype=np.uint8,
                                           shape=(n, 3, THUMB, THUMB))
        feats = None if thumbs_only else np.zeros((n, 576), np.float16)
        t0 = time.time()
        with torch.inference_mode():
            for step, (x8, y, idx) in enumerate(loader):
                idx = idx.numpy()
                x8 = x8.to(dev, non_blocking=True)
                y = y.to(dev)
                x = (x8.float() / 255 - mean) / std
                th = Fn.interpolate(x8.float(), size=(THUMB, THUMB), mode="bilinear", antialias=True,
                                    align_corners=False)
                thumbs[idx] = th.round().clamp(0, 255).to(torch.uint8).cpu().numpy()
                if thumbs_only:
                    if step % 200 == 0:
                        log(role=role, done=int(idx[-1]) + 1, of=n, s=round(time.time() - t0, 1))
                    continue
                for k, name in enumerate(MODELS):
                    prob = nets[name][0](x).float().softmax(1)
                    c, p = prob.max(1)
                    pred[k, idx] = p.cpu().numpy()
                    conf[k, idx] = c.cpu().numpy()
                    ptrue[k, idx] = prob.gather(1, y[:, None])[:, 0].cpu().numpy()
                f = mns.avgpool(mns.features(x)).flatten(1)
                feats[idx] = f.cpu().numpy()
                if step % 50 == 0:
                    log(role=role, done=int(idx[-1]) + 1, of=n, s=round(time.time() - t0, 1))
        thumbs.flush()
        if thumbs_only:
            np.save(dest / "labels.npy", labels)
            info = dict(role=role, manifest=manifest, manifest_sha256=sha256(manifest), images=n,
                        thumbs_only=True, seconds=round(time.time() - t0, 1))
            write_json(dest / "done.json", info)
            receipt["roles"][role] = info
            log(**info)
            continue
        correct = pred == labels[None, :]
        np.savez(dest / "labels.npz", labels=labels, pred=pred, conf=conf, ptrue=ptrue, correct=correct)
        np.save(dest / "mnv3s_features.npy", feats)
        acc = {m: round(100 * float(correct[k].mean()), 3) for k, m in enumerate(MODELS)}
        released = {m: nets[m][1].meta["_metrics"]["ImageNet-1K"]["acc@1"] for m in MODELS}
        info = dict(role=role, manifest=manifest, manifest_sha256=sha256(manifest), images=n, acc=acc,
                    released_acc=released, seconds=round(time.time() - t0, 1),
                    files={f: sha256(dest / f) for f in ("labels.npz", "mnv3s_features.npy")})
        if role.startswith("val"):
            # On the official val set our shared 256/224 crop should land near the released numbers. A
            # large miss means a wrong label mapping, so stop before any router work uses these labels.
            gap = abs(acc[REFERENCE] - released[REFERENCE])
            require(gap < 2.5, f"ResNet101 val accuracy {acc[REFERENCE]} vs released {released[REFERENCE]}: "
                               "check the class-index mapping")
        write_json(dest / "done.json", info)
        receipt["roles"][role] = info
        log(**{k: v for k, v in info.items() if k != "files"})
    write_json(out / "collect_receipt.json", receipt)


# ----------------------------------------------------------------------------- costs

def costs(args):
    import torch
    import torch.nn.functional as Fn
    import pynvml
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from routers import build_router, ROUTER_ARCHS

    require(os.environ.get("SLURM_JOB_ID"), "Run inside a Slurm allocation")
    require(torch.cuda.is_available(), "CUDA required")
    dev = torch.device("cuda")
    torch.ones(16, device=dev).sum().item()
    torch.backends.cudnn.benchmark = True
    out = Path(args.output)
    require(not out.exists(), f"Refusing to overwrite {out}")

    pynvml.nvmlInit()
    props = torch.cuda.get_device_properties(0)
    want = str(getattr(props, "uuid", "")).lower().replace("gpu-", "")
    handle, match = None, "uuid"
    for i in range(pynvml.nvmlDeviceGetCount()):
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        u = pynvml.nvmlDeviceGetUUID(h)
        u = (u.decode() if isinstance(u, bytes) else u).lower().replace("gpu-", "")
        if want and u == want:
            handle = h
    if handle is None:   # CUDA_VISIBLE_DEVICES remaps indices, so only trust a single visible NVML device
        require(pynvml.nvmlDeviceGetCount() == 1, "Could not match the allocated GPU in NVML")
        handle, match = pynvml.nvmlDeviceGetHandleByIndex(0), "single-device"
    energy = lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)  # mJ

    nets = load_models(dev)
    for n in MODELS:
        nets[n] = nets[n][0].half().to(memory_format=torch.channels_last)
    routers = {a: build_router(a, outputs=8).to(dev).half().to(memory_format=torch.channels_last).eval()
               for a in ROUTER_ARCHS}
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1).half()
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1).half()
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    info = dict(gpu=torch.cuda.get_device_name(0), host=os.uname().nodename, job=os.environ.get("SLURM_JOB_ID"),
                nvml_match=match, torch=torch.__version__, total_bytes=total, free_after_load_bytes=free,
                power_limit_w=pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000,
                timing="uint8 224 crop already on GPU -> normalize (FP16) -> model -> argmax -> int readback; "
                       "router: uint8 224 -> resize to router input -> router -> readback; "
                       "one batch in flight, stream sync each iteration; all models resident")
    # Idle draw, for reference (energy below is whole-GPU, idle included).
    time.sleep(2)
    e0, t0 = energy(), time.time()
    time.sleep(args.idle_seconds)
    info["idle_w"] = (energy() - e0) / 1000 / (time.time() - t0)

    def model_step(name, x8):
        x = (x8.half() / 255 - mean) / std
        return nets[name](x.contiguous(memory_format=torch.channels_last)).argmax(1).cpu()

    def router_step(arch, x8):
        size = routers[arch].input_size
        x = Fn.interpolate(x8.half(), size=(size, size), mode="bilinear", antialias=True, align_corners=False) / 255
        return routers[arch](x.contiguous(memory_format=torch.channels_last)).float().cpu()

    rows = []
    probe = tuple(int(b) for b in args.batches.split(",")) if args.batches else PROBE
    gen = torch.Generator(device=dev).manual_seed(0)
    jobs = [("model", n) for n in MODELS] + [("router", a) for a in ROUTER_ARCHS]
    with torch.inference_mode():
        for b in probe:
            x8 = torch.randint(0, 256, (b, 3, 224, 224), device=dev, dtype=torch.uint8, generator=gen)
            peak = {}
            for rep in range(args.repeats):
                order = list(jobs)
                np.random.default_rng([rep, b]).shuffle(order)   # interleave to spread drift
                for kind, name in order:
                    step = (lambda: model_step(name, x8)) if kind == "model" else (lambda: router_step(name, x8))
                    if rep == 0:
                        torch.cuda.reset_peak_memory_stats()
                    for _ in range(args.warmup):
                        step()
                    torch.cuda.synchronize()
                    if rep == 0:
                        peak[name] = torch.cuda.max_memory_allocated()
                    times, iters = [], 0
                    e0, w0 = energy(), time.perf_counter()
                    while time.perf_counter() - w0 < args.min_seconds or iters < 20:
                        s = time.perf_counter()
                        step()
                        torch.cuda.synchronize()
                        times.append(time.perf_counter() - s)
                        iters += 1
                    wall = time.perf_counter() - w0
                    e = (energy() - e0) / 1000
                    rows.append(dict(kind=kind, name=name, batch=b, repeat=rep, iters=iters,
                                     median_ms=1000 * float(np.median(times)), mean_ms=1000 * wall / iters,
                                     p95_ms=1000 * float(np.percentile(times, 95)),
                                     energy_j_per_batch=e / iters, energy_mj_per_image=1000 * e / iters / b,
                                     avg_power_w=e / wall,
                                     temp_c=pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)))
                    log(**rows[-1])
            info.setdefault("peak_bytes", {})[b] = peak
    info["rows"] = rows
    summary = {}
    for kind, name in jobs:
        for b in probe:
            r = [x for x in rows if x["name"] == name and x["batch"] == b]
            summary.setdefault(name, {})[b] = dict(
                kind=kind, latency_ms=float(np.median([x["median_ms"] for x in r])),
                energy_j=float(np.median([x["energy_j_per_batch"] for x in r])),
                latency_ms_range=[min(x["median_ms"] for x in r), max(x["median_ms"] for x in r)],
                energy_j_range=[min(x["energy_j_per_batch"] for x in r), max(x["energy_j_per_batch"] for x in r)])
    info["summary"] = summary
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, info)
    log(costs=str(out), free_after_load_gib=round(free / 2 ** 30, 2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--root", required=True)
    m.add_argument("--layout", choices=("wnid", "v2", "index", "flat-csv"), required=True)
    m.add_argument("--wnids", help="file with the 1000 WordNet ids (default: class folders of --root)")
    m.add_argument("--labels", help="LOC_val_solution.csv for --layout flat-csv")
    m.add_argument("--per-class", type=int, default=0, help="sample this many images per class (train control)")
    m.add_argument("--seed", type=int, default=42)
    m.add_argument("--out", required=True)
    sub.add_parser("weights")
    c = sub.add_parser("collect")
    c.add_argument("--role", action="append", required=True, help="role=manifest.csv (val, v2, train_control; "
                   "a role named thumbs_* stores thumbnails and labels only)")
    c.add_argument("--output", required=True)
    c.add_argument("--batch", type=int, default=128)
    c.add_argument("--workers", type=int, default=8)
    k = sub.add_parser("costs")
    k.add_argument("--output", required=True)
    k.add_argument("--repeats", type=int, default=5)
    k.add_argument("--batches", default="", help="comma-separated batch sizes (default 8,16,32,64,128)")
    k.add_argument("--warmup", type=int, default=20)
    k.add_argument("--min-seconds", type=float, default=2.0)
    k.add_argument("--idle-seconds", type=float, default=10.0)
    a = p.parse_args(argv)
    {"manifest": build_manifest, "weights": download_weights, "collect": collect, "costs": costs}[a.cmd](a)


if __name__ == "__main__":
    main()
