"""Shared pieces for the Taylor et al. ImageNet replication (HPC). Never touches CIFAR or the router bank.
The 14 candidates of the paper (TensorFlow-Slim, ILSVRC2012): MobileNet_v1 {1.0, 0.75, 0.5, 0.25}, Inception_v1..v4, ResNet_v1 {50,101,152}, ResNet_v2 {50,101,152}.
The original TF-slim checkpoints are not used here (TensorFlow is not in the cluster env). Each paper model is mapped to the closest PyTorch weights that exist.
`exact` = the weights are a port of the TF-slim checkpoint; otherwise the architecture family/size is matched but the weights and training recipe differ."""
import csv, json, os
from pathlib import Path
import numpy as np

# paper name -> list of (source, id, exact); first one that loads wins. source: timm | tv (torchvision)
MODEL_MAP = {
    "mobilenet_v1_100": [("timm", "mobilenetv1_100.ra4_e3600_r224_in1k", False)],
    "mobilenet_v1_075": [("tv", "mnasnet0_75", False), ("timm", "mobilenetv2_050.lamb_in1k", False)],
    "mobilenet_v1_050": [("tv", "mnasnet0_5", False), ("timm", "mobilenetv2_050.lamb_in1k", False)],
    "mobilenet_v1_025": [("timm", "tinynet_e.in1k", False), ("timm", "mobilenetv3_small_050.lamb_in1k", False)],
    "inception_v1": [("tv", "googlenet", True)],
    "inception_v2": [("timm", "inception_v3.tv_in1k", False), ("timm", "inception_v3.gluon_in1k", False)],
    "inception_v3": [("timm", "inception_v3.tf_in1k", True)],
    "inception_v4": [("timm", "inception_v4.tf_in1k", True)],
    "resnet_v1_50": [("timm", "resnet50.tv_in1k", False)],
    "resnet_v1_101": [("timm", "resnet101.tv_in1k", False)],
    "resnet_v1_152": [("timm", "resnet152.tv_in1k", False)],
    "resnet_v2_50": [("timm", "resnetv2_50.a1h_in1k", False)],
    "resnet_v2_101": [("timm", "resnetv2_101.a1h_in1k", False)],
    "resnet_v2_152": [("timm", "resnet152.tv2_in1k", False)],
}
PAPER_ORDER = list(MODEL_MAP)

def load_model(name):
    """Returns (model.eval(), transform, input_size, source_id, exact). Weights come from the HF hub / torchvision (compute nodes have internet)."""
    import torch
    last = None
    for src, mid, exact in MODEL_MAP[name]:
        try:
            if src == "timm":
                import timm
                m = timm.create_model(mid, pretrained=True).eval()
                cfg = timm.data.resolve_data_config({}, model=m); tf = timm.data.create_transform(**cfg)
                return m, tf, int(cfg["input_size"][-1]), f"timm:{mid}", exact
            import torchvision
            fn = getattr(torchvision.models, mid)
            wcls = torchvision.models.get_model_weights(mid)
            w = list(wcls)[0] if not hasattr(wcls, "IMAGENET1K_V1") else wcls.IMAGENET1K_V1
            m = fn(weights=w).eval()   # googlenet: torchvision sets transform_input=True itself when weights are given (its weights need it)
            tf = w.transforms(); return m, tf, int(getattr(tf, "crop_size", [224])[0]), f"tv:{mid}", exact
        except Exception as e:
            last = e; print(f"  {name}: {src}:{mid} unavailable ({type(e).__name__}: {str(e)[:100]})", flush=True)
    raise RuntimeError(f"no weights for {name}: {last}")

def make_manifest(val_dir, out_csv):
    """val_dir/<class index 0..999>/*.JPEG (layout written by hpc/imagenet_router/fetch_data.py). Order: class index, then file name."""
    val_dir = Path(val_dir); rows = []
    dirs = [d for d in val_dir.iterdir() if d.is_dir() and d.name.isdigit()]
    assert sorted(int(d.name) for d in dirs) == list(range(1000)), "val_dir needs class folders 0..999"
    for d in sorted(dirs, key=lambda p: int(p.name)):
        rows += [(str(f), int(d.name)) for f in sorted(d.iterdir()) if f.suffix.lower() in (".jpeg", ".jpg", ".png")]
    assert len(rows) == 50000, f"expected 50000 validation images, found {len(rows)}"
    out_csv = Path(out_csv); assert not out_csv.exists(), f"{out_csv} exists"
    with open(out_csv, "w", newline="") as f: csv.writer(f).writerows([("path", "label")] + rows)
    return rows

def read_manifest(p):
    with open(p, newline="") as f: r = list(csv.DictReader(f))
    return [x["path"] for x in r], np.array([int(x["label"]) for x in r])

def atomic_save(path, arr):
    tmp = Path(str(path) + ".tmp.npy"); np.save(tmp, arr); os.replace(tmp, path)
