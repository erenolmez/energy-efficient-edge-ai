"""Download the ImageNet-1k validation split (HuggingFace, gated: needs a read token after accepting the
dataset terms) and ImageNetV2 matched-frequency (public), and unpack both as <out>/<name>/<class index>/*.

Only the standard library plus pyarrow (for the parquet shards). Labels in ILSVRC/imagenet-1k use the same
0..999 order as torchvision; imagenet_collect.py collect re-checks this against ResNet101's released accuracy.
Run as a CPU Slurm job (compute nodes have internet). Safe to re-run: finished steps are skipped.

  HF_TOKEN=... python fetch_data.py --out <dir> [--skip-val] [--skip-v2]
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import shutil
import tarfile
import urllib.error
import urllib.request

HF = "https://huggingface.co"
VAL_REPO = "ILSVRC/imagenet-1k"
V2_URL = f"{HF}/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz"


def get(url, token=None, dest=None):
    headers = {"User-Agent": "fetch-data/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)
    except urllib.error.HTTPError as e:
        hint = (" (gated dataset: accept the terms on its HuggingFace page with the account that owns the token, "
                "and give a fine-grained token read access to public gated repos)") if e.code in (401, 403) else ""
        raise SystemExit(f"HTTP {e.code} for {url}{hint}") from None
    with r:
        if dest is None:
            return r.read()
        tmp = Path(str(dest) + ".part")
        with open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 22)
        os.replace(tmp, dest)


def fetch_val(out, token):
    done = out / "val" / "done.json"
    if done.exists():
        print("val already unpacked"); return
    import pyarrow.parquet as pq
    tree = json.loads(get(f"{HF}/api/datasets/{VAL_REPO}/tree/main/data", token))
    shards = sorted(x["path"] for x in tree if x["path"].split("/")[-1].startswith("validation-"))
    assert shards, "No validation shards listed: accept the dataset terms on HuggingFace and check the token"
    raw = out / "raw_val"
    raw.mkdir(parents=True, exist_ok=True)
    n = 0
    for s in shards:
        local = raw / Path(s).name
        if not local.exists():
            print("download", s, flush=True)
            get(f"{HF}/datasets/{VAL_REPO}/resolve/main/{s}", token, local)
        t = pq.read_table(local)
        for img, lab in zip(t.column("image").to_pylist(), t.column("label").to_pylist()):
            assert 0 <= lab < 1000, lab
            name = Path(img.get("path") or f"val_{n:05d}.JPEG").name
            d = out / "val" / str(lab)
            d.mkdir(parents=True, exist_ok=True)
            (d / name).write_bytes(img["bytes"])
            n += 1
        print("unpacked", s, "total", n, flush=True)
    assert n == 50000, f"expected 50000 validation images, got {n}"
    done.write_text(json.dumps({"images": n, "shards": shards}))
    shutil.rmtree(raw)


def fetch_v2(out):
    done = out / "v2" / "done.json"
    if done.exists():
        print("v2 already unpacked"); return
    tgz = out / "imagenetv2-matched-frequency.tar.gz"
    if not tgz.exists():
        print("download ImageNetV2", flush=True)
        get(V2_URL, dest=tgz)
    n = 0
    with tarfile.open(tgz) as tf:
        for m in tf:
            parts = Path(m.name).parts
            if not m.isfile() or len(parts) < 2 or not parts[-2].isdigit():
                continue
            d = out / "v2" / str(int(parts[-2]))
            d.mkdir(parents=True, exist_ok=True)
            (d / Path(parts[-1]).name).write_bytes(tf.extractfile(m).read())
            n += 1
    assert n == 10000, f"expected 10000 ImageNetV2 images, got {n}"
    done.write_text(json.dumps({"images": n}))
    tgz.unlink()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--skip-v2", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.skip_v2:
        fetch_v2(a.out)
    if not a.skip_val:
        token = os.environ.get("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").read_text().strip()
        fetch_val(a.out, token)
    print("ok", a.out)


if __name__ == "__main__":
    main()
