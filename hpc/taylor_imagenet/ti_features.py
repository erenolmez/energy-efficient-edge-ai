"""Stage 2 (CPU Slurm job): the paper's 29 candidate hand-crafted features (Table 2, arXiv 1805.04252) on every validation image at its NATIVE resolution.
The papers name the features, and say the extractor is built on OpenCV and SimpleCV, but give no formulas, detector or bin edges. Definitions below are ONE explicit interpretation:
  n_keypoints              Harris corners (k=0.04, Gaussian sigma 1, 3x3 non-max suppression, response > 1% of max)
  avg_brightness, brightness_rms                mean and RMS of the per-pixel channel mean (R+G+B)/3, in [0,1]
  avg_perceived_brightness, perceived_brightness_rms   mean and RMS of sqrt(0.241 R^2 + 0.691 G^2 + 0.068 B^2)
  contrast                 standard deviation of grey level (0.299R+0.587G+0.114B)
  edge_length1..7          edges = Sobel magnitude > mean+1 std; each 8-connected component is one edge, length = pixel count;
                           share of edges in 7 bins with edges [1,2,4,8,16,32,64,inf)
  edge_angle1..7           share of edge pixels in 7 equal bins of gradient orientation over [0, pi)
  area_by_perim, aspect_ratio  main object = largest connected component of the Otsu foreground (side covering the central half of the image); area / boundary pixels; bounding box width/height
  hue1..7                  share of pixels in 7 equal bins of HSV hue over [0,360) (achromatic pixels have hue 0, as in OpenCV)
  extract  --manifest M --out D --workers W      writes D/features29.npy (50000 x 29) and names.json. Resumable by chunk.
  time     --manifest M --n 300                  single-thread ms per image for the 29 features (batch 1, native decode + features; JPEG decode reported separately)"""
import argparse, json, time, sys, os
from pathlib import Path
import numpy as np
from scipy import ndimage
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
from ti_common import read_manifest, atomic_save

NAMES = ["n_keypoints", "avg_brightness", "brightness_rms", "avg_perceived_brightness", "perceived_brightness_rms", "contrast"] + \
        [f"edge_length{i}" for i in range(1, 8)] + [f"edge_angle{i}" for i in range(1, 8)] + ["area_by_perim", "aspect_ratio"] + [f"hue{i}" for i in range(1, 8)]
assert len(NAMES) == 29
ST8 = np.ones((3, 3)); LBINS = [1, 2, 4, 8, 16, 32, 64, 10 ** 9]

def feats(img):
    x = np.asarray(img, dtype=np.float32) / 255.0; H, W = x.shape[:2]; r, g, b = x[..., 0], x[..., 1], x[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b; out = np.zeros(29, np.float32)
    ix, iy = ndimage.sobel(gray, 1), ndimage.sobel(gray, 0)               # d/dx, d/dy
    sxx, syy, sxy = (ndimage.gaussian_filter(v, 1) for v in (ix * ix, iy * iy, ix * iy))
    h = sxx * syy - sxy ** 2 - 0.04 * (sxx + syy) ** 2
    out[0] = ((h == ndimage.maximum_filter(h, 3)) & (h > 0.01 * h.max()) & (h > 0)).sum()
    bri = (r + g + b) / 3.0; pb = np.sqrt(0.241 * r ** 2 + 0.691 * g ** 2 + 0.068 * b ** 2)
    out[1], out[2], out[3], out[4], out[5] = bri.mean(), np.sqrt((bri ** 2).mean()), pb.mean(), np.sqrt((pb ** 2).mean()), gray.std()
    mag = np.hypot(ix, iy); edges = mag > mag.mean() + mag.std()
    le, ne = ndimage.label(edges, ST8)
    if ne: out[6:13] = np.histogram(np.bincount(le.ravel())[1:], LBINS)[0] / ne
    if edges.any():
        ang = np.mod(np.arctan2(iy[edges], ix[edges]), np.pi); out[13:20] = np.histogram(ang, 7, (0, np.pi))[0] / edges.sum()
    hist, be = np.histogram(gray, 64, (0, 1)); w0 = np.cumsum(hist); m0 = np.cumsum(hist * be[:-1]); w1 = w0[-1] - w0; m1 = m0[-1] - m0
    btw = np.where((w0 > 0) & (w1 > 0), (m0 / np.maximum(w0, 1) - m1 / np.maximum(w1, 1)) ** 2 * w0 * w1, 0.0); thr = be[btw.argmax() + 1]
    fg = gray > thr
    if gray[H // 4: 3 * H // 4, W // 4: 3 * W // 4].mean() <= thr: fg = ~fg
    lo, no = ndimage.label(fg); out[21] = 1.0
    if no:
        big = lo == (np.bincount(lo.ravel())[1:].argmax() + 1); per = (big & ~ndimage.binary_erosion(big)).sum()
        out[20] = big.sum() / max(per, 1); ys, xs = np.nonzero(big); out[21] = (np.ptp(xs) + 1) / (np.ptp(ys) + 1)
    mx, mn = x.max(2), x.min(2); d = mx - mn; dd = np.maximum(d, 1e-8)
    hue = np.where(d == 0, 0.0, np.where(mx == r, ((g - b) / dd) % 6, np.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4))) * 60.0
    out[22:29] = np.bincount(np.minimum((hue / (360.0 / 7)).astype(int).ravel(), 6), minlength=7) / hue.size
    return out

def work(job):
    paths, = job
    return np.stack([feats(Image.open(p).convert("RGB")) for p in paths])

def main():
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("extract"); q.add_argument("--manifest", required=True); q.add_argument("--out", required=True); q.add_argument("--workers", type=int, default=12); q.add_argument("--chunk", type=int, default=250)
    q = s.add_parser("time"); q.add_argument("--manifest", required=True); q.add_argument("--n", type=int, default=300); q.add_argument("--out")
    a = p.parse_args(); paths, labels = read_manifest(a.manifest)
    if a.cmd == "time":
        rng = np.random.default_rng(0); ids = rng.choice(len(paths), a.n, replace=False); dec = fe = 0.0
        feats(Image.open(paths[ids[0]]).convert("RGB"))
        for i in ids:
            t = time.perf_counter(); im = Image.open(paths[i]).convert("RGB"); t1 = time.perf_counter(); feats(im); t2 = time.perf_counter(); dec += t1 - t; fe += t2 - t1
        r = dict(decode_ms=1e3 * dec / a.n, feature_ms=1e3 * fe / a.n, n=a.n, threads=1, host=os.uname().nodename); print(r)
        if a.out: Path(a.out).write_text(json.dumps(r))
        return
    from multiprocessing import Pool
    out = Path(a.out); (out / "parts").mkdir(parents=True, exist_ok=True); n = len(paths)
    chunks = [(s_, min(s_ + a.chunk, n)) for s_ in range(0, n, a.chunk)]; todo = [c for c in chunks if not (out / "parts" / f"{c[0]:06d}.npy").exists()]
    print(f"{len(chunks)} chunks, {len(todo)} to do", flush=True); t0 = time.time()
    with Pool(a.workers) as pool:
        for k, (c, arr) in enumerate(zip(todo, pool.imap(work, [(paths[c[0]:c[1]],) for c in todo]))):
            atomic_save(out / "parts" / f"{c[0]:06d}.npy", arr)
            if k % 20 == 0: print(f"{k+1}/{len(todo)} chunks {time.time()-t0:.0f}s", flush=True)
    F = np.concatenate([np.load(out / "parts" / f"{c[0]:06d}.npy") for c in chunks]); assert F.shape == (n, 29) and np.isfinite(F).all()
    atomic_save(out / "features29.npy", F); (out / "names.json").write_text(json.dumps(NAMES)); print("done", F.shape, f"{time.time()-t0:.0f}s")
if __name__ == "__main__": main()
