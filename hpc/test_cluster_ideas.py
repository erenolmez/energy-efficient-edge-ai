import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import cluster_ideas as ci

# gradient check of MLP + LatentCluster
rng = np.random.default_rng(0)
X = rng.standard_normal((40, 6)).astype(np.float32); C = (rng.random((40, 5)) < 0.6).astype(np.float32)
lc = ci.LatentCluster(C, rng.standard_normal((4, 5)), balance=0.7)
net = ci.MLP(6, 7, 4, rng)
idx = np.arange(40)
out = net.forward(X); loss, dO, ge = lc.lg(out, idx); g = net.backward(dO) + ge
def f():
    return lc.loss(net.forward(X), idx)
maxerr = 0
for p, gp in zip(net.params + lc.extra, g):
    flat = p.reshape(-1)
    for i in rng.choice(flat.size, min(6, flat.size), replace=False):
        old = flat[i]; flat[i] = old + 1e-3; l1 = f(); flat[i] = old - 1e-3; l2 = f(); flat[i] = old
        num = (l1 - l2) / 2e-3; maxerr = max(maxerr, abs(num - gp.reshape(-1)[i]))
print("grad check max abs err", maxerr); assert maxerr < 2e-3
sm = ci.SoftmaxCE(rng.integers(0, 4, 40), 4); out = net.forward(X); l, dO, _ = sm.lg(out, idx); g = net.backward(dO)
maxerr = 0
for p, gp in zip(net.params, g):
    flat = p.reshape(-1)
    for i in rng.choice(flat.size, min(6, flat.size), replace=False):
        old = flat[i]; flat[i] = old + 1e-3; l1 = sm.loss(net.forward(X), idx); flat[i] = old - 1e-3; l2 = sm.loss(net.forward(X), idx); flat[i] = old
        maxerr = max(maxerr, abs((l1 - l2) / 2e-3 - gp.reshape(-1)[i]))
print("softmax grad err", maxerr); assert maxerr < 2e-3

# synthetic bank
n, M, R, K = 10000, 12, 3, 6
cl = rng.integers(0, K, n)
cen = rng.standard_normal((K, 16)) * 2
feat = (cen[cl] + rng.standard_normal((n, 16))).astype(np.float32)
acc = np.clip(rng.uniform(0.55, 0.95, (K, M)), 0, 1); acc[:, R] = 0.93
acc[0, :] = 0.97; acc[0, R] = 0.97          # easy cluster: everyone right
Cb = (rng.random((n, M)) < acc[cl]).astype(int)
labels = rng.integers(0, 100, n)
logits = np.zeros((M, n, 100), np.float32)
for m in range(M):
    pred = np.where(Cb[:, m] == 1, labels, (labels + 1) % 100); logits[m, np.arange(n), pred] = 5
names = ["m%d" % i for i in range(M)]; names[R] = "resnet101"
role = np.r_[np.zeros(8000, int), np.ones(2000, int)]
d = Path("/tmp/cluster_ideas_synth"); d.mkdir(exist_ok=True)
np.savez(d / "bank.npz", names=np.array(names), labels=labels, role=role, logits=logits)
rows = []
for B in (1, 8, 16, 32, 64):
    for m in range(M):
        base = 0.2 + 0.1 * m if m != R else 1.0
        rows.append(dict(variant="trt_fp16", batch=B, model=names[m], ms_per_image=base / (1 + 0.3 * np.log2(B)), energy_mj_per_image=base * 20 / (1 + 0.2 * np.log2(B))))
json.dump(dict(rows=rows), open(d / "costs.json", "w"))
np.savez(d / "feats.npz", labels=labels, role=role, f_r8=feat, f_alt=np.c_[feat, rng.standard_normal((n, 8))].astype(np.float32), ratio_alt=np.float64(0.3))
ci.main(["all", "--bank", str(d / "bank.npz"), "--costs", str(d / "costs.json"), "--feats", str(d / "feats.npz"), "--out", str(d / "out"),
         "--ks", "6", "--hier-ks", "3", "--deep-ks", "6", "--balance", "0", "0.5", "--inits", "kmeans-init", "--kselect-ks", "4", "6", "8", "--batch-ks", "6", "--batch-sizes", "8", "32", "--waits", "64"])

ci.main(["ens", "--bank", str(d / "bank.npz"), "--costs", str(d / "costs.json"), "--feats", str(d / "feats.npz"), "--out", str(d / "out_ens"),
         "--use", "r8", "--deep-ks", "6", "--seeds", "1", "2", "--ens-balance", "0.1", "0.5"])
assert (d / "out_ens" / "members.npz").exists()
ci.main(["tree", "--bank", str(d / "bank.npz"), "--costs", str(d / "costs.json"), "--feats", str(d / "feats.npz"), "--out", str(d / "out_tree"),
         "--use", "r8", "--seeds", "1", "2", "--tree-nd", "6", "--min-leaf", "60"])
# follow-up stage on synthetic "test" (dev rows reused only to exercise the code path)
import zipfile, io
zf = zipfile.ZipFile(d / "test.zip", "w")
for m in range(M):
    b = io.BytesIO(); np.savez(b, arch=names[m], pred=logits[m].argmax(1), labels=labels); zf.writestr(f"m{m:02d}.npz", b.getvalue())
zf.close()
np.savez(d / "feats_test.npz", f_r8=feat, labels=labels)
ci.main(["ens", "--bank", str(d / "bank.npz"), "--costs", str(d / "costs.json"), "--feats", str(d / "feats.npz"), "--out", str(d / "out_ens2"),
         "--use", "r8", "--deep-ks", "6", "--seeds", "1", "2", "--ens-balance", "0.1"])
ci.main(["followup", "--bank", str(d / "bank.npz"), "--costs", str(d / "costs.json"), "--out", str(d / "out_follow"), "--members", str(d / "out_ens2" / "members.npz"),
         "--lock-json", str(d / "out_ens2" / "results.json"), "--test-feats", str(d / "feats_test.npz"), "--test-zip", str(d / "test.zip"),
         "--deep-ks", "6", "--seeds", "1", "2", "--follow-bal", "0.1"])
