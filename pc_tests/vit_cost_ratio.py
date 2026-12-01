"""MobileViT-S cost estimate for the PC cost table: time MobileViT-S (timm mobilevit_s, 100 classes, 128px input) and
ResNet101 (torchvision, 100 classes, 128px) the same way on the RTX 2060 (FP16 autocast, inference mode, one call in
flight, CUDA-synchronised wall clock, median over repeated calls) at sub-batch sizes 1..128. The ratio t_vit(n)/t_r101(n)
scales the measured ResNet101 entries of the strengths_v1 cost table (fixed and sub-call, latency and energy).
Weights do not matter for timing, so random weights are used. Output: <out>/vit_cost_ratio.json"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch, timm, torchvision

out = Path(sys.argv[1])
torch.backends.cudnn.benchmark = False
nets = {"mobilevit_s": timm.create_model("mobilevit_s", pretrained=False, num_classes=100),
        "resnet101": torchvision.models.resnet101(num_classes=100)}
nets = {k: v.cuda().eval() for k, v in nets.items()}
sizes = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128]
res = {k: {} for k in nets}
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
    for n in sizes:
        x = torch.randn(n, 3, 128, 128, device="cuda")
        for k, m in nets.items():
            for _ in range(5):
                m(x)
            torch.cuda.synchronize()
            ts = []
            t_end = time.perf_counter() + 0.6
            while time.perf_counter() < t_end or len(ts) < 10:
                t0 = time.perf_counter(); m(x); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
            res[k][n] = 1000 * float(np.median(ts))
        print(n, {k: round(res[k][n], 2) for k in nets}, flush=True)
ratio = {n: res["mobilevit_s"][n] / res["resnet101"][n] for n in sizes}
full = {n: float(np.interp(n, sizes, [ratio[s] for s in sizes])) for n in range(1, 129)}
out.mkdir(parents=True, exist_ok=True)
(out / "vit_cost_ratio.json").write_text(json.dumps(dict(note=__doc__, gpu=torch.cuda.get_device_name(), ms=res,
                                                         ratio_measured=ratio, ratio_interp=full), indent=1))
