#!/bin/bash
# Login-node import check for the ImageNet router study (no GPU, no data). Run: bash hpc/imagenet_router/check_env.sh
: "${SCRATCH_FLASH:?Set SCRATCH_FLASH to the scratch root}"
HPC_PYTHON="${HPC_PYTHON:-${SCRATCH_FLASH}/envs/edge-ai/bin/python}"
CODE="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="${CODE}:${SCRATCH_FLASH}/envs/trt-overlay:${SCRATCH_FLASH}/cache/pyarrow-overlay"
cd "$CODE" && "$HPC_PYTHON" -B - <<'PY'
import importlib
for m in ["numpy", "torch", "torchvision", "PIL", "pynvml", "pyarrow"]:
    try:
        mod = importlib.import_module(m); print("ok ", m, getattr(mod, "__version__", ""))
    except Exception as e:
        print("BAD", m, repr(e))
import sys; sys.path.insert(0, "hpc/imagenet_router")
import imagenet_collect, imagenet_router, routers, torchvision
for n, w in imagenet_collect.WEIGHTS.items():
    print("weights", n, torchvision.models.get_weight(w))
for a in routers.ROUTER_ARCHS:
    net = routers.build_router(a, 8); print("router", a, net.input_size, sum(p.numel() for p in net.parameters()))
print("plans", {k: len(v) for k, v in imagenet_router.PLANS.items()})
PY
