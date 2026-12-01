#!/bin/bash
# Environment for hpc/prune_imagenet128.py and hpc/quantize_imagenet128.py.
# edge-ai Python plus read-only overlays on PYTHONPATH: timm 1.0.28 (imgcmp-deps.*), the TensorRT/ONNX
# overlay (onnx), and ORT_OVERLAY for onnxruntime if the env lacks it. The edge-ai env is never modified.
# Run directly on the login node from the repo root (bash hpc/prune_quant_imagenet128_env.sh) to check imports.
SCRATCH_FLASH="${SCRATCH_FLASH:-/mnt/beegfs/eolmez}"
HPC_PYTHON="${HPC_PYTHON:-${SCRATCH_FLASH}/envs/edge-ai/bin/python}"
TRT_OVERLAY="${TRT_OVERLAY:-${SCRATCH_FLASH}/envs/trt-overlay}"
ORT_OVERLAY="${ORT_OVERLAY:-${SCRATCH_FLASH}/envs/ort-overlay}"
REPO="${REPO:-${SCRATCH_FLASH}/energy-efficient-edge-ai}"
if [[ -z "${IMGCMP_DEPS:-}" ]]; then
    for d in "$SCRATCH_FLASH"/cache/imgcmp-deps.*; do
        if [[ -d "$d/timm" ]]; then IMGCMP_DEPS="$d"; break; fi
    done
fi
export PYTHONPATH="${REPO}:${IMGCMP_DEPS:-}:${TRT_OVERLAY}:${ORT_OVERLAY}"
export SCRATCH_FLASH HPC_PYTHON REPO PYTHONUNBUFFERED=1
echo "PYTHONPATH=$PYTHONPATH"
(cd "$REPO" && "$HPC_PYTHON" -B - <<'PY'
import importlib
bad = []
for m in ("torch", "torchvision", "timm", "torch_pruning", "onnx", "onnxruntime", "onnxruntime.quantization",
          "hpc.imagenet128_bank", "hpc.prune_imagenet128", "hpc.quantize_imagenet128",
          "pc_tests.model_pipeline.experiments.prune_finetune",
          "pc_tests.model_pipeline.experiments.run_precision_experiments"):
    try:
        mod = importlib.import_module(m)
        print(f"ok  {m:58s} {getattr(mod, '__version__', '')}")
    except Exception as exc:
        bad.append(m); print(f"BAD {m}: {exc!r}")
print("FAILED: " + ", ".join(bad) if bad else "All prune/quantize imports OK")
PY
)
