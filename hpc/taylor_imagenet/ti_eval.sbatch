#!/bin/bash
# Stage 3 wrapper: runs the 10-fold premodel evaluation twice (A40 cost table, 4-thread CPU cost table). Usage: sbatch ... ti_eval.sbatch <RUN dir>
set -euo pipefail
RUN="$1"; : "${SCRATCH_FLASH:?}"
HPC_PYTHON="${HPC_PYTHON:-${SCRATCH_FLASH}/envs/edge-ai/bin/python}"; CODE="${TI_CODE:-${SCRATCH_FLASH}/eeai-taylor-imagenet}"
DEPS=$(ls -d "${SCRATCH_FLASH}"/cache/imgcmp-deps.* 2>/dev/null | head -1 || true)
cd "$CODE"; export PYTHONPATH="${CODE}/hpc/taylor_imagenet:${DEPS}:${SCRATCH_FLASH}/cache/scipy-overlay${PYTHONPATH:+:${PYTHONPATH}}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
FMS=$("$HPC_PYTHON" -c "import json;print(json.load(open('$RUN/features_time.json'))['feature_ms'])")
echo "feature_ms=$FMS"
for T in a40 cpu4; do
  COSTS=$RUN/costs_$T.json; [ "$T" = a40 ] && COSTS=$RUN/costs_a40.json
  "$HPC_PYTHON" -u hpc/taylor_imagenet/ti_premodel.py --manifest "$RUN/manifest.csv" --preds "$RUN/preds" --features "$RUN/features/features29.npy" \
    --costs "$COSTS" --feature-ms "$FMS" --out "$RUN/premodel_$T"
done
echo "done: $RUN/premodel_a40/SUMMARY.md and $RUN/premodel_cpu4/SUMMARY.md"
