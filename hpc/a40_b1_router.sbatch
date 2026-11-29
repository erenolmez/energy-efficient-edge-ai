#!/bin/bash
#SBATCH --job-name=a40-b1-router
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --partition=gpu_a40_ext
#SBATCH --requeue
# Job 3, per-request 8-way router (wide32+rank, raw, margin 0) on the A40, one phase per job:
#   sbatch ... hpc/a40_b1_router.sbatch train      cross-fit + deploy retrain of rank-wide32 on the GPU
#   sbatch ... hpc/a40_b1_router.sbatch calibrate  5k pool: OOF accuracy, A40 serving timing, lock.json
#   sbatch ... hpc/a40_b1_router.sbatch heldout    official test set, once, only with the lock
# Resumable after a node failure (--requeue): a finished phase is skipped, a half-written one restarts.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through the scheduler}"
PHASE="${1:?phase: train | calibrate | heldout}"
SCRATCH_FLASH="${SCRATCH_FLASH:-/mnt/beegfs/eolmez}"
STUDY_BASE="${STUDY_BASE:-${SCRATCH_FLASH}/clean_classifier_study}"
CIFAR_DATA="${CIFAR_DATA:-${SCRATCH_FLASH}/datasets/cifar100}"
SCREEN="${SCREEN:-${STUDY_BASE}/router_arch_screen_v1}"
STAGE_A="${STAGE_A:-${STUDY_BASE}/a40_engines_v1}"
OUT="${B1_OUT:-${STUDY_BASE}/a40_b1_router_v1}"
REPO="${REPO:-${SCRATCH_FLASH}/energy-efficient-edge-ai}"
cd "$REPO"
source hpc/a40_engines_env.sh > /dev/null   # overlays + import preflight; edge-ai env untouched
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
hostname; date -u; git rev-parse HEAD; nvidia-smi --query-gpu=name,uuid --format=csv
"$HPC_PYTHON" -c "import torch; assert torch.cuda.is_available(), 'no GPU'; torch.ones(16, device='cuda').sum().item(); print('GPU', torch.cuda.get_device_name(0))"
mkdir -p "$OUT"
COMMON=(--stage-a "$STAGE_A" --crossfit "$OUT/crossfit" --base "$STUDY_BASE" --data "$CIFAR_DATA")
case "$PHASE" in
  train)
    if [[ -f "$OUT/crossfit/crossfit.json" ]]; then echo "train already done: $OUT/crossfit"; exit 0; fi
    rm -rf "$OUT/crossfit"   # half-written by a failed node
    srun --ntasks=1 "$HPC_PYTHON" -m hpc.a40_crossfit --phase train --nets rank-wide32 --base "$STUDY_BASE" \
        --data "$CIFAR_DATA" --screen "$SCREEN" --stage-a "$STAGE_A" --output "$OUT/crossfit" ;;
  calibrate)
    if [[ -f "$OUT/calibration/lock.json" ]]; then echo "calibration already locked: $OUT/calibration"; exit 0; fi
    rm -rf "$OUT/calibration"
    srun --ntasks=1 "$HPC_PYTHON" -m hpc.a40_serving --phase calibrate "${COMMON[@]}" --output "$OUT/calibration" ;;
  heldout)
    test -f "$OUT/calibration/lock.json" || { echo "No calibration lock; run calibrate first" >&2; exit 1; }
    if [[ -f "$OUT/heldout/serving_heldout.json" ]]; then echo "held-out already done: $OUT/heldout"; exit 0; fi
    rm -rf "$OUT/heldout"
    srun --ntasks=1 "$HPC_PYTHON" -m hpc.a40_serving --phase heldout "${COMMON[@]}" \
        --lock "$OUT/calibration/lock.json" --output "$OUT/heldout" ;;
  *) echo "Unknown phase $PHASE" >&2; exit 1 ;;
esac
date -u
