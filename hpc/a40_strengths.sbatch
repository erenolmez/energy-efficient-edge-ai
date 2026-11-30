#!/bin/bash
#SBATCH --job-name=a40-strengths
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --partition=gpu_a40_ext
# Strengths router on the A40 (hpc/a40_strengths.py), one phase per job:
#   sbatch ... hpc/a40_strengths.sbatch calibrate   dev/cal passes, complementarity, A40 cost table, heads, router engines, lock
#   sbatch ... hpc/a40_strengths.sbatch heldout     official test 10k (follow-up): complementarity, offline accuracy, timing
# A finished phase is skipped; a half-written one is removed and restarts.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through the scheduler}"
PHASE="${1:?phase: calibrate | heldout}"
SCRATCH_FLASH="${SCRATCH_FLASH:-/mnt/beegfs/eolmez}"
STUDY_BASE="${STUDY_BASE:-${SCRATCH_FLASH}/clean_classifier_study}"
CIFAR_DATA="${CIFAR_DATA:-${SCRATCH_FLASH}/datasets/cifar100}"
STAGE_A="${STAGE_A:-${STUDY_BASE}/a40_engines_v1}"
ROUTER_CK="${ROUTER_CK:-${STUDY_BASE}/a40_routers2_v1/router/resnet8w2-s42.pt}"
OUT="${STRENGTHS_OUT:-${STUDY_BASE}/a40_strengths_v1}"
REPO="${REPO:-${SCRATCH_FLASH}/energy-efficient-edge-ai}"
cd "$REPO"
source hpc/a40_engines_env.sh > /dev/null
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
hostname; date -u; git rev-parse HEAD; nvidia-smi --query-gpu=name,uuid --format=csv
"$HPC_PYTHON" -c "import torch; assert torch.cuda.is_available(), 'no GPU'; torch.ones(16, device='cuda').sum().item(); print('GPU', torch.cuda.get_device_name(0))"
mkdir -p "$OUT"
COMMON=(--stage-a "$STAGE_A" --base "$STUDY_BASE" --data "$CIFAR_DATA" --router "$ROUTER_CK" --output "$OUT")
case "$PHASE" in
  calibrate)
    if [[ -f "$OUT/calibration/lock.json" ]]; then echo "calibration already locked: $OUT/calibration"; exit 0; fi
    rm -rf "$OUT/calibration"
    srun --ntasks=1 "$HPC_PYTHON" -m hpc.a40_strengths --phase calibrate "${COMMON[@]}" ;;
  heldout)
    test -f "$OUT/calibration/lock.json" || { echo "No calibration lock; run calibrate first" >&2; exit 1; }
    if [[ -f "$OUT/heldout/strengths_heldout.json" ]]; then echo "held-out already done: $OUT/heldout"; exit 0; fi
    rm -rf "$OUT/heldout"
    srun --ntasks=1 "$HPC_PYTHON" -m hpc.a40_strengths --phase heldout "${COMMON[@]}" --repeats 3 ;;
  *) echo "Unknown phase $PHASE" >&2; exit 1 ;;
esac
date -u
