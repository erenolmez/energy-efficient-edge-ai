#!/bin/bash
#SBATCH --job-name=a40-routers2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --partition=gpu_a40_ext
#SBATCH --requeue
# Job 5, overnight routers on the A40 (hpc/a40_routers2.py), one phase per job:
#   sbatch ... hpc/a40_routers2.sbatch train      ResNet8x2 router + TinyCNN (ablation) on the 40k classifier_train images (GPU, minutes)
#   sbatch ... hpc/a40_routers2.sbatch calibrate  dev fit + measured cost table + lock on router_calibration 2k
#   sbatch ... hpc/a40_routers2.sbatch heldout    official test set, once, only with the lock
#   sbatch ... hpc/a40_routers2.sbatch family-locks  test follow-up of each family's own lock that the main lock did not select
# Resumable after a node failure (--requeue): a finished phase is skipped, a half-written one restarts.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through the scheduler}"
PHASE="${1:?phase: train | calibrate | heldout | family-locks | tiny-trt | no-r101}"
SCRATCH_FLASH="${SCRATCH_FLASH:-/mnt/beegfs/eolmez}"
STUDY_BASE="${STUDY_BASE:-${SCRATCH_FLASH}/clean_classifier_study}"
CIFAR_DATA="${CIFAR_DATA:-${SCRATCH_FLASH}/datasets/cifar100}"
STAGE_A="${STAGE_A:-${STUDY_BASE}/a40_engines_v1}"
OUT="${ROUTERS2_OUT:-${STUDY_BASE}/a40_routers2_v1}"
REPO="${REPO:-${SCRATCH_FLASH}/energy-efficient-edge-ai}"
cd "$REPO"
source hpc/a40_engines_env.sh > /dev/null
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
hostname; date -u; git rev-parse HEAD; nvidia-smi --query-gpu=name,uuid --format=csv
"$HPC_PYTHON" -c "import torch; assert torch.cuda.is_available(), 'no GPU'; torch.ones(16, device='cuda').sum().item(); print('GPU', torch.cuda.get_device_name(0))"
mkdir -p "$OUT"
COMMON=(--stage-a "$STAGE_A" --base "$STUDY_BASE" --data "$CIFAR_DATA" --output "$OUT")
case "$PHASE" in
  train)
    if [[ -f "$OUT/router/router.json" ]]; then echo "router already trained: $OUT/router"; exit 0; fi
    rm -rf "$OUT/router"
    srun --ntasks=1 "$HPC_PYTHON" -m hpc.a40_routers2 --phase train "${COMMON[@]}" ;;
  calibrate)
    if [[ -f "$OUT/calibration/lock.json" ]]; then echo "calibration already locked: $OUT/calibration"; exit 0; fi
    rm -rf "$OUT/calibration"
    srun --ntasks=1 "$HPC_PYTHON" -m hpc.a40_routers2 --phase calibrate "${COMMON[@]}" --repeats 1 ;;
  heldout)
    test -f "$OUT/calibration/lock.json" || { echo "No calibration lock; run calibrate first" >&2; exit 1; }
    if [[ -f "$OUT/heldout/routers2_heldout.json" ]]; then echo "held-out already done: $OUT/heldout"; exit 0; fi
    rm -rf "$OUT/heldout"
    srun --ntasks=1 "$HPC_PYTHON" -m hpc.a40_routers2 --phase heldout "${COMMON[@]}" --repeats 3 ;;
  family-locks)
    test -f "$OUT/heldout/routers2_heldout.json" || { echo "Run heldout first" >&2; exit 1; }
    if [[ -f "$OUT/heldout_family_locks/routers2_family-locks.json" ]]; then echo "family locks already done"; exit 0; fi
    rm -rf "$OUT/heldout_family_locks"
    srun --ntasks=1 "$HPC_PYTHON" -m hpc.a40_routers2 --phase family-locks "${COMMON[@]}" --repeats 3 ;;
  tiny-trt)
    test -f "$OUT/heldout_family_locks/routers2_family-locks.json" || { echo "Run family-locks first" >&2; exit 1; }
    if [[ -f "$OUT/heldout_tiny_trt/routers2_tiny-trt.json" ]]; then echo "tiny-trt already done"; exit 0; fi
    rm -rf "$OUT/heldout_tiny_trt"
    srun --ntasks=1 "$HPC_PYTHON" -m hpc.a40_routers2 --phase tiny-trt "${COMMON[@]}" --repeats 3 ;;
  no-r101)
    test -f "$OUT/calibration/lock.json" || { echo "No calibration lock; run calibrate first" >&2; exit 1; }
    if [[ -f "$OUT/heldout_no_r101/routers2_no-r101.json" ]]; then echo "no-r101 already done"; exit 0; fi
    rm -rf "$OUT/heldout_no_r101"
    srun --ntasks=1 "$HPC_PYTHON" -m hpc.a40_routers2 --phase no-r101 "${COMMON[@]}" --repeats 3 ;;
  *) echo "Unknown phase $PHASE" >&2; exit 1 ;;
esac
date -u
