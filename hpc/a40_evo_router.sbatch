#!/bin/bash
#SBATCH --job-name=a40-evo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a40_ext
#SBATCH --exclude=compute-5-11,compute-7-13
#SBATCH --requeue
# Evolved batch router (hpc/a40_evo_router.py), one phase per job:
#   sbatch ... hpc/a40_evo_router.sbatch calibrate   feature engine, A40 cost table, evolution on development, lock on calibration 2k
#   sbatch ... hpc/a40_evo_router.sbatch heldout     official test 10k, once, with the lock
# EVO_OUT picks the run folder; EVO_EXTRA adds calibrate options (v2: --families evo-cmaes,evo-cmaes-2m --lock-rule ci).
# Reuses job 5's ResNet8x2 checkpoint (a40_routers2_v1/router) and stage A's eight engines; trains nothing on the GPU
# except the evolution itself. A finished phase is skipped; a half-written one restarts after a requeue.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through the scheduler}"
PHASE="${1:?phase: calibrate | heldout}"
SCRATCH_FLASH="${SCRATCH_FLASH:-/mnt/beegfs/eolmez}"
STUDY_BASE="${STUDY_BASE:-${SCRATCH_FLASH}/clean_classifier_study}"
CIFAR_DATA="${CIFAR_DATA:-${SCRATCH_FLASH}/datasets/cifar100}"
STAGE_A="${STAGE_A:-${STUDY_BASE}/a40_engines_v1}"
ROUTERS2="${ROUTERS2_OUT:-${STUDY_BASE}/a40_routers2_v1}"
OUT="${EVO_OUT:-${STUDY_BASE}/a40_evo_router_v1}"
REPO="${REPO:-${SCRATCH_FLASH}/energy-efficient-edge-ai}"
cd "$REPO"
source hpc/a40_engines_env.sh > /dev/null
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
hostname; date -u; git rev-parse HEAD; nvidia-smi --query-gpu=name,uuid --format=csv
"$HPC_PYTHON" -c "import torch; assert torch.cuda.is_available(), 'no GPU'; torch.ones(16, device='cuda').sum().item(); print('GPU', torch.cuda.get_device_name(0))"
mkdir -p "$OUT"
COMMON=(--stage-a "$STAGE_A" --routers2 "$ROUTERS2" --base "$STUDY_BASE" --data "$CIFAR_DATA" --output "$OUT")
case "$PHASE" in
  calibrate)
    if [[ -f "$OUT/calibrate/lock.json" ]]; then echo "already locked: $OUT/calibrate"; exit 0; fi
    rm -rf "$OUT/calibrate"
    srun --ntasks=1 "$HPC_PYTHON" -m hpc.a40_evo_router --phase calibrate "${COMMON[@]}" ${EVO_EXTRA:-} ;;
  heldout)
    test -f "$OUT/calibrate/lock.json" || { echo "No calibration lock; run calibrate first" >&2; exit 1; }
    if [[ -f "$OUT/heldout/evo_heldout.json" ]]; then echo "held-out already done: $OUT/heldout"; exit 0; fi
    rm -rf "$OUT/heldout"
    srun --ntasks=1 "$HPC_PYTHON" -m hpc.a40_evo_router --phase heldout "${COMMON[@]}" --repeats 3 ;;
  *) echo "Unknown phase $PHASE" >&2; exit 1 ;;
esac
date -u
