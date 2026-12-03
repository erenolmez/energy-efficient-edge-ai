#!/bin/bash
# FP32 + static INT8 (ONNX Runtime CPU) predictions for the 128px bank and its pruned variants. CPU job.
# Submit with --export=ALL,RUN=<pruning run dir>  (optional: EXTRA="--include-test")
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${RUN:?}"
SCRATCH_FLASH="${SCRATCH_FLASH:-/mnt/beegfs/eolmez}"
REPO="${REPO:-$SCRATCH_FLASH/energy-efficient-edge-ai}"
cd "$REPO"
source hpc/prune_quant_imagenet128_env.sh
hostname
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
exec srun --ntasks=1 "$HPC_PYTHON" hpc/quantize_imagenet128.py \
    "$SCRATCH_FLASH/clean_classifier_study" "$SCRATCH_FLASH/datasets/cifar100" "$RUN" "$RUN/quant" ${EXTRA:-}
