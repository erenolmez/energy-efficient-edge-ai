#!/bin/bash
# One pruning level of one 128px bank classifier. Submit with --export=ALL,ARCH=<arch>,LEVEL=<10|20|30>,RUN=<dir>
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
: "${ARCH:?}" "${LEVEL:?}" "${RUN:?}"
SCRATCH_FLASH="${SCRATCH_FLASH:-/mnt/beegfs/eolmez}"
REPO="${REPO:-$SCRATCH_FLASH/energy-efficient-edge-ai}"
cd "$REPO"
source hpc/prune_quant_imagenet128_env.sh
hostname; nvidia-smi --query-gpu=name,uuid --format=csv
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
srun --ntasks=1 "$HPC_PYTHON" -c 'import torch; assert torch.cuda.is_available(); print("cuda ok", torch.ones(16, device="cuda").sum().item())'
exec srun --ntasks=1 "$HPC_PYTHON" hpc/prune_imagenet128.py \
    "$SCRATCH_FLASH/clean_classifier_study" "$SCRATCH_FLASH/datasets/cifar100" "$RUN" "$ARCH" "$LEVEL" \
    --workers $(( ${SLURM_CPUS_PER_TASK:-8} - 2 ))
