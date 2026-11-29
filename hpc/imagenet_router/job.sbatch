#!/bin/bash
# Generic job wrapper for the ImageNet router study. Usage (from the login shell):
#   sbatch [slurm options] hpc/imagenet_router/job.sbatch <imagenet_collect.py|imagenet_router.py> <subcommand> [args]
# Slurm options (partition, gres, time, output) are given on the sbatch command line.
set -euo pipefail
: "${SCRATCH_FLASH:?Set SCRATCH_FLASH to the scratch root}"
HPC_PYTHON="${HPC_PYTHON:-${SCRATCH_FLASH}/envs/edge-ai/bin/python}"
CODE="${IMAGENET_ROUTER_CODE:-${SCRATCH_FLASH}/eeai-imagenet-router}"
cd "$CODE"
export TORCH_HOME="${TORCH_HOME:-${SCRATCH_FLASH}/cache/torch}"
export PYTHONPATH="${CODE}:${SCRATCH_FLASH}/envs/trt-overlay:${SCRATCH_FLASH}/cache/pyarrow-overlay${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" PYTHONUNBUFFERED=1
echo "host=$(hostname) job=${SLURM_JOB_ID:-} code=$CODE commit=$(git rev-parse --short HEAD 2>/dev/null || echo none)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,uuid,memory.total,power.limit --format=csv || true
script="$1"; shift
exec srun --ntasks=1 "$HPC_PYTHON" -u "hpc/imagenet_router/${script}" "$@"
