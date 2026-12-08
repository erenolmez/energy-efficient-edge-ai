#!/bin/bash
# Wrapper for the Taylor ImageNet replication. Usage: sbatch [slurm options] hpc/taylor_imagenet/ti_job.sbatch <script.py> [args]
set -euo pipefail
: "${SCRATCH_FLASH:?Set SCRATCH_FLASH}"
HPC_PYTHON="${HPC_PYTHON:-${SCRATCH_FLASH}/envs/edge-ai/bin/python}"
CODE="${TI_CODE:-${SCRATCH_FLASH}/eeai-taylor-imagenet}"
DEPS=$(ls -d "${SCRATCH_FLASH}"/cache/imgcmp-deps.* 2>/dev/null | head -1 || true)
cd "$CODE"
export TORCH_HOME="${SCRATCH_FLASH}/cache/torch" HF_HOME="${SCRATCH_FLASH}/cache/hf"
export PYTHONPATH="${CODE}/hpc/taylor_imagenet:${DEPS}:${SCRATCH_FLASH}/cache/scipy-overlay:${SCRATCH_FLASH}/envs/trt-overlay${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" PYTHONUNBUFFERED=1
echo "host=$(hostname) job=${SLURM_JOB_ID:-} commit=$(git rev-parse --short HEAD)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv || true
script="$1"; shift
exec srun --ntasks=1 "$HPC_PYTHON" -u "hpc/taylor_imagenet/${script}" "$@"
