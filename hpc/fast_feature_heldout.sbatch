#!/bin/bash
#SBATCH --job-name=fast-feature-heldout
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --partition=gpu_a40
#SBATCH --exclude=compute-5-11,compute-7-13
# Held-out test (official CIFAR-100 test, read once) of the compact-logistic feature router on the A40.
# The router and its lam table are locked from the 5k-pool policies before the test file is read.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through the scheduler}"
SCRATCH_FLASH="${SCRATCH_FLASH:-/mnt/beegfs/eolmez}"
HPC_PYTHON="${HPC_PYTHON:-${SCRATCH_FLASH}/envs/edge-ai/bin/python}"
STUDY_BASE="${STUDY_BASE:-${SCRATCH_FLASH}/clean_classifier_study}"
CIFAR_DATA="${CIFAR_DATA:-${SCRATCH_FLASH}/datasets/cifar100}"
SCREEN="${SCREEN:-${STUDY_BASE}/router_arch_screen_v1}"
STAGE_A="${STAGE_A:-${STUDY_BASE}/a40_engines_v1}"
FAST="${FAST:-${STUDY_BASE}/fast_feature_routers_v1}"
OUT="${HELDOUT_OUT:-${FAST}/heldout_compact_logistic}"
FEATURE_DEPS="${FEATURE_DEPS:-${SCRATCH_FLASH}/envs/feature-overlay}"
TRT_OVERLAY="${TRT_OVERLAY:-${SCRATCH_FLASH}/envs/trt-overlay}"
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
test -f hpc/fast_feature_heldout.py && test -x "$HPC_PYTHON"
test ! -e "$OUT" || { echo "$OUT exists: the held-out run is done once" >&2; exit 1; }
for f in "$FAST/policy_pool5k/policy.json" "$FAST/policy_pool5k_coherent4/policy.json" \
         "$FAST/scores/feat-compact-logistic-4k.npz" "$STAGE_A/engines.json" "$CIFAR_DATA/cifar-100-python/test"; do
    test -f "$f" || { echo "Missing $f" >&2; exit 1; }
done
export PYTHONPATH="${FEATURE_DEPS}:${TRT_OVERLAY}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
"$HPC_PYTHON" -c "import torch, sklearn, scipy, tensorrt, pynvml, hpc.fast_feature_heldout; print('torch', torch.__version__, 'trt', tensorrt.__version__, 'cuda', torch.ones(16, device='cuda').sum().item())"
hostname; date -u; nvidia-smi --query-gpu=index,name,uuid --format=csv; git rev-parse HEAD
srun --ntasks=1 "$HPC_PYTHON" -m hpc.fast_feature_heldout --base "$STUDY_BASE" --evidence "$SCREEN/evidence" \
    --data "$CIFAR_DATA" --stage-a "$STAGE_A" --policy "$FAST/policy_pool5k/policy.json" \
    --policy-coherent "$FAST/policy_pool5k_coherent4/policy.json" \
    --scores "$FAST/scores/feat-compact-logistic-4k.npz" --output "$OUT"
date -u
