#!/bin/bash
#SBATCH --job-name=cx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=12:00:00
# Complementary-experts study (hpc/cx_*.py). One step per job:
#   sbatch ... hpc/cx.sbatch dump                     bank logits + MNv3-L features (dev/cal and test, separate files) + groups.json
#   sbatch ... hpc/cx.sbatch groups                   class groups for design 2 (dev only; CPU is enough)
#   sbatch ... hpc/cx.sbatch train moe|groups|dense   shared-trunk system, then its dev/cal/test outputs
#   sbatch ... hpc/cx.sbatch path [system]            A40 trunk/branch execution-path timing (gpu_a40)
#   sbatch ... hpc/cx.sbatch calibrate [bankonly]     fit on dev, lock on cal; bankonly = fusion/featroute only, in cx_v1/bank_only
#   sbatch ... hpc/cx.sbatch heldout [bankonly]       test 10k once against that lock
# Partition, GPU or CPU are chosen on the sbatch command line. Finished steps are skipped.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through the scheduler}"
STEP="${1:?step}"
SCRATCH_FLASH="${SCRATCH_FLASH:-/mnt/beegfs/eolmez}"
BASE="${STUDY_BASE:-${SCRATCH_FLASH}/clean_classifier_study}"
DATA="${CIFAR_DATA:-${SCRATCH_FLASH}/datasets/cifar100}"
STAGE_A="${STAGE_A:-${BASE}/a40_engines_v1}"
OUT="${CX_OUT:-${BASE}/cx_v1}"
REPO="${REPO:?set REPO to the worktree}"
cd "$REPO"
source hpc/a40_engines_env.sh > /dev/null
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
hostname; date -u; git rev-parse HEAD
if [[ "$STEP" == dump || "$STEP" == train ]]; then
  nvidia-smi --query-gpu=name --format=csv,noheader
  "$HPC_PYTHON" -c "import torch; torch.ones(16, device='cuda').sum().item(); print('GPU', torch.cuda.get_device_name(0))"
fi
mkdir -p "$OUT/systems"
PY=(srun --ntasks=1 "$HPC_PYTHON" -B -m)
case "$STEP" in
  dump)
    if [[ -f "$OUT/dump.json" ]]; then echo "dump done: $OUT"; exit 0; fi
    rm -f "$OUT"/bank_*.npz*
    "${PY[@]}" hpc.cx_dump --base "$BASE" --data "$DATA" --output "$OUT"
    [[ -f "$OUT/groups.json" ]] || "${PY[@]}" hpc.cx_offline --phase groups --bank "$OUT" --output "$OUT" ;;
  groups)
    if [[ -f "$OUT/groups.json" ]]; then echo "groups done"; cat "$OUT/groups.json" | head -c 400; exit 0; fi
    "${PY[@]}" hpc.cx_offline --phase groups --bank "$OUT" --output "$OUT" ;;
  train)
    MODE="${2:?moe|groups|dense}"
    NAME="${MODE}$([[ $MODE == dense ]] && echo 1 || echo 4)-v2-s42"   # v2 recipe (frozen trunk, ImageNet branches)
    SD="$OUT/systems/$NAME"
    EXTRA=(); [[ "$MODE" == groups ]] && EXTRA=(--groups "$OUT/groups.json")
    "${PY[@]}" hpc.cx_train --phase train --mode "$MODE" --base "$BASE" --data "$DATA" --output "$SD" ${EXTRA[@]+"${EXTRA[@]}"}
    if grep -q '"status": "complete"' "$SD/train.json"; then
      "${PY[@]}" hpc.cx_train --phase dump --mode "$MODE" --base "$BASE" --data "$DATA" --output "$SD"
    else
      echo "Training paused (signal or time); resubmit the same command to resume from $SD/latest.pt"
    fi ;;
  path)
    if [[ -f "$OUT/path/path.json" ]]; then echo "path done"; cat "$OUT/path/path.md"; exit 0; fi
    rm -rf "$OUT/path"
    SYSARG=(); [[ -n "${2:-}" ]] && SYSARG=(--system "$OUT/systems/$2")
    "${PY[@]}" hpc.cx_path --base "$BASE" --data "$DATA" --stage-a "$STAGE_A" --output "$OUT/path" ${SYSARG[@]+"${SYSARG[@]}"}
    cat "$OUT/path/path.md" ;;
  calibrate|heldout)
    SYS=(); LOCK="$OUT"
    if [[ "${2:-}" == bankonly ]]; then
      LOCK="$OUT/bank_only"        # early lock: fusion + feature routing only (no trained systems)
    else
      for d in "$OUT"/systems/*/; do [[ -f "$d/system_devcal.npz" ]] && SYS+=(--system "$(basename "$d")=${d%/}"); done
    fi
    echo "lock dir: $LOCK  systems: ${SYS[*]:-none}"
    "${PY[@]}" hpc.cx_offline --phase "$STEP" --bank "$OUT" --stage-a "$STAGE_A" --output "$LOCK" ${SYS[@]+"${SYS[@]}"} ;;
  *) echo "Unknown step $STEP" >&2; exit 1 ;;
esac
date -u
