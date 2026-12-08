#!/bin/bash
#SBATCH --job-name=ensemble_bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --array=0-2%1
#SBATCH --output=ensemble_%A_%a.out
#SBATCH --error=ensemble_%A_%a.err
set -Eeuo pipefail
trap 'echo "ERROR line $LINENO: $BASH_COMMAND" >&2' ERR
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 LC_ALL=C
: "${REPO:?Set REPO to ensemble branch worktree}"
: "${CONTIGS:?Set CONTIGS}"
: "${CLUSTER_DIR:?Set CLUSTER_DIR}"
: "${OUT_DIR:?Set OUT_DIR}"
: "${BINFERNO_ENV:?Set BINFERNO_ENV}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$BINFERNO_ENV"
export PYTHONPATH="$REPO"
cd "$REPO"
methods=(checkm membership membership-galah)
task="$SLURM_ARRAY_TASK_ID"
backend="${methods[$((task%3))]}"
rep="$((task/3+1))"
run="$OUT_DIR/$backend/rep_$rep"
mkdir -p "$(dirname "$run")"
mkdir "$run"
git rev-parse HEAD > "$run/commit.txt"
lscpu > "$run/cpu.txt"
conda list > "$run/packages.txt"
args=(--backend "$backend" --contigs "$CONTIGS" --cluster-dir "$CLUSTER_DIR"
      --output "$run" --threads "$SLURM_CPUS_PER_TASK"
      --minbin-size "${MINBIN_SIZE:-200000}" --threshold "${MEMBERSHIP_THRESHOLD:-0.95}"
      --keep "${KEEP:-2}" --ani "${ANI:-99.9}" --af "${AF:-90}"
      --checkm-db "${CHECKM_DB:-}" --checkm2-db "${CHECKM2_DB:-}"
      --checkm2-executable "${CHECKM2_EXE:-checkm2}" --galah "${GALAH_EXE:-galah}")
if [[ "${PILOT:-0}" == 1 ]]; then
  args+=(--pilot)
fi
if [[ "$backend" == membership-galah ]]; then
  command -v "${GALAH_EXE:-galah}"
  "${GALAH_EXE:-galah}" --version > "$run/galah_version.txt"
fi
if [[ "$backend" != checkm && "${PILOT:-0}" != 1 ]]; then
  : "${CHECKM2_DB:?Set CHECKM2_DB}"
  [[ -f "$CHECKM2_DB" ]] || { echo "Missing CheckM2 database" >&2; exit 1; }
  command -v "${CHECKM2_EXE:-checkm2}"
  timeout 120 "${CHECKM2_EXE:-checkm2}" --version > "$run/checkm2_version.txt" 2>&1
fi
python scripts/benchmark_ensemble.py "${args[@]}" --stage prepare
status=0
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" /usr/bin/time -v -o "$run/resources.txt" \
    python scripts/benchmark_ensemble.py "${args[@]}" --stage run \
    > "$run/stdout.log" 2> "$run/stderr.log" || status=$?
printf '%s\n' "$status" > "$run/exit_status.txt"
du -sk "$run" > "$run/disk_usage_kib.txt"
exit "$status"
