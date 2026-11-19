#!/bin/bash
# Screen mapping (scripts/screen_mapping.py) for one participant per array task.
#
#   sbatch --array=2-4 slurm/screen_mapping.sbatch                     # p2, p3, p4, full sessions
#   sbatch --array=2 --export=ALL,LIMIT_S=60 slurm/screen_mapping.sbatch   # quick test: first 60 s of p2
#
# Run from the unpacked bundle (see scripts/pack_for_cluster.sh) after `uv sync`. Needs ffmpeg on the PATH.
# The time and memory limits below are first guesses, not measurements: check `sacct -j <job> -o
# JobID,Elapsed,MaxRSS` after the test run and adjust.
#SBATCH --job-name=screenmap
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/screenmap_%A_%a.out

set -euo pipefail
module load ffmpeg 2>/dev/null || true
command -v ffmpeg >/dev/null || { echo "ffmpeg not found on PATH" >&2; exit 1; }
cd "${SLURM_SUBMIT_DIR:-.}"

pid="p${SLURM_ARRAY_TASK_ID}"
extra=()
[ -n "${LIMIT_S:-}" ] && extra+=(--limit-s "$LIMIT_S")
echo "$(date) $pid on $(hostname), ${SLURM_CPUS_PER_TASK} CPUs ${extra[*]:-}"
uv run python scripts/screen_mapping.py "recordings/$pid" --workers "${SLURM_CPUS_PER_TASK}" "${extra[@]}"
echo "$(date) done"
