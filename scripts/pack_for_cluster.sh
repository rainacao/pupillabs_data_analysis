#!/usr/bin/env bash
# Pack what scripts/screen_mapping.py needs to run on a Slurm cluster into one tar, keeping the repo layout.
#
#   scripts/pack_for_cluster.sh p2 p3 p4                 # -> cluster_bundle.tar in the repo root
#   scripts/pack_for_cluster.sh -o /tmp/b.tar p2         # choose the output file
#   scripts/pack_for_cluster.sh -n p2 p3 p4              # dry run: list the files and sizes only
#
# Then:
#   scp cluster_bundle.tar user@server:~/
#   ssh user@server 'mkdir -p pupillabs && tar -xf cluster_bundle.tar -C pupillabs'
#   ssh user@server 'cd pupillabs && uv sync && sbatch --array=2-4 slurm/screen_mapping.sbatch'
#
# The bundle holds:
# - the code: every git-tracked file under pupil_analysis/, scripts/, slurm/, plus pyproject.toml, uv.lock and
#   SPEC.md, taken from the working tree (uncommitted edits to tracked files are included; untracked files are not)
# - per participant, recordings/<pid>/:
#     <pid>_screen.mov, <pid>_event_timeline.csv, <pid>_sync_check.csv          (required)
#     <pid>_tags_opencv.csv                                                       (optional: tag cross-check)
#   and in the Pupil recording folder <NNN>/ (the one with info.player.json):
#     info.player.json, world.mp4, world_timestamps.npy, world_lookup.npy, world.intrinsics,
#     gaze.pldata, gaze_timestamps.npy, notify.pldata                             (required)
#     exports/*/surfaces/marker_detections.csv                                    (optional: tag cross-check)
# Not included: eye videos, pupil data, other exports, analysis outputs. Videos are already compressed, so the
# tar is not gzipped.
set -euo pipefail

out="cluster_bundle.tar"
dry=0
while getopts "o:n" opt; do
  case $opt in
    o) out="$OPTARG" ;;
    n) dry=1 ;;
    *) echo "usage: $0 [-n] [-o out.tar] pid [pid ...]" >&2; exit 2 ;;
  esac
done
shift $((OPTIND - 1))
[ $# -ge 1 ] || { echo "usage: $0 [-n] [-o out.tar] pid [pid ...]" >&2; exit 2; }

root="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$root"

list="$(mktemp)"
trap 'rm -f "$list"' EXIT
missing=0

# code (tracked files only, as they are in the working tree)
git ls-files pupil_analysis scripts slurm pyproject.toml uv.lock SPEC.md >> "$list"

for pid in "$@"; do
  pdir="recordings/$pid"
  info=$(ls "$pdir"/*/info.player.json 2>/dev/null | head -n 1 || true)
  if [ -z "$info" ]; then
    echo "error: no Pupil recording (*/info.player.json) in $pdir" >&2
    missing=1
    continue
  fi
  rec="$(dirname "$info")"
  for f in "$pdir/${pid}_screen.mov" "$pdir/${pid}_event_timeline.csv" "$pdir/${pid}_sync_check.csv" \
           "$rec/info.player.json" "$rec/world.mp4" "$rec/world_timestamps.npy" "$rec/world_lookup.npy" \
           "$rec/world.intrinsics" "$rec/gaze.pldata" "$rec/gaze_timestamps.npy" "$rec/notify.pldata"; do
    if [ -f "$f" ]; then echo "$f" >> "$list"; else echo "error: missing $f" >&2; missing=1; fi
  done
  [ -f "$pdir/${pid}_tags_opencv.csv" ] && echo "$pdir/${pid}_tags_opencv.csv" >> "$list"
  for f in "$rec"/exports/*/surfaces/marker_detections.csv; do
    [ -f "$f" ] && echo "$f" >> "$list"
  done
done
[ "$missing" -eq 0 ] || { echo "not packing: required files are missing (see above)" >&2; exit 1; }

total=$(tr '\n' '\0' < "$list" | xargs -0 du -k | awk '{s += $1} END {printf "%.2f", s / 1048576}')
if [ "$dry" -eq 1 ]; then
  tr '\n' '\0' < "$list" | xargs -0 du -h
  echo "$(wc -l < "$list" | tr -d ' ') files, ${total} GB (dry run, nothing written)"
  exit 0
fi

tar -cf "$out" -T "$list"
echo "wrote $out: $(wc -l < "$list" | tr -d ' ') files, ${total} GB"
echo "next: scp $out user@server:~/ && ssh user@server 'mkdir -p pupillabs && tar -xf $(basename "$out") -C pupillabs'"
