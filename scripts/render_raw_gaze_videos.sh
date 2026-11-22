#!/usr/bin/env bash
# Render the raw-gaze video (scripts/raw_gaze_video.py) of the value-identification tasks for each participant.
#
#   scripts/render_raw_gaze_videos.sh p2 p3 p4 p5 p6      # -> recordings/<pid>/videos_raw/
#   TASKS="line/value area/trends" JOBS=3 scripts/render_raw_gaze_videos.sh p4
#
# Default tasks: line/value, area/value, stackarea/value-absolute, stackarea/value-relative. Logs go to
# <out dir>/logs/.
set -uo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
export VIRTUAL_ENV=
out_dir="${OUT_DIR:-videos_raw}"
jobs="${JOBS:-3}"
tasks="${TASKS:-line/value area/value stackarea/value-absolute stackarea/value-relative}"
for pid in "$@"; do
  pdir="recordings/$pid"
  mkdir -p "$pdir/$out_dir/logs"
  printf '%s\n' $tasks | tr '/' ' ' | xargs -P "$jobs" -L 1 sh -c '
    # $0 participant dir, $1 out dir, $2 block, $3 task
    log="$0/$1/logs/$2-$3.log"
    if uv run python scripts/raw_gaze_video.py "$0" "$2" "$3" --out-dir "$1" > "$log" 2>&1; then
      echo "  $0 $2/$3: ok"
    else
      echo "  $0 $2/$3: FAILED, see $log"
    fi' "$pdir" "$out_dir"
done
