#!/usr/bin/env bash
# Render the raw-gaze video (scripts/raw_gaze_video.py) of the value-identification tasks for each participant.
#
#   scripts/render_raw_gaze_videos.sh p2 p3 p4 p5 p6      # -> recordings/<pid>/videos_raw/
#   TASKS="line/value area/trends" JOBS=3 scripts/render_raw_gaze_videos.sh p4
#   CORRECTED=1 scripts/render_raw_gaze_videos.sh p2 p3 p4 p5 p6   # with the gaze corrections -> videos_corrected/
#   NEXT=1 TASKS="line/value stackarea/value-absolute" scripts/render_raw_gaze_videos.sh p2 p3 p4 p5 p6
#                                     # Next-button offset on the raw gaze -> videos_next_corrected/
#   EYES=auto scripts/render_raw_gaze_videos.sh p2   # good eye(s) only, smoothed -> videos_eye_smoothed/
#   CLEANED=1 scripts/render_raw_gaze_videos.sh p4   # scripts/choose_gaze.py's choice -> videos_cleaned/
#   CLEANED=next PRE_CHART_S=1 ...                   # fitted to the Next presses, start 1 s before the chart
#
# Default tasks: line/value, area/value, stackarea/value-absolute, stackarea/value-relative. Logs go to
# <out dir>/logs/.
set -uo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
export VIRTUAL_ENV=
flag=""; default_dir=videos_raw
if [ -n "${CORRECTED:-}" ]; then flag="--corrected"; default_dir=videos_corrected; fi
if [ -n "${NEXT:-}" ]; then flag="--next-correction"; default_dir=videos_next_corrected; fi
if [ -n "${EYES:-}" ]; then flag="--eyes $EYES"; default_dir=videos_eye_smoothed; fi
if [ -n "${CLEANED:-}" ]; then flag="--auto-gaze"; default_dir=videos_cleaned; fi
if [ "${CLEANED:-}" = "next" ]; then flag="--auto-gaze --choice next"; default_dir=videos_cleaned_next; fi
if [ -n "${NEXT_ALIGN:-}" ]; then flag="--next-align"; default_dir=videos_next_aligned; fi
if [ -n "${PRE_CHART_S:-}" ]; then flag="$flag --pre-chart-s $PRE_CHART_S"; fi
out_dir="${OUT_DIR:-$default_dir}"
jobs="${JOBS:-3}"
tasks="${TASKS:-line/value area/value stackarea/value-absolute stackarea/value-relative}"
for pid in "$@"; do
  pdir="recordings/$pid"
  mkdir -p "$pdir/$out_dir/logs"
  printf '%s\n' $tasks | tr '/' ' ' | xargs -P "$jobs" -L 1 sh -c '
    # $0 participant dir, $1 out dir, $2 extra flag, $3 block, $4 task
    log="$0/$1/logs/$3-$4.log"
    if uv run python scripts/raw_gaze_video.py "$0" "$3" "$4" --out-dir "$1" $2 > "$log" 2>&1; then
      echo "  $0 $3/$4: ok"
    else
      echo "  $0 $3/$4: FAILED, see $log"
    fi' "$pdir" "$out_dir" "$flag"
done
