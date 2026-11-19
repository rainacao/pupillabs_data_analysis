#!/usr/bin/env bash
# Render the synced video (scripts/sync_video.py) of every chart task for each participant.
#
#   scripts/render_sync_videos.sh p2 p3 p4 p5 p6          # -> recordings/<pid>/videos_aoi/
#   OUT_DIR=videos scripts/render_sync_videos.sh p1
#   JOBS=3 scripts/render_sync_videos.sh p5               # videos rendered in parallel per participant
#
# The tasks are the chart tasks in <pid>_pupil_dilation.csv (block, source_task). The AOI overlays (boxes, gazed
# AOI, AOI band) need <pid>_gaze_screen.csv (step 4) and <pid>_aois.csv (step 3); a video rendered without them
# is reported in the summary. Logs go to <out dir>/logs/.
set -uo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
export VIRTUAL_ENV=
out_dir="${OUT_DIR:-videos_aoi}"
jobs="${JOBS:-3}"
for pid in "$@"; do
  pdir="recordings/$pid"
  mkdir -p "$pdir/$out_dir/logs"
  uv run --quiet python -c "
import pandas as pd
d = pd.read_csv('$pdir/${pid}_pupil_dilation.csv')
for b, t in d[['block', 'source_task']].drop_duplicates().itertuples(index=False):
    print(b, t)
" | xargs -P "$jobs" -L 1 sh -c '
    # $0 participant dir, $1 out dir, $2 block, $3 task
    log="$0/$1/logs/$2-$3.log"
    if uv run python scripts/sync_video.py "$0" "$2" "$3" --out-dir "$1" > "$log" 2>&1; then
      if grep -q "^no AOIs\|^no gaze on the screen" "$log"; then echo "  $0 $2/$3: rendered WITHOUT AOIs"; else echo "  $0 $2/$3: ok"; fi
    else
      echo "  $0 $2/$3: FAILED, see $log"
    fi' "$pdir" "$out_dir"
done
