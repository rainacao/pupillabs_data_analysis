#!/usr/bin/env bash
# Run step 4 (scripts/screen_mapping.py, chart slides only) for several participants, one after another.
#
#   scripts/run_screen_mapping_all.sh p2 p3 p4 p5 p6        # logs to recordings/<pid>/<pid>_screen_mapping.log
#   WORKERS=8 scripts/run_screen_mapping_all.sh p5
#
# Each participant's run is independent: a failure is reported and the next one starts.
set -uo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
export VIRTUAL_ENV=
workers="${WORKERS:-12}"
for pid in "$@"; do
  log="recordings/$pid/${pid}_screen_mapping.log"
  echo "$(date '+%F %T') $pid start ($workers workers) -> $log"
  if uv run python scripts/screen_mapping.py "recordings/$pid" --workers "$workers" > "$log" 2>&1; then
    echo "$(date '+%F %T') $pid done"
  else
    echo "$(date '+%F %T') $pid FAILED (exit $?), see $log"
  fi
done
