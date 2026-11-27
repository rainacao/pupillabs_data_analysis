# Project constraints

## Pupil analysis windows (set by the study team, 2026-11-27)

- Baseline: the mean over the **whole 5 s fixation cross** before each task (not only its last seconds).
- Task mean change and peak dilation: ignore the **first 2.5 s** of each chart; use everything from 2.5 s to submit.
- These are the defaults in `scripts/task_pupil_dilation.py` (`BASELINE_LAST_S = None`, `SKIP_CHART_S = 2.5`).
  Everything else (notebooks, `annotation_pupil.py`, `summary_figures.py`) reads them from there; do not hard-code
  other values. See SPEC.md, "Light adaptation".
