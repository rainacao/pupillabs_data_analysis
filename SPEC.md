# SPEC

Eye-tracking analysis for the VLAT line/area annotation study (reVISit + Pupil Core).

## Data per participant (`recordings/<pid>/`)

- `<NNN>/` — Pupil Core recording (Pupil Capture 3.5.7), with Pupil Player exports in `exports/`.
- `VLAT_*_<participant uuid>.json` — reVISit participant export. Timestamps are unix ms.
- `<pid>_screen.mov` — tablet screen recording (ReplayKit, iPad as a Sidecar display of the Mac).

Study order: introduction, then three chart-type blocks (stackarea, area, line; latin-square order).
Each trial is a 5 s fixation cross followed by a chart with a question and a drawing canvas.
From p2 on, each chart is followed by a NASA-TLX slide (`tlx-<chart>-<task>`), before the next fixation cross.
Each block ends with a `validation-break`, during which Pupil Capture runs a screen-marker validation.

## Processing a new participant

Run the steps in this order. Each step reads the outputs of the earlier ones. Check the listed outputs before going on.

0. **Collect** into `recordings/<pid>/`:
   - the Pupil recording folder;
   - the reVISit JSON export;
   - the screen recording, renamed `<pid>_screen.mov`.

   Open the recording once in Pupil Player, which writes `world_lookup.npy`. Export it with the fixation detector
   and blink detector on; the surface tracker is optional, since it is only needed for the tag cross-check.
1. **Event timeline and sync:** `scripts/event_timeline.py recordings/<pid>`.
   - Check `<pid>_sync_check.csv`: every chart on/off transition should be matched in both videos.
   - Check the measured world-video threshold and the residuals (see Clocks).
2. **Pupil:** `scripts/task_pupil_dilation.py` and `scripts/pupil_quality.py`.
   - If the confidence fractions are low (as on p3), rerun with `--min-confidence` (see below).
3. **AOI boxes:** `scripts/aoi_dwell.py recordings/<pid>`. Look through `<pid>_aois/*.png`.
   This step needs no gaze, and step 4 uses the boxes for its answer-click check.
4. **Gaze on the screen (important):** `scripts/screen_mapping.py recordings/<pid>`.
   - Every gaze-on-screen result depends on this step: the AOI dwell, the screen-panel gaze, and the AOI band in the videos.
   - It registers each world frame of the chart slides to the synced screen-recording frame. No tags are
     needed (see Gaze on the screen recording).
   - Run a short version first with `--limit-s 60`.
   - The full run takes about 30–40 min on 16 CPUs. Run it on Slurm:
     `scripts/pack_for_cluster.sh <pid>` builds the tar, then copy it over, extract it, `uv sync`, and
     `sbatch --array=<n> slurm/screen_mapping.sbatch`.
   - Copy back `<pid>_gaze_screen.csv`, `<pid>_screen_registration_graph.npz`, `<pid>_screen_tracking_graph.npz`,
     `<pid>_screen_mapping.json` and `<pid>_screen_mapping_*.csv`.
   - Check in `<pid>_screen_mapping.json`:
     - the accepted fraction of chart frames;
     - the gaze mapped during charts;
     - check D, how much of the gaze at the answer clicks falls on the chosen option.
5. **AOI dwell:** rerun `scripts/aoi_dwell.py recordings/<pid>`. Now that gaze is mapped, it also writes `<pid>_aoi_dwell.csv`.
6. **Figures and videos:** `scripts/final_charts.py`, then `scripts/render_sync_videos.sh <pid> ...`.
   - It runs `scripts/sync_video.py` for every chart task (13 per participant).
   - It writes to `recordings/<pid>/videos_aoi/`, with per-task logs in `videos_aoi/logs/`.
   - It reports any video rendered without AOI overlays.
   - `scripts/run_screen_mapping_all.sh <pid> ...` runs step 4 locally for several participants in a row.
     The log is `<pid>_screen_mapping.log`.

## Clocks (`pupil_analysis/timeline.py`)

| clock | origin | conversion |
|---|---|---|
| unix ms | reVISit `Date.now()` | — |
| Pupil s | Pupil Capture synced clock | `unix/1000 + (start_time_synced_s - start_time_system_s)` from `info.player.json`. Valid because the browser runs on the same Mac (Sidecar). |
| world s | first world-video frame (Pupil Player timeline) | `pupil - world_timestamps[0]`; `world_frame` = Player frame index |
| screen s | screen-recording t=0 | `pupil - screen_zero`. `screen_zero` is measured, because the file's `creation_time` is the save time and only has 1 s precision |

Alignment is checked against the videos. Chart slides show a white panel and fixation slides are grey,
so every chart on/off transition from reVISit should show up as a brightness edge in each video.
`fit_offset` matches the edges and reports per-transition residuals in `<pid>_sync_check.csv`.

World-video threshold:
- The world-video white-fraction threshold is measured per participant (`transition_threshold`), because
  camera exposure differs.
- It is the midpoint of the median fixation-slide level (1.5–0.5 s before chart onsets) and chart-slide level
  (0.5–1.5 s after).
  - p1: 0.094 / 0.128 → 0.111. The old fixed value was 0.11. Refitting p1 with the measured threshold moves the
    lag from 97.7 to 102.4 ms, still 30/30 matched. p1's timeline was rebuilt with the measured threshold on 2026-11-18 (102 ms lag, max residual 43 ms). Its videos were not rerun.
  - p2: 0.002 / 0.043 → 0.022. The fixed 0.11 found no edges at all.
- The screen-recording threshold stays at 0.2: fixation slides are ~0 and charts ≥ 0.38.

p1 results: all 30/30 transitions matched in each video.
- World video lags reVISit by a constant 98 ms (display + camera latency), max residual 48 ms.
- Screen-recording residuals are at most 27 ms.

p2 results: 30/30 matched in each video.
- World lag is 115 ms, max residual 73 ms.
- Screen-recording max residual is 65 ms.

p3 results: 30/30 matched in each video. World threshold 0.001 / 0.079 → 0.040.
- World lag is 166 ms, max residual 56 ms.
- Screen-recording max residual is 41 ms.

p5 results: 30/30 matched in each video. World threshold 0.001 / 0.048 → 0.024.
- World lag is 88 ms, max residual 64 ms.
- Screen-recording max residual is 56 ms.

p6 results: world 30/30, screen 29/30. World threshold 0.002 / 0.064 → 0.033.
- World lag is 103 ms.
- The area/range chart_off has residual 374 ms in the world video and is unmatched in the screen recording.
  There the chart goes straight to the TLX page, and the screen frames show the change at 499.9–500.4 s, as fitted.
- Screen residuals drift from about +0.08 s to −0.06 s over the 14 min session. That is small for static chart slides.

p5 and p6 used the Sceptre monitor with Safari in a window, not full screen: the menu bar and Safari toolbar are
visible. The AOI detection and the content registration handle this unchanged.

Display: p3 (and, from its 3838 x 2160 screen recording, apparently p2) was run on a desktop monitor
(Sceptre) with Safari full screen, not on the iPad. The AprilTags are on the monitor corners. p1 is the only
iPad session (2386 x 1964 recording). This affects the screen mapping (below).

The study JSON is found as `VLAT_*.json`. A bare `*.json` glob could pick up `<pid>_sync_params.json` on reruns.

Event times are **not** shifted by the 98 ms lag. They are the times reVISit issued the stimulus.

## Output: `<pid>_event_timeline.csv`

Built by `uv run python scripts/event_timeline.py recordings/<pid>`. There is one row per event:
- `fixation_cross`: cross shown → hidden.
- `graph`: chart shown → answer submitted. Includes `answer`, `correct_answer` and `is_correct`.
- `answer_select`: a multiple-choice option was chosen (instantaneous, start = end). It has `answer` (the option),
  `correct_answer`, `is_correct` and `select_n`. A change of mind gives several rows; the last one is the submitted answer.
  - Source: the trial's reVISit `provenanceGraph`. Every form change is a node with a `createdOn` time and a JSON
    patch, and choosing an option patches `/form/answer`.
  - On p3, these times fall between the click's `mousedown` (−70 to +57 ms) and `mouseup` (about +90 ms) in `windowEvents`.
  - p1–p4: every chart has exactly one selection (no changes of mind), made 0.5–20 s before submit.
- `annotation_stroke`: pen down → pen up. `kept` is False if the stroke was later erased.
- `validation`: the reVISit break slide.
- `validation_markers`: Pupil Capture's marker sequence within the break slide (from `notify.pldata`).
- `calibration` / pre-study `validation`: from Pupil Capture.
- `tlx`: the NASA-TLX slide after a chart (slide shown → submitted). It has the same `block` and `task` as
  its chart, and the six 0–100 ratings as `tlx_mental_demand`, `tlx_physical_demand`, `tlx_temporal_demand`,
  `tlx_performance`, `tlx_effort` and `tlx_frustration`.
  - These are also written to `<pid>_tlx.csv`, one row per chart.
  - reVISit records no per-slider timestamps, only the slide's start/end and raw mouse `windowEvents`.
  - The direction of the performance scale (whether 100 means good or failure) is not in the export, so
    no combined raw-TLX score is computed. This must be checked against the study config.

Each row has start/end on every clock, plus `in_recording`.

### Trials table (`scripts/trials_table.py`, `pupil_analysis/trials.py`)

`uv run python scripts/trials_table.py recordings/p2 ...` writes `recordings/<pid>/P<NN>_trials.csv` (p3 →
`P03_trials.csv`), from `<pid>_event_timeline.csv`. One row per chart, in the order shown, all 15 tasks (including
stackarea's relative tasks, which the pupil analysis drops). Columns:
- `participant`, `trial`, `block_index`, `chart_type`, `task` (the study's own task name);
- `completion_time_s`: chart shown → answer submitted;
- `n_marks`: annotation strokes drawn; `n_marks_erased`: those later erased;
- `answer`, `correct_answer`, `is_correct`;
- eye events starting while the chart was shown (chart shown → submitted):
  - `n_blinks`: Pupil Player's blink detector (export `blinks.csv`);
  - `n_fixations`: Player's fixation detector (export `fixations.csv`; dispersion 1.01°, 140–300 ms);
  - `n_saccades`: velocity-based saccades (`pupil_analysis.saccades`, Engbert & Kliegl) detected on each eye's
    pye3d rotation over the chart window, kept when both eyes show one.
  - A chart outside the export's time range gets NaN (none on p2–p6).
- `frac_gaze_conf85`: fraction of Player gaze during the chart at confidence ≥ 0.85, a tracking-quality measure. (Earlier notes called 0.85 the fixation detector's floor; it is > 0.6, measured 2026-11-22 by reproducing Player's fixations, see "Raw-gaze task videos".)
- the six TLX ratings from the TLX slide after that chart (performance-scale direction: see above).

Eye-event rates over all charts (per s):

| | blinks | fixations | saccades | gaze conf ≥ 0.85 |
|---|---|---|---|---|
| P02 | 0.28 | 2.10 | 0.93 | 76% |
| P03 | 0.38 | 0.71 | 0.65 | 81% (Player gaze calibration poor, see p3 notes) |
| P04 | 0.05 | 3.07 | 1.63 | 99% |
| P05 | 0.13 | 2.46 | 1.06 | 91% |
| P06 | 0.08 | 0.44 | 0.33 | 60% |

P03's and P06's fixation and saccade counts are undercounts from tracking quality, not behaviour.
Blink-detector thresholds were set per participant in Player (onset 0.45–0.5, offset 0.15–0.4), so blink counts
are not strictly comparable across participants.

p3 and p6 have 0 marks: every drawing in their reVISit exports has no elements.

### Summary figures (`scripts/summary_figures.py`)

`uv run python scripts/summary_figures.py p2 p3 p4 p5 p6` writes `recordings/figures/{task_summary,tlx,eye_events}`
as .png, .pdf and .csv (the numbers behind each figure). Inputs: the trials tables and `<pid>_pupil_dilation.csv`
(p3: `_conf60`).
- `task_summary`: a table of chart type × task with the vis-task category (VLAT-style), mean completion time,
  accuracy with its 95% Wilson interval, and every participant's time. With 5 participants, 5/5 correct has the
  interval 56.6–100%.
- `tlx`: one panel per scale; each participant's rating per task with the median, plus all trials pooled (quartile
  box, min–max line).
- `eye_events`: blinks, fixations and saccades per second of chart time (P03/P06 hollow: undercounted), and the
  largest pupil size after the first 2.5 s with its time relative to the answer click.
- Colours: the dataviz reference palette, light mode, task-category slots 1–5 (validated; three slots are under
  3:1 contrast, so each dot sits in a labelled row and the numbers are in the CSVs).

**The Performance scale was used in opposite directions** (measured 2026-11-22, median per participant / accuracy):
P04 5 / 100%, P06 5 / 73% (27.5 on its wrong answers), P02 85 / 67%, P05 90 / 73%, P03 50 / 87% (exactly 50 on
80% of charts: slider left at its start). P04 and P06 match the standard NASA-TLX (0 = perfect); P02 and P05 look
reversed. Do not pool Performance across participants, and do not compute a raw-TLX total that includes it,
until the study's slider labels are checked.

### Pupil around annotation (`scripts/annotation_pupil.py`, `pupil_analysis/annotation.py`)

`uv run python scripts/annotation_pupil.py p2 p4 p5` writes `recordings/figures/annotation_pupil.{png,pdf,csv}`.
P03 and P06 drew no strokes.
- **Signal:** as in the dilation grid: 2D, confidence ≥ 0.8, `clean_eye`, 50 ms bins, % change from the whole
  cross, mean of the eyes, first 2.5 s of the chart left out. All 15 tasks are used (`task_windows(drop=set())`).
- **Annotation period:** strokes less than 1 s apart are merged. Hand-set: the gaps have no natural break
  (0.05 s to over 10 s), and about 1 s is the pupil's response peak latency to a brief event.
- **Windows:** before and after are ≤ 3 s each, cut at neighbouring periods, the light adaptation and the chart's
  end. A window mean needs ≥ 0.5 s of data (during: ≥ 0.15 s).
- **Figure:** the top row is a locked trace with the during part stretched to 0–100%; the bottom row is window
  means per period, joined, with the mean and 95% t-CI.

Results (2026-11-22), paired differences in percentage points [95% CI], at merge gaps 0.5 / 1 / 2 s:

| | periods | during − before | after − before |
|---|---|---|---|
| P02 | 40 / 32 / 23 | −1.4 [−3.0, +0.2] / −1.5 [−3.3, +0.3] / −2.5 [−4.5, −0.5] | +2.3 [+0.2, +4.5] / +3.1 [+1.0, +5.3] / +4.4 [+2.1, +6.6] |
| P04 | 29 / 25 / 17 | +0.1 / +0.5 [−1.2, +2.2] / +1.3 | +0.9 / +1.0 [−0.9, +2.9] / +1.5 |
| P05 | 17 / 16 / 11 | −0.6 / −0.9 [−2.1, +0.4] / −1.5 | −0.3 / −0.3 [−2.2, +1.6] / −0.4 |

- P02's pupil dips over the ~2 s before annotating and recovers after it, at every merge gap. P04 and P05 show no
  clear change.
- Caveats:
  - Periods on the same chart are not independent, but the CIs treat them as if they were.
  - Pupil size also follows luminance where the participant looks, and the hand over the tablet changes that
    luminance; neither is controlled for.
  - "After" windows often contain the answer click.
  - There is no control: the change at random non-annotation times on the same charts has not been measured.

### TLX comparison plot (`scripts/tlx_plot.py`)

`uv run python scripts/tlx_plot.py recordings/p2 recordings/p3` writes `recordings/tlx_p2_p3.{png,csv}`.
- Ratings are read straight from each reVISit JSON, so it doesn't need the Pupil recording or a built timeline.
- There is one panel per TLX scale. Rows are chart/task pairs, grouped area → stackarea → line, with one marker
  per participant. Participants are shifted slightly up or down so tied ratings stay visible.
- All study tasks are shown, including stackarea's `-relative` tasks, because TLX was asked after every chart.

## Pupil dilation per task (`scripts/task_pupil_dilation.py`)

Output: `<pid>_pupil_dilation.csv`, one row per task.

Task selection, set in `TASK_ALIASES` and `DROP_TASKS` so that tasks line up across chart types:
- Stackarea's `value-absolute` is analysed as `value`.
- Stackarea's `value-relative` and `comparisons-relative` are not analysed (less of interest).
- The study's own task name is kept in `source_task`.

- **Baseline:** for each eye separately, the mean diameter over the **whole 5 s fixation cross** before the task
  (default; `--baseline-last-s N` uses only the last N s). See "Light adaptation" below.
- **Task mean change:** mean over the chart slide **from 2.5 s after onset** (`--skip-chart-s`, 0 = from
  onset) to submit, minus the baseline, in px and in %. The eye-combined % change is the mean of the
  per-eye % changes.
- **Peak dilation:** the maximum of the eye-averaged % change over the same window (from 2.5 s), computed
  on 50 ms median bins and smoothed with a 250 ms rolling mean. `peak_time_s` is measured from chart onset.
- The windows used are in the CSV (`baseline_from`, `task_from`, Pupil s). The plot shades the left-out
  parts grey.
- **Answer time:** `answer_time_s` is when the submitted option was chosen, in s from chart onset.
  `n_selections` counts the choices. The plot draws a dashed purple line at each choice, labelled with the
  option and ✓/✗ for correct or incorrect. The cell ends at submit.

Measure: the **2D** diameter (pupil-ellipse major axis, eye-camera px) is primary. pye3d's 3D diameter
(mm) is kept as `mm3d_*` columns for reference.
- On p1, eye0's 3D model refit repeatedly: its eyeball-centre estimate ranged 29–55 mm from the camera,
  which caused step artifacts.
- The two eyes agree better in 2D: median within-trial correlation r = 0.70 (2D) vs 0.44 (3D), and median
  RMS difference 6.1% vs 12.2% of baseline.
- The 3D loader's 1.5 mm floor would have cut 24% of eye0's valid samples, so this script uses a
  0.5 mm floor.

### Pupil dilation measure (study definition, 2026-11-27)

The measure used in the analysis (`notebooks/task_comparison.ipynb`). The study team's wording:

> We used the average of the two eyes in order to reduce noise. In cases where we had pupil size information for
> just one eye, we used that alone. For each task, we used the five seconds pre-task resting period to extract an
> average baseline, then we calculated pupil dilation by subtracting the average pupil size during the inter-trial
> rest period from the peak pupil size during task performance. We used peak dilation instead of mean pupil dilation
> since the latter does not work well with tasks that vary in length across participants. We used z-score to
> normalise the pupil dilation for each participant.

Implementation:
1. **Signal:** 2D diameter (px), confidence ≥ 0.8 (p3: 0.6), `clean_eye`, 50 ms median bins per eye.
2. **Baseline:** each eye's mean over the whole 5 s fixation cross, which is the rest period.
3. **Dilation:**
   - In each bin, each eye's size minus its own baseline is averaged over the eyes that have data, or one eye
     alone where only one has data.
   - The averaged trace is smoothed with a 250 ms rolling mean. Its maximum from 2.5 s after chart onset to submit
     is `peak_dilation_px`, and its time is `peak_px_time_s` (`window_dilation`).
   - Subtracting per eye before averaging equals "eye-averaged peak size − eye-averaged rest average" whenever both
     eyes have data. It also avoids a step from the eyes' different px sizes when one eye drops out.
4. **Normalisation:** z-scored within each participant over their 15 tasks (`pupil_dilation_z`). The notebook
   computes all 15, including stackarea's two relative tasks, which the saved CSVs leave out. The 65 values that
   are also in the CSVs are asserted equal.
5. **Not used:** mean dilation and the % versions are kept in the CSVs but are no longer used in the figures.

**Caveat, one-eye peaks (measured 2026-11-27):** 49 of 75 peaks fall where only one eye has data (`peak_one_eye` in
the notebook).
- The two eyes' responses differ: the median |eye0 − eye1| peak gap is 6.5 percentage points. The maximum
  therefore tends to land on the one-eye moments of the eye that responds more.
- As a sensitivity check, the % peak restricted to bins with both eyes was computed for the 65 CSV tasks (not
  adopted). It lowered the median peak by 0.5–10 percentage points per participant. Its rank correlation with the
  current % peak, per participant: p2 0.51, p3 0.78, p4 0.97, p5 0.86, p6 0.88.
- p6 has both eyes in only 23% of task bins.

### Light adaptation (measured 2026-11-20, p2–p6)

The median trace of each participant's 13 tasks, in 0.1 s bins aligned to slide onset (p3 at confidence 0.6):

| | chart: constriction trough | chart: back at the steady level (6–12 s median ± 2 SD) | then | cross: within ~1% of its end level from |
|---|---|---|---|---|
| p2 | 0.95 s | 1.05 s | overshoot to +10% above steady at 3–3.5 s, back by ~5 s | 3.1 s |
| p3 | 0.85 s | 1.25 s | overshoot +9.5% at 2.5 s, back by ~3.5 s | 2.3 s |
| p4 | 0.85 s (−20% below steady) | 2.45 s | flat | 1.9 s |
| p5 | 0.75 s | 1.15 s | overshoot +6% at 3 s, mostly back by ~4.5 s | 3.1 s |
| p6 | 0.85 s (−10%) | 2.35 s | flat | 3.0 s |

Decisions (current since 2026-11-27, set by the study team):
- The first **2.5 s** of each chart are left out: the light reflex (constriction and recovery) ends by 2.45 s
  in all participants.
- The overshoot after it in p2, p3 and p5 is **kept**. A step up in brightness does not make the pupil
  dilate past its steady level, so it is more likely an early reading/orienting dilation. It cannot be
  separated from light with these data. Excluding it would need ~5 s, which leaves 2 s of p3's shortest
  task (7.1 s).
- The baseline is the **whole 5 s cross**. Its first 1.9–3.1 s include the pupil re-dilating to the grey cross
  after the brighter slide before it, so the baseline is somewhat smaller than the cross's settled level.
- History: until 2026-11-27 the windows were skip 3 s / last 2 s of the cross; before 2026-11-20, skip 0 / whole
  cross (`--skip-chart-s 0 --baseline-last-s 0`).

Effect of the 2026-11-27 change (skip 3 s / last 2 s → skip 2.5 s / whole cross), median over the 13 tasks:
- Task mean change: p2 −7.1 → −8.1%, p3 (conf60) −9.1 → −9.1%, p4 −6.1 → −5.9%, p5 −8.6 → −9.2%,
  p6 −12.5 → −12.1%.
- Peak dilation: p2 6.8 → 7.7%, p3 13.3 → 11.4%, p4 3.9 → 6.1%, p5 1.7 → 1.6%, p6 −5.8 → −6.5%.
- Tasks with only one eye in the baseline: 6 → 1 (p2's four are gone: eye0 has data earlier in the cross; p5
  area/extremum remains).
- Regenerated: every `<pid>_pupil_dilation*` (incl. p3 default and conf60, p2 plfilter), `recordings/figures/`
  (`summary_figures.py`, `annotation_pupil.py`), and both notebooks.

Effect of the 2026-11-20 change (skip 0 / whole cross → skip 3 s / last 2 s), median over tasks:
- Task mean change: p2 −8.7 → −7.1%, p3 (conf60) −9.6 → −9.1%, p4 −6.7 → −6.1%, p5 −8.9 → −8.6%,
  p6 −11.7 → −12.5%.
- Peaks: before, 8/13 (p5) and 9/13 (p6) of the "peaks" fell in the first 3 s (pre-reflex carry-over).
  Peak time median: p5 0.4 → 14.2 s, p6 0.2 → 9.6 s.

Interpretation caveats:
- The chart stays brighter than the cross, so the pupil settles about 6–13% **below** baseline for as long as
  the chart is shown. Leaving out the onset removes the reflex transient, not this steady offset.
  Task-to-task comparisons within a participant (same screen brightness) are meaningful; the sign of the change
  from baseline is not a cognitive-load measure on its own.

### Pupil walkthrough notebook (`notebooks/pupil_processing_walkthrough.ipynb`)

Steps through one participant's pupil data, from the raw samples to `<pid>_pupil_dilation.csv`, with the same
functions as the script, and shows each function's source. Set `PID`, `BLOCK`, `TASK` (the study's own task name)
in the first cell.
- **Steps:**
  1. raw `pupil.<eye>.3d` records (2D px and 3D mm, confidence);
  2. confidence and plausibility filter;
  3. `clean_eye`;
  4. one task by hand (baseline, 50 ms bins, % change, mean of the eyes, peak);
  5. `window_dilation` for every task.
- **Check:** step 5 asserts it reproduces the saved CSV. It does exactly on p2–p6 (p3 with `_conf60`).
- **Outputs:** step 6 builds tidy time series for every task: `samples` (every raw sample with
  `kept_confidence` / `kept_clean`) and `traces` (50 ms px and % change per eye, the mean of the eyes, smoothed).
  With `SAVE = True` they are written to `<pid>_pupil_samples.csv` and `<pid>_pupil_traces.csv`.
- **Running it:** about 12 s per participant. Headless:
  `uv run --with nbclient --with nbformat python -c "..."` with `nbclient.NotebookClient`.

### Task comparison notebook (`notebooks/task_comparison.ipynb`)

Compares chart types × tasks for each participant (p2–p6). It reads the trials tables and the pupil dilation CSVs
through `summary_figures.load`, and uses its palette.
- **Per-participant profiles:** answer, time, mental demand (on the fixed 0–100 scale), and pupil mean/peak.
  Pupil is shaded relative to that participant's median task.
- **Cross-participant grids:** each measure is coloured by its z-score within the participant and labelled with the
  raw value, with the mean z per chart/task.
- **Chart types on the shared tasks:** only value, extremum and trends were asked on all three chart types, so
  they alone are used here.
- **NASA-TLX:** mental demand for all 15 chart/task pairs, the other scales (Performance never pooled), and how the
  scales correlate.
- **Mental demand vs time and pupil:** Spearman correlations per participant and pooled within participants.
- **Section 6, hypothesis (lower-accuracy tasks carry more load):**
  - Bar charts of the difficulty comparisons: value line < area < stacked area (`value-absolute`, plus
    `value-relative` hatched), and range line < area.
  - Correct vs wrong answers within each participant.
  - Annotation strokes vs load (Spearman).
  - Pupil is recomputed in the notebook for all 15 tasks (`task_windows(drop=set())`, same settings). The 65 values
    also in the saved CSVs are asserted equal.

### LHIPA (`pupil_analysis/lhipa.py`, `scripts/task_lhipa.py`, `notebooks/lhipa_results.ipynb`; added 2026-11-28)

Low/High Index of Pupillary Activity (Duchowski, Krejtz, Gehrer, Bafna & Bækgaard, CHI 2020). Exploratory: the study's
pupil measure is still peak dilation (above). Lower LHIPA = more load.

    uv run python scripts/task_lhipa.py recordings/p2 recordings/p3 recordings/p4 recordings/p5 recordings/p6
    uv run --with nbformat python scripts/make_lhipa_notebook.py
    uv run --with nbconvert --with nbformat jupyter nbconvert --to notebook --execute --inplace notebooks/lhipa_results.ipynb

**Algorithm:** `lhipa_count` is the paper's Listing 1, and `modmax` is the IPA paper's (CHI 2018) Listing 2.
`tests/test_lhipa.py` checks both against verbatim copies of the listings.
- sym16 wavelet; detail coefficients at level hif = 1 and lof; each normalised by 1/√2^j.
- Ratio cD_L[i] / cD_H[2^(lof−hif)·i], then its modulus maxima.
- Universal threshold σ·√(2 log₂ n), with `mode="less"`: maxima above it are dropped.
- The count left, per second.

**Signal:** the same as the dilation measure: 2D px, confidence ≥ 0.8 (p3: 0.6), `clean_eye`, the task window from
2.5 s after chart onset to submit; the rest window is the whole cross.
- Each eye is linearly interpolated onto an even grid at the measured camera rate (123.93 Hz on p2–p6). A point
  counts as missing for an eye when that eye's neighbouring samples are > 2.5 frames apart.
- Each eye's window mean is subtracted (wavelet details ignore constants; this stops a step when one eye drops out).
  The eyes are then averaged, or one eye is used alone.
- Points with no eye are left out and the rest joined end to end (the paper's code runs on the samples left after
  blink removal; the paper does not say more).

**Two changes from the listing (measured 2026-11-28, P02–P06, 75 tasks).** As published, LHIPA here tracks two
artifacts:
1. **Window length.** The listing sets lof = ⌊maxlevel/2⌋, which is 2 for 4–16 s of signal and 3 for 16–64 s.
   Level 3 roughly halves the count: ~8–10/s vs ~4/s.
   - Pooled within-participant ρ with task time is −0.70. The listing's apparent ρ = −0.48 with mental demand runs
     through time.
   - Fix: **lof fixed at 2** (`FIXED_LOF`), the level every 4–16 s window gets anyway.
2. **Missing data.** The listing divides by the window's duration, gaps included, so missing data lowers LHIPA.
   With lof fixed, ρ with data coverage is 0.81.
   - Fix: **divide by the seconds of signal present** (samples / fs). ρ with coverage is then 0.14.

**Columns** (`<pid>_lhipa[_conf60].csv`, all 15 tasks):
- `lhipa` (primary) and `lhipa_coverage`;
- `lhipa_paper` (as in the listing) and `lhipa_paper_lof`;
- `lhipa_window` (lof 2, paper's divisor);
- `lhipa_interp` (gaps interpolated);
- `lhipa_first` (the first 4.57 s, the shortest task window, of every task: the paper's equal-length check);
- `lhipa_rest` (the fixation cross).

**Results (2026-11-28):**
- **Noise level.** Participants' mean LHIPA is 9.94–10.19/s (within-person SD 0.25–0.46). White noise run through
  the same code gives 10.12 ± 0.39/s, so task differences are about chance-sized.
  - At 124 Hz, the level-1 band is 31–62 Hz and the level-2 band 7.8–15.5 Hz. Both are far above the pupil's slow
    response, so they mostly sample detection noise. The paper's data were 500 Hz and 90 Hz.
- **Pooled ρ (primary):** mental demand +0.09, effort +0.11, pupil dilation +0.05, time +0.08, all n.s. A load
  measure should give negative ρ.
- **Chart steps (harder chart → lower LHIPA):**
  - value, stacked area vs area: 5/5, −1.85 z, Wilcoxon p = 0.062;
  - value, stacked area vs line: 4/5;
  - value, area vs line: 1/5;
  - range, area vs line: 2/5.
- **Correct vs wrong:** wrong answers had lower LHIPA in 4/4 participants (−0.60 z, p = 0.125). Most wrong answers
  were on stacked area, so this overlaps the stacked-area step.
- **Agreement between versions:** the variants agree only weakly with the primary measure (pooled ρ 0.23–0.39 for
  interpolated and first-4.57 s).

### Data quality (`scripts/pupil_quality.py`)

`<pid>_pupil_quality.csv`: for each task's baseline and chart window, per eye, it records:
- the sampling rate;
- the fraction of samples passing confidence;
- the fraction surviving `clean_eye`, and the fraction surviving Pupil-Labs-only filtering;
- the fraction of 50 ms bins with data;
- the number of Player blinks.

Medians over tasks:

| | eye0 conf ok | eye1 conf ok | eye0 bins (clean_eye) | eye1 bins | blinks |
|---|---|---|---|---|---|
| p1 baseline / chart | 0.98 / 0.96 | 0.98 / 0.99 | 0.90 / 0.83 | 0.89 / 0.88 | 4.2/min |
| p2 baseline / chart | 0.35 / 0.51 | 0.96 / 0.98 | 0.28 / 0.57 | 0.78 / 0.86 | 20.9/min (7% of the time) |
| p3 baseline / chart | 0.76 / 0.89 | 0.92 / 0.84 | 0.65 / 0.65 | 0.77 / 0.64 | 24.2/min (8% of the time) |

p2's data loss is mostly **eye0 (right eye) tracking**, not blinks:
- The eye0 camera image shows the eye in the bottom-left corner, overexposed, with the pupil near the image edge.
- Median confidence is 0.83 for eye0 vs 1.00 for eye1.
- A 21/min blink rate is within the normal range.

In p2's eye-mean trace, eye1 alone stands in for long stretches. Worst eye0 chart-bin coverage:
area/trends 0.28, area/value 0.29, stackarea/trends 0.33.

## Final chart state (`scripts/final_charts.py`)

`uv run python scripts/final_charts.py recordings/p1 recordings/p2 recordings/p3 recordings/p4` writes `<pid>_final_charts.png`.
It shows each chart as it was on screen when submitted, with whatever the participant drew on it.
- The grid matches `<pid>_pupil_dilation.png`: rows line/area/stackarea, columns value/comparisons/trends/extremum/range.
  It imports `task_windows`, `TASK_ORDER` and `BLOCK_ORDER` from `task_pupil_dilation.py`, so the same task selection and aliases apply.
- Each cell is the screen-recording frame 0.2 s before submit (`end_screen_s` − `--before`).
  - The worst screen-sync residual is 65 ms, so the frame stays inside the chart slide. On p1 area/value, the frame 0.1 s after submit is already the cross.
  - Checks: the frame is a chart slide (white fraction ≥ 0.2) and no stroke ends after it. There are no warnings on p1–p4.
- Cells are cropped to the chart panel (the largest white region, union over the participant's frames) plus an 8% margin.
  The question is cropped out; the label gives the chosen option ✓/✗ and the stroke count (erased in brackets).
  - On p2 line/trends, one stroke runs past the right margin.
- Uncropped full-resolution frames: `<pid>_final_charts/<block>-<task>.png`.

## Raw-gaze task videos (`scripts/raw_gaze_video.py`, `pupil_analysis/fixations.py`)

Requested 2026-11-22 for qualitative coding: the AOI videos without the extra processing.
- `scripts/render_raw_gaze_videos.sh p2 p3 p4 p5 p6` writes `recordings/<pid>/videos_raw/<pid>_<block>-<task>_raw.mp4`.
- Default tasks are the value-identification charts: line/value, area/value, stackarea/value-absolute and
  stackarea/value-relative. Set `TASKS=...` for others.
- The layout is the world camera | screen recording, a status strip, and an annotation timeline (pen-down
  intervals, with erased strokes hatched, plus the answer click). There is no pupil trace and no AOI band.

Decisions:
- **Gaze is uncorrected.** It is Pupil Capture's recorded gaze with no validation offset and no cross drift. The
  screen panel maps it with the same per-frame content-registration homographies (geometry, not a gaze correction).
  These exist on chart frames only.
- **Confidence is encoded on every sample.**
  - ≥ 0.8: filled green.
  - 0.6–0.8: orange ring.
  - < 0.6: red ×.
  - The mean ring averages samples ≥ 0.6 and is coloured by their mean confidence.
  - The strip prints the frame's mean confidence and the share of samples below 0.6.
  - All samples are drawn (`--gaze-min-confidence 0`).
- **Fixations are re-detected on the recorded gaze.** Player's `fixations.csv` comes from Player's post-hoc gaze
  mapping. Uncorrected, it sits far from the recorded gaze, so the rings would not match the drawn dots.
  Measured over the whole recording, matched samples at confidence ≥ 0.8, recorded vs Player gaze in world px
  (median / 90th percentile): p2 41/112, p3 627/2003, p4 287/310, p5 181/206, p6 118/304.
  - `pupil_analysis.fixations` reimplements Player's dispersion-duration detector (3D gaze-angle dispersion,
    binary search for the end) with Player's settings: 1.01°, 140–300 ms, confidence > 0.6.
  - The check is `scripts/check_fixation_detector.py`, run on Player's own gaze for p4: 2409/2409 fixation starts
    match Player and 2393 durations are identical. The other 16 are longer: Player's sample lists are not always
    time-sorted, and it takes duration = last − first sample. At confidence > 0.85 it finds 2418 fixations and
    matches 98.8%, so Player's floor is 0.6.
  - Fixation numbers restart at 1 in each video.
- **Corrected version for comparison** (`--corrected`; `CORRECTED=1 scripts/render_raw_gaze_videos.sh ...` writes
  `videos_corrected/<pid>_<block>-<task>_corrected.mp4`). Same videos, with the AOI videos' corrections:
  - the validation offset;
  - plus the per-task cross drift where it was applied (p4–p6; turned off by the participant gate for p2/p3).
  - Fixations are shifted by the correction at their start.
  - The world-panel label prints the offsets.
  - Checked against `<pid>_gaze_screen.csv` (p4 line/value, p2 area/value): the mapped screen positions are
    identical (max difference 0 px).
- **Next-button version** (`--next-correction`; `NEXT=1 TASKS="line/value stackarea/value-absolute"
  scripts/render_raw_gaze_videos.sh ...` writes `videos_next_corrected/`). User's idea: participants seem to fixate
  the Next button just before pressing it, so that fixation can serve as a calibration target.
  - `pupil_analysis/next_button.py`. The press = end of the `graph` slide. The last fixation (re-detected on the
    raw gaze) that starts before it and ends at most 1 s before it (hand-set, `NEXT_MAX_GAP_S`).
  - The Next AOI's centre is mapped into that fixation's world frame (inverse homography, re-distorted).
    offset = fixation − button. One offset per task, subtracted from the raw gaze over the whole video (no
    validation offset, no cross drift).
  - Each video writes `_gaze.csv` next to it (drawn gaze: normalized world `x`, `y`; screen `sx`, `sy`).
  - `scripts/next_button_offsets.py` → `recordings/next_button_offsets.csv`: the offsets, plus a check that does
    not use the Next button. That check is the answer click: median gaze over the 0.3 s before it vs the chosen
    option's box, for raw / standard (validation + drift) / Next-corrected gaze.
  - Results (line/value, stackarea/value-absolute; world px, +y = gaze above the button):

    | | line/value offset | stackarea/abs offset | answer-click distance, screen px (raw → standard → Next) |
    |---|---|---|---|
    | p2 | (+42, −23) | (+53, −10) | 1695 → 1699 → 2173; 1691 → 1719 → 2379 (p2 not on the option at the click) |
    | p3 | (−75, +10) | (−167, +69) | 279 → 52 → 15; 315 → 104 → 212 |
    | p4 | (−47, +20) | (−57, +21) | 353 → 324 → 611; 290 → 229 → 593 |
    | p5 | (−1, −86) | (+158, −103) | 882 → 1057 → 641; 668 → 146 → 1570 |
    | p6 | not applied: last fixation 5.8 s before the press | not applied: 2.3 s | |

  - The Next-button offset makes the answer-click distance worse in 6 of the 8 tasks where it was applied.
    It often points the other way from the validation + cross correction (p4: (−47, +20) vs (+5, −24)).
  - Reading: the last fixation is not reliably on Next. People can press it without looking, or look back at the
    chart or their hand. p5 stackarea's last fixation is low on the plot in the raw gaze, and the offset there is
    189 px. Treat these videos as an exploration of the idea, not as a calibration.
- **Eye-selected, smoothed version** (`--eyes auto|0|1|01`, `--smooth-ms` 100; `EYES=auto
  scripts/render_raw_gaze_videos.sh p2` writes `videos_eye_smoothed/`). Tried on p2 first.
  - Problem: Capture's recorded gaze mixes binocular (`gaze.3d.01.`, 77% on p2) and monocular samples (eye 0
    13%, eye 1 10%) whenever an eye's confidence drops. On p2 the stream switches 7.3 times/s during charts. The
    three come from different models: on p2, eye-0-only − eye-1-only gaze = (−94, +30) world px (median |d| 119);
    binocular − eye-1-only = (−110, −62). So the drawn gaze jumps by ~100 px.
  - `pupil_analysis/eye_gaze.py`: each 3D pupil sample mapped with its own eye's monocular model of the calibration
    in force (`calibration.result.v2` params; eye 0 = `right_model`, eye 1 = `left_model`; gaze point = sphere
    centre + 500 mm × pupil normal → scene camera → world intrinsics). Reproduces Capture's recorded monocular gaze
    exactly (p2: 46167 samples, median 0 px). The 232 that differ (0.5%) are all in the 1.6 s while the in-session
    calibration was computed, before any task.
  - Eye choice per task (cross start → chart end). `auto` drops an eye with < 90% of samples at confidence ≥ 0.8
    (hand-set). Samples < 0.6 of the kept eye are dropped (not drawn, not used). Kept eyes are averaged on a 120 Hz
    grid; then a centred running median.
  - p2 per eye: eye 1 has 96–98% of samples ≥ 0.8 in every task; eye 0 has 25–81%. `auto` → eye 1 in all 15
    tasks. The 90% threshold does not decide anything for p2.
  - Accuracy at the 4 validations (gaze − marker, world px; conf ≥ 0.8):

    | version | validation offsets |
    |---|---|
    | recorded (mixed) | (−1, −44) (−5, −52) (+17, −60) (+6, −39) |
    | recorded binocular only | (−89, −54) (−51, −46) (+62, −49) (+91, −55) |
    | eye 0 only | (+16, +61) (+5, +83) (−132, +29) (−32, +34) |
    | eye 1 only | (+14, +4) (+15, −16) (+21, −21) (+13, +1) |

    Eye 1 only is the most accurate and the most stable. So no offset is applied to it.
  - Smoothing window, benchmarked on p2 eye 1 during the charts (median / p99 sample-to-sample step, world px):
    none 1.44 / 44.3; 25 ms 1.06 / 41.7; 50 ms 0.89 / 38.7; 100 ms 0.67 / 38.2; 150 ms 0.50 / 36.4;
    250 ms 0.35 / 34.0.
    - 100 ms chosen: a centred median keeps any plateau longer than half its window, so every fixation
      (≥ 140 ms) survives, and the jitter halves while saccade steps stay.
  - Fixations are detected on the kept-eye gaze before smoothing (its `gaze_point_3d`).
  - Answer-click check on p2 (all 15 tasks; median mapped gaze 0.3 s before the click vs the chosen option):

    | version | median distance | on the option |
    |---|---|---|
    | raw | 895 px | 0/15 |
    | standard (validation offset) | 675 px | 0/15 |
    | eye 1 smoothed | 212 px | 1/15 (and 5 px, 26 px, 80 px on three others) |

    p2's earlier "not on the option at the click" was mostly the eye-mixing artifact.
- **Cleaned version: every correction only where needed** (`scripts/choose_gaze.py` →
  `<pid>_gaze_choice.json`; `--auto-gaze`, `CLEANED=1 scripts/render_raw_gaze_videos.sh` → `videos_cleaned/`).
  - A title bar on every video names the participant, the task and each step applied or skipped, with the reason.
  - Per participant:
    1. Eye candidates: share of chart samples ≥ 0.8 confidence ≥ 0.75 (hand-set).
    2. Versions: each candidate eye, and both averaged. Each is tried with and without the validation offset.
    3. Pick the one with the smallest answer-click median.
    4. Cross drift is re-measured on that gaze, with the per-task guard and the participant gate.
    5. Smoothing (100 ms running median) is applied if > 1% of chart samples sit > 20 px from the median-filtered
       trace (hand-set).
  - Cross positions are now cached (`<pid>_cross_positions.csv`, `screen_mapping.cached_cross`).
  - Steps 3 and 4 select on the answer clicks, so the chosen click distance is not an independent check. The
    validation offsets of the chosen eye are: p2 ≤ 29 px, p3 ~32 px (consistent, hence corrected), p4 ≤ 17 px,
    p5 ≤ 34 px, p6 ≤ 14 px.

    | | eye share ≥ 0.8 (eye 0 / eye 1) | eyes | validation offset | cross drift | smoothing (spike share) | click median: recorded → cleaned |
    |---|---|---|---|---|---|---|
    | p2 | 0.49 / 0.98 | 1 | no (210 → 258 with) | yes, 15 tasks (210 → 140) | yes (2.1%) | 895 → 140 px |
    | p3 | 0.83 / 0.80 | 0 | yes (35 → 0) | no (0 → 187 with) | yes (10.7%) | 381 → 0 px |
    | p4 | 0.99 / 0.99 | 0 | no (9 → 61 with) | no (9 → 92 with) | yes (2.4%) | 146 → 9 px |
    | p5 | 0.96 / 0.88 | 0 | no (399 → 405 with) | yes, 15 tasks (399 → 66) | yes (2.3%) | 732 → 66 px |
    | p6 | 0.93 / 0.30 | 0 | yes (117 → 114; marginal) | no (114 → 142 with) | yes (2.2%) | 181 → 114 px |

  - Rendered: line/value, area/value, stackarea/value-absolute for p2–p6; line/range, area/range for p2, p4, p5.

## Synced task video (`scripts/sync_video.py`)

`uv run python scripts/sync_video.py recordings/<pid> <block> <task>` writes
`videos/<pid>_<block>-<task>_sync.mp4` at 60 fps on a Pupil-time grid. It shows:
- the world camera with gaze overlaid;
- the tablet screen recording;
- a status strip: time from chart onset, current slide, pen up/down, and right/left/mean pupil % change;
- the dilation trace with a moving cursor;
- the multiple-choice answer (from `answer_select`): a dashed purple line on the trace and, in the status strip,
  `OPTION CHOSEN: <option> (correct/wrong)` for 1 s after the click, then the time and option in grey;
- AOIs, when `<pid>_aois.csv` exists and the screen panel has gaze (p1 only):
  - the boxes are outlined on the screen panel while it shows the chart, and the gazed AOI is filled;
  - `gaze AOI: <name>` appears in the status strip;
  - a colour band of the gazed AOI per 50 ms bin runs under the trace, sharing its x axis and cursor.
  - The colours come from the dataviz reference categorical palette, with violet left out because purple marks
    the chosen option.
  - The gazed AOI uses gaze time. The boxes follow the delayed screen panel.

Value-task videos (line `value`, stackarea `value-absolute`) exist for p1–p4. They were rendered on 2026-11-18 with the
answer marker; p3's use pupil 0.6 / gaze 0.4. On p3 line/value and p4 stackarea/value, the screen recording shows the
chosen radio button just after the marker. p1's two were re-rendered after its timeline rebuild (world lag 102 ms).

Alignment:
- The screen recording is delayed by the measured world-camera lag (98 ms on p1), so both video panels
  change slides together. On p1 area/trends this was checked to within 1 frame at chart onset and end.
- The pupil trace and stroke indicator use the timeline's times unchanged.

Convention: eye0 = right eye, eye1 = left eye.

p3 reported squinting. Both eyes lose data, unlike p2's single bad eye.
- Fraction of samples at or above each confidence floor (task windows, offline pupil detection):
  - eye0: 0.82 at 0.8, 0.90 at 0.7, 0.91 at 0.6, 0.92 at 0.5, 0.95 at 0.4.
  - eye1: 0.82, 0.90, 0.91, 0.92, 0.94 at the same floors.
  - Recorded gaze during charts: 0.87 at 0.8, 0.91 at 0.6, 0.95 at 0.4.
- Most of p3's loss comes from `clean_eye`, not from confidence: about 0.85 pass confidence, but only about 0.65 survive cleaning.
- eye0 runs about 10 pp below eye1 during charts. When one eye drops out of a bin, the "mean of eyes" jumps by
  that gap, so p3's **peaks** are mostly eye-switching artifacts.
  - Example: line/extremum at 0.6 has a +14.8% peak at 2.9 s, from eye1 alone.
  - Task means move ≤ 0.6 pp between floors 0.8 and 0.6.

### Confidence floor (`--min-confidence`)
- `task_pupil_dilation.py --min-confidence 0.6`: writes `<pid>_pupil_dilation_conf60.{csv,png}`. The default 0.8 has no suffix.
- `sync_video.py --min-confidence 0.6 --gaze-min-confidence 0.4`: reads the matching dilation CSV and writes
  `videos/<pid>_<block>-<task>_sync_conf60_gaze40.mp4`. The defaults are 0.8 (pupil) and 0.6 (gaze).
- `screen_mapping.py --min-confidence` (default 0.6): the floor for the mapped gaze.
- Validation offsets always use gaze with confidence ≥ 0.8.
- p3 uses pupil 0.6 and gaze 0.4.
  - 0.6 is where the pupil curve flattens (0.90 → 0.91 from 0.7 to 0.6).
  - Gaze goes lower than pupil: low-confidence gaze is jittery but unbiased, while a squint-clipped ellipse
    biases the diameter itself.

### Filter versions
- Default (`clean_eye`): confidence ≥ 0.8, then speed, trend and island artifact filters.
- `--cleaning pupil_labs` → `*_plfilter.{csv,png}`: confidence ≥ 0.8, then drop samples inside Pupil
  Player's exported blinks (`exports/*/blinks.csv`). No filtering of our own.
- Both versions drop 2D diameters wider than the eye-camera image (192 px). That is physically impossible:
  on p1, one eye0 sample was 1.1e10 px with confidence 0.99.

### Gaze offset correction (`pupil_analysis/gaze.py`)

Gaze is checked against Pupil Capture's 4 validations (marker position in the world image vs gaze), on p1:
- Pupil Player's post-hoc gaze is 29–109 px below the markers, and gets worse and noisier over the session.
- Pupil Capture's recorded gaze is 11–27 px below.

`sync_video.py` therefore draws recorded gaze by default, minus the validation offset interpolated in time.
Player's exported fixations are corrected with the Player-gaze offsets, since they were detected on that gaze.

## Gaze on the screen recording (`scripts/screen_mapping.py`, `pupil_analysis/surface.py`)

`uv run python scripts/screen_mapping.py recordings/<pid>` maps gaze into screen-recording pixels
(content area 2386 x 1668 px, above the letterbox; measured as the first all-black row).

Method:
1. **Tags.** AprilTags 4 (top right), 5 (bottom right), 6 (top left) and 7 (bottom left) sit on the tablet bezel.
   - Pupil Player's detections are filled in with OpenCV's tag36h11 detector (sub-pixel corners), cached in
     `<pid>_tags_opencv.csv`.
   - OpenCV corner k = Player corner `[1, 0, 3, 2][k]`, checked on frames where both detect a tag.
   - On p1, OpenCV adds 12,225 detections. It finds tags in the dark area/line validation frames, where
     Player finds none.
2. **Undistortion.** All world points are undistorted with `world.intrinsics` (radial model, k1 = -0.38).
   OpenCV's default 5 iterations are up to 21 px wrong near the image corners, so the code uses 100.
3. **Tag model.** A fixed set of 16 tag corners in one plane, from the median over frames that see all 4 tags.
4. **Display corners.** During the validation markers the screen is all white.
   - In each such frame with >= 3 tags, the bright quadrilateral's edges are line-fit after undistortion,
     trimming the rounded corners.
   - The corners are mapped into the tag plane and median-combined, then sent to the recording's content corners.
   - The tag model is therefore expressed in screen-recording px.
   - p1: 399/399 frames; each frame lies within 1.3–2.4 px of the median.
5. **Per frame.** Camera pose by PnP on the calibrated camera (>= 2 tags; screen px are a metric plane frame).
   - A free 8-DOF homography (`--method homography`) extrapolates badly when only the two right-hand tags
     are visible: up to 205 px at the far marker, vs 104 px with the pose.
6. **Gaze.** Recorded gaze, offset-corrected at the validations, uses the pose of the world frame it falls in.
   Output: `<pid>_gaze_screen.csv` (`sx`, `sy` in px, top-left origin; `n_tags`, `tags`).
   p1: 97.1% of samples mapped.

Checks (`<pid>_screen_mapping_check.csv/.png`; summary in `<pid>_screen_mapping.json`):
- **Geometry only:** Pupil Capture's world-image detection of each validation marker, mapped to the screen,
  vs the marker centre in the screen recording.
  - 4 tags visible (stackarea validation): 2–10 px.
  - Only tags 4+5 (pre-study, area and line validations; dark exposure): 6–42 px, but 95–104 px at the far
    left marker.
- **Tag-subset simulation:** on 4-tag chart frames, drop tags and compare with the 4-tag pose
  (20 display grid points).
  - 3 tags: median 6–11 px, 95th percentile <= 23 px.
  - 2 tags: median 6–12 px, 95th percentile <= 46 px.
  - During charts, 94% of frames have >= 3 tags and 6% have 2.
- **End to end:** mapped gaze during each fixation cross vs the cross position (1501, 905 px).
  - Median 37 px, max 81 px (15 crosses).
  - Since the geometry is ~5 px there, this is mostly the residual gaze-calibration error.
  - 1 world px is about 4.6 screen px, so this matches the 11–27 world-px validation offsets.

p3 (desktop monitor): the screen mapping fails.
- The bezel tags are about 25 world px wide. Neither Player nor OpenCV's tag36h11 detector finds any of tags 4–7, and upscaling
  only produces scattered false IDs.
- The p3 synced video therefore has no gaze on the screen panel.
- Mapping the monitor sessions would need their own tag set-up and display corners.

`sync_video.py` measures the screen recording's content area: the last row brighter than 16 in 5 sampled frames.
This gives 2386 x 1668 on p1, as before, and the full 3838 x 2160 frame on p2/p3.

p3 area/value (pupil 0.6, gaze 0.4):
- Both panels change slides together.
- Recorded-gaze validation offsets are 35–51 px left and 7–20 px down, from the area, line and stackarea validations.
- During the fixation cross, the corrected gaze still sits about 25–30 world px above the cross.
- Pupil Player's post-hoc gaze is off by 400–780 px at the validations, so its post-hoc calibration is unusable on p3.
  The Player fixations (and the fixation list in the video) are built on that gaze, so they are suspect for p3.
- p3 made no annotations: every drawing has 0 elements, so there are no `annotation_stroke` rows.

`sync_video.py` draws this gaze on the screen panel: green samples and a red mean ring, for the world
frame shown on the left. It now crops the screen recording to exactly 1668 rows. Before, it used 0.84 of 1964 rows,
which cut the bottom 18 rows of the content.

### Content registration results (default method, chart slides only; run 2026-11-19)

| pid | chart frames accepted | chart gaze mapped | run time (12 workers, local) | answer click: median error |
|---|---|---|---|---|
| p2 | 16400 | 99.1% | 75 min | 675 px = 6.3° |
| p3 | 21519 | 99.5% | 66 min | 214 px = 3.1° |
| p4 | 15051 / 15053 | 99.9% | 70 min | 95 px = 1.1° |
| p5 | 12068 | 99.5% | 22 min | 608 px = 5.7° |
| p6 | 9229 | 99.5% | 22 min | 465 px = 5.5° |

- MIN_ECC is still 0.0, not calibrated. The rejected frames are under 0.1%, so it changes nothing yet.
- How the degrees were measured:
  - each click distance is converted through the participant's median homography and the world-camera intrinsics;
  - the monitor spans about 37–65° of the world camera, so 1° is about 60–100 screen px;
  - this is approximate, since the head moves.
- The click errors are gaze error, not mapping error.
  - On p5 (area/value, stackarea/extremum) and p6 (stackarea/trends), the world camera alone shows the gaze ring
    on the monitor's left bezel while the cursor is on the options. The mapped gaze is at the same place.
  - p2, p5 and p6 are off by 5–6° even after the validation-offset correction. For p5 the error is mostly
    down and to the left.
- AOI dwell for these participants is only trustworthy for large AOIs (plot vs. question/options column).
  The options, axes, legend and title are smaller than the error.
- Open question: correct the drift with the answer clicks (15–16 per participant), assuming people look at what
  they click? This needs held-out validation.

### Per-task drift correction from the fixation cross (`pupil_analysis.drift`; default, `--no-drift-correction` off)

Method:
- Each chart is preceded by a 5 s fixation cross.
- The cross is detected in each world frame, from 1 s after cross onset to the end:
  - it is a dark plus, found with a black-hat filter plus a shape test;
  - the search is tracked backwards from the cross's position seen through a chart frame 0.5 s into the chart.
- The per-task offset is the median of (validation-corrected gaze − cross), in normalized world coordinates.
- It is subtracted from the gaze from the cross onset to the chart's end, both on the screen panel and on the
  world-camera panel of the videos.
- Output: `<pid>_drift_offsets.csv`. `<pid>_gaze_screen.csv` keeps the uncorrected `sx_nodrift`/`sy_nodrift`.

Why not register the cross slide to the screen recording: on p6 that registration slid sideways by about 40 world px.
A grey slide only has the browser bar and the bezel to align on.

Results (2026-11-19). The answer-click error is independent of the crosses, so it serves as the validation:

| pid | click error, validation correction only | + cross drift | offset median (world px) | gaze spread on cross |
|---|---|---|---|---|
| p2 | 675 px | 687 px | 72 | 61 px |
| p3 | 214 px | 386 px | 53 (max 409) | 16 px |
| p4 | 95 px | 19 px (33% on the chosen option) | 16 | 8 px |
| p5 | 608 px | 264 px | 49 | 14 px |
| p6 | 465 px | 176 px | 68 | 28 px |

- It helps p4, p5 and p6. On p6 area/range, the corrected gaze sits on the cross and is level with the options at
  the click.
- p2: the gaze scatters widely on the crosses (spread up to 136 px per task), so the offsets are noise.
- p3:
  - In 3 tasks the gaze during the cross is far from the monitor, while the cross detection is right (checked on
    stackarea/trends). That is eye-tracking failure, or p3 not looking.
  - Even p3's clean tasks (offset about +45 px up, spread about 14 px) get worse at the clicks. p3's error at screen
    centre does not carry over to the options on the left.

Guards (2026-11-20; `guard_offsets`, `participant_gate`). Every decision is recorded per task in the `applied` and
`reason` columns of `<pid>_drift_offsets.csv`. `scripts/drift_summary.py <pids>` collects them into
`recordings/drift_correction_summary.md` (rules, per-participant decision, skipped tasks) and `.csv` (every task).
- Per task: an offset more than `MAX_DEV_PX` = 200 world px from the participant's median offset is not applied.
  - This is hand-set. On p2–p6, p3's 3 failed crosses sit 282–408 px from p3's median, and every other task is
    ≤ 146 px from its own participant's median, so any limit in between gives the same decisions.
- Per participant: the correction is kept only if it lowers the median answer-click distance. Otherwise the whole
  participant falls back to the validation-corrected gaze (`--no-participant-gate` to override).
- Rejected: a gaze-spread guard. High-spread tasks still improved at the clicks (p6 stackarea/extremum: spread
  79 px, click 639 → 27 px), and every limit tried (40–80 px) raised p2's or p6's click error.
- Caveat: the guards were chosen by looking at check D, so check D no longer tests the guarded correction
  independently.

Not yet done: annotation strokes (canvas coordinates) mapped into screen px, so that gaze and strokes can be compared.

## Areas of interest (`scripts/aoi_dwell.py`, `pupil_analysis/aoi.py`)

`uv run python scripts/aoi_dwell.py recordings/<pid>` measures AOIs on every chart slide and, where screen-mapped
gaze exists, the dwell in each one. Run it before `sync_video.py`, which reads its `<pid>_aois.csv`.

AOIs, in screen-recording content px, measured on each task's own frame (the panel moves and resizes between charts):
- Left column: `question`, `option_1` … `option_N` (top to bottom; the export has no option texts), `next`.
  Each option's band reaches halfway to its neighbours. The question box starts half a line above its text block.
  The question is top-aligned with the toolbar on p1, but vertically centred on the monitor sessions.
- `toolbar`: the drawing buttons above the panel.
- Chart panel (largest white region), split at the axes: `title`, `y_axis` (tick labels, plus the y-axis title
  above the plot), `plot` (inside the axes), `x_axis` (everything below the x axis, including the x-axis title),
  `legend` (stackarea only), `chart_other` (the rest of the panel).
- `other`: elsewhere on screen. `off_screen`: mapped outside the content. `unmapped` / `no_gaze`: no screen position.
- The option whose radio is blue in the submit frame is `chosen`.

Detection (thresholds measured on p1):
- Axes are the lowest and leftmost long lines found by local contrast (black-hat).
  - A contrast of ≥ 25 grey levels passes only the axes. At 15 gridlines also pass, and at 40 some axes are lost.
  - Gaps of up to 7 px where gridlines cross are bridged. Lines must be at least 200 px long.
  - On area charts the axis is drawn over the fill, so an absolute darkness threshold fails.
- Sizes are scaled by panel width relative to p1 (median 1638 px). On p2–p4 (3840 px wide monitor recordings)
  the panel is about 2400 px, and the panel's soft edge is masked so it doesn't pass as an axis.
- Checked by eye on `<pid>_aois/<block>-<task>.png` (the submit frame with every box) for p1 (all 15 charts),
  p4 stackarea/trends, p2 line/value and stackarea/extremum, and p3 area/trends and line/range.
  All 60 slides of p1–p4 detect, and the chosen option matches the answer where checked.

Dwell (`<pid>_aoi_dwell.csv`): the chart slide (onset → submit) is cut into 50 ms bins, like the pupil trace.
- Each bin takes the most common AOI of its mapped gaze samples (confidence ≥ 0.6, the same as drawn gaze).
- Per AOI: `dwell_s`, `dwell_pct`, `entries` (runs of bins), and `first_entry_s` (from onset).
- `option` sums all options, and `option_chosen` repeats the chosen one.
- Only **p1** has dwell, because p2–p4 have no screen mapping (see above). Their AOIs are measured but not used yet.

p1, 13 analysed charts (relative tasks excluded), % of chart time, median (min–max):

| AOI | median | min | max |
|---|---|---|---|
| plot | 35.3 | 11.9 | 51.1 |
| question | 23.0 | 11.2 | 48.6 |
| options (all) | 18.2 | 6.9 | 30.4 |
| chosen option | 4.9 | 1.3 | 8.5 |
| x_axis | 8.7 | 1.8 | 24.2 |
| other | 7.1 | 1.1 | 12.6 |
| y_axis | 1.3 | 0 | 9.9 |
| title | 0.7 | 0 | 6.9 |

- Plot dwell by chart type, median: stackarea 41%, area 33%, line 24%.
- `other` (about 7%) is mostly gaze in the grey gap between the option column and the panel. With the
  37 px median end-to-end gaze error, some of it probably belongs to the options or the panel edge.
  There is no margin around the boxes: a sample counts only inside a box.

## Provenance records (`pupil_analysis/provenance.py`)

Each output that involves shifts gets a JSON record next to it. Every record includes the time it was made,
the command, and the git commit (with an uncommitted-changes flag).
- `<pid>_sync_params.json` (from `event_timeline.py`):
  - the study clock → Pupil time offset;
  - the world-camera lag and the screen-recording offset, each with its fit quality and detection parameters.
- `videos/<video>.provenance.json` (from `sync_video.py`):
  - every shift applied to that video: the screen offset and extra delay;
  - gaze and fixation corrections, with the offsets per validation and the pixels subtracted during the video;
  - what was deliberately not shifted;
  - the hand-set display parameters;
  - a copy of the sync parameters.

All shifts are measured from the data. Only the parameters behind the measurements are set by hand
(thresholds, crop, padding, eye-label convention).

### Fixations per rendered video (`scripts/video_fixations.py`)

- Writes `<video>_fixations.csv` next to each task video (the fixations it draws: id, start/end from chart onset,
  duration, normalized position, `in_video`, `in_chart`). Adds `fixation_counts` to the video's provenance. Writes
  `recordings/video_fixation_counts.csv`.
- Fixation sources differ by video kind:
  - aoi (`sync_video.py`): Pupil Player's export, detected on Player's post-hoc gaze.
  - raw / corrected / next_corrected: the recorded gaze.
  - cleaned / cleaned_next: the chosen eye.
  - Same algorithm and settings, different input. Agreement during the charts (start within 30 ms):
    - 55% of raw fixations match a Player one (median duration difference 17 ms; p4/p5 62–81%, p2/p3/p6 0–55%);
    - 42% of cleaned fixations match a raw one (20 ms).
- The detector is greedy from the start of its window. Videos detect from 1 s before the video start, so a video
  that starts at a different time (`--pre-chart-s`) can split the same gaze slightly differently.

### Gaze-version videos (`scripts/render_gaze_variants.py` → `recordings/gaze_variants/`)

- One task in five versions, all on Capture's recorded gaze (eye models mixed), so each step is seen on its own:
  `1_raw` (as recorded, every confidence); `2_filtered_smoothed` (< 0.6 dropped, 120 Hz bins, 100 ms running median,
  `pupil_analysis.gaze.smooth_gaze`); `3_validation_shift`, `4_cross_shift`, `5_next_shift` = version 2 plus ONE
  constant shift over the whole video (`raw_gaze_video.py --recorded`).
  - Validation: offset interpolated at chart onset (gaze ≥ 0.8). Cross: this task's cross offset on the recorded
    gaze ≥ 0.6, no validation offset first; applied even if the per-task guard would not (reported). Next: last
    fixation before the press onto the button centre, no gap limit.
- Fixations: Player's algorithm on the unsmoothed recorded gaze in every version; 3–5 only move them, so the counts
  and times are the same in all five. `fixation_summary.csv`: counts, first/last fixation start (s from chart onset,
  over the video and over the chart) and the shift (world px, +y = gaze was above the target).
- `6_usable_eyes_smoothed` (`--usable-eyes`; user's rule, 2026-11-29): per-eye gaze. Usable eye = ≥ 75% of its samples
  over all the participant's charts at confidence ≥ 0.8 (`eye_gaze.usable_eyes`); nothing is chosen from clicks,
  buttons or markers. Both usable → averaged; in a 120 Hz bin where one has no sample ≥ 0.6, the other alone
  (`eyes_present` in `_gaze.csv`, shown in the strip, share and episodes in the title and summary). < 0.6 dropped,
  100 ms median, no shift. Fixations on this gaze, unsmoothed. p2: eye 1 only (49% / 98%), 249 chart fixations.
  p5: both (96% / 88%), one eye alone in 3.6% of chart bins (29 episodes), 192 chart fixations.
- `7_validation_cross_shift` (`--recorded validation_cross`): validation offset at chart onset, then the cross offset
  measured on that shifted gaze (as `videos_aoi`, always applied). Both are constants, so the total equals version 4's
  cross shift (p5: (−7, −18) + (+17, −41) = (+10, −59)). Starts 1 s before the chart.
- `10_single_eye_next_shift` (`--single-eye --next-shift`): version 8 + the Next-button shift from its own last
  fixation before the press (no gap limit). p5 area/range: eye 0, (+91, +12) px from a fixation −0.47 to −0.31 s.
- `8_single_usable_eye_smoothed` (`--single-eye`): only the eye with the larger share of chart samples ≥ 0.8, named in
  the title, the world label and the strip; otherwise as version 6. Starts 1 s before the chart. p2: eye 1 (98% vs 49%),
  the same gaze as p2's version 6, 241 chart fixations vs 249 there (not checked; probably because the detector starts 1 s before a later video
  start, which changes its segmentation).
- p5 area/range (2026-11-29): 190 fixations in the video, 169 during the chart. Shifts: validation (−7, −18),
  cross (+10, −59; spread 13 px, guard passes), Next (+120, +8; last fixation −0.44 to −0.20 s before the press).

### Fixation stepper (`tools/fixation_stepper.html`)

- Local page for labelling fixations in any rendered video: open the `.mp4` with its `_fixations.csv`, and optionally
  `_gaze.csv` and `.provenance.json` (all read in the browser, nothing uploaded). Works with every video folder that
  writes these files (`gaze_variants/*`, `videos_*` after `scripts/video_fixations.py`).
- Video time of chart onset = chart onset − video window start, from the provenance; without it, estimated from the
  first gaze sample, or set by hand. A jump lands on the first 60 fps frame at or after the fixation's start.
- ← → fixation, Shift+← → one frame, space play/pause, G plays from the previous fixation through this one, 1–9 label
  (editable label set; default = the study codes DATA, TASK, Y_AXIS, X_AXIS, TITLE, TOOLBAR, ANN, ANN_SUPPORT, with a Reset button; optional auto-advance, off by default), 0 clear, U next unlabelled, M memo (multi-line, saved
  as typed to the fixation selected when the box got focus; focusing it pauses the video; Esc leaves, Ctrl/⌘+Enter
  goes to the next fixation). The fixation table scrolls inside its own box, never the page. Two timelines: whole video and
  10 s around the cursor with gaze speed.
- Movement before each fixation: gap, displacement between fixation centres, and the gaze path length between them
  (world px, from the gaze CSV); flagged "large" above a threshold the user sets (default 100 px, hand-set).
- Labels persist in the browser per video file name and export as `<video>_labels.csv` (with the movement columns);
  importing that CSV restores them.
- Label summary, transitions and sequence (all over the same fixations: chart only, or the whole video): count and
  time per label; a from → to matrix of consecutive fixations' labels (counts, shaded by row share; optionally skipping
  unlabelled fixations so their neighbours count as a transition); the label sequence with repeats merged into runs
  (×n, total fixation time), clickable to jump, copyable as text.
  Summary and matrix export as CSV (`<video>_label_summary_{chart,all}.csv`, `<video>_transitions_{chart,all}[_skipunl].csv`).
- Drawing: dropping the participant's `<pid>_event_timeline.csv` adds the task's pen strokes (`annotation_stroke`,
  pen-down to pen-up; erased = `kept` False, drawn faint). Task from the provenance (else the video name); video time =
  stroke pupil time − chart (`graph`) start + chart onset in the video. A fixation is "during drawing" if it overlaps a
  stroke widened by a margin (default 0 s, hand-set). Panel: strokes, drawing time, per label the fixations during
  drawing, % of drawing fixations and % of the label's fixations; ✎ on fixations, runs and the fixation panel.
  Checked on p5 area-range (chart only): 14 of 169 fixations during 11 strokes, same as a pandas recount.

### Gaze shift picker (`scripts/shift_picker.py` → `recordings/gaze_variants/shift_picker.html`)

- Standalone page to choose a manual `--shift` by eye: one still per annotation stroke (screen recording after
  pen-up), the stroke's ink highlighted, the gaze from 0.3 s before pen-down to 0.5 s after pen-up, DX/DY sliders in
  world px, and the median distance (screen px) from pen-down gaze to the stroke's ink. Copyable render command.
- Ink: pixels in the chart box that got darker by > 60 grey levels between 0.15 s before pen-down and 0.25 s after
  pen-up; blobs < 400 px dropped (cursor crosshair). Erased strokes are found too (the export loses their points).
- A shift moves each sample on screen by its own Jacobian (screen px per world px through its frame's homography).
- Fit: grid ±250 px, step 2, minimum median distance over all strokes; per-stroke fits show consistency.
- Base gaze: `filtered` (version 2) or `single_eye` (version 8). The reference shifts (validation, cross, Next) are
  only shown for `filtered`, where they were measured. `render_gaze_variants.py --shift DX DY --shift-base single_eye`
  renders the chosen shift on the single-eye gaze (`raw_gaze_video.py --single-eye --shift`).
- First results (2026-11-30), median distance unshifted → fitted, screen px: p2 area/range single eye 177 → 81 at
  (+30, +6), 7 of 9 per-stroke fits within ~±25 px of it; p2 filtered 526 → 230 at (−72, −46); p5 line/range
  single eye 355 → 164 at (+60, −46), filtered 523 → 98 at (+64, −58), both far from p5's cross shift (−72, +20).
  The user notes people do not always look at the line they draw, so the fit is a starting point, not a calibration.

### Next-aligned videos (`--next-align`; `NEXT_ALIGN=1 PRE_CHART_S=1 scripts/render_raw_gaze_videos.sh` → `videos_next_aligned/`)

- User's rule: the last fixation before the Next press is on the Next button. One offset per task moves that
  fixation onto the button's centre. It replaces the validation offset and the cross drift (applying both would
  correct the same error twice).
- Eye(s): the candidate set (`<pid>_gaze_choice.json`) with the smallest median gaze−marker distance at the
  validations (not the answer clicks). Result: p2 eye 1 (18 px), p3 both (14 px), p4 eye 0 (14 px), p5 eye 0
  (14 px), p6 eye 0 (8 px).
- Samples < 0.6 dropped; 100 ms running median. Fixations on the unsmoothed gaze. No limit on how long before the
  press the last fixation ended (the earlier `--next-correction` had 1 s).
- Videos start 1 s before the chart (`--pre-chart-s 1`). The title bar wraps to 2 lines.
- Offsets (world px, +y up) and the fixation's timing relative to the press:

  | | line/value | area/value | stackarea/value-abs | line/range | area/range |
  |---|---|---|---|---|---|
  | p2 | (+49, +10) | (+46, +19) | (+53, −10) | (+154, +13) | (+44, −17) |
  | p3 | (−10, +41) | (+303, +35) | (−90, +85), ended 0.6 s before | | |
  | p4 | (−55, +46) | (+270, +20) | (−64, +42) | (+497, −52), ended 1.0 s before | (+519, +7) |
  | p5 | (−14, −37) | (−17, −25) | (+163, −16), ended 1.6 s before | (−67, +26) | (+91, +12) |
  | p6 | (+147, +21), ended 1.5 s before | (−47, +79) | (+40, +16), ended 0.7 s before | | |

- 13 of 21 offsets are under 100 px and consistent within a participant (p2 ~(+50, 0); p5 small). The others
  (p2 line/range, p3 area/value, p4 area/value, line/range, area/range, p5 stackarea, p6 line/value) are 150–520 px.
  They are the size of the gap between the plot and the Next button: in those tasks the last fixation was most
  likely on the chart, and the offset moves the whole task's gaze by that much.

## TLX by task order (`notebooks/tlx_order.ipynb`)

Checks whether NASA-TLX ratings drift over the 15 trials. Block order and within-block task order differ per
participant (`block_index`, `trial` in `<pid>_trials.csv`), but position is partly confounded with chart (stacked area
was block 1 for P03, P04, P06), so each test is run on raw ratings and on **chart-adjusted** ratings (rating minus the
chart × task mean over participants minus the participant mean, plus the grand mean; exact for this fully crossed
5 × 15 design). Tests: per-participant Spearman; OLS `score ~ trial + C(participant) + C(item)` with a within-participant
permutation p (5,000 shuffles of trial numbers), since OLS p treats the 75 ratings as independent; Friedman/RM-ANOVA on
block position; position inside the block and first-in-block vs rest (Wilcoxon). Built from a builder script and
executed with nbclient.
