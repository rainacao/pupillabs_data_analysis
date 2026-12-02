# Pupil Core analysis for the VLAT chart annotation study

Eye-tracking analysis code for a study in which participants answered chart questions (VLAT-style tasks on line,
area and stacked-area charts) on a tablet or monitor, could draw on the chart, and rated each task with the NASA-TLX.
The study ran in [reVISit](https://revisit.dev); eyes were recorded with a Pupil Labs **Pupil Core** headset
(Pupil Capture 3.5.7), and the screen was recorded separately.

This repository holds the code only. **No participant data is included**: `recordings/` is git-ignored.

What it does:

- puts the study log, the eye tracker, the world camera and the screen recording on **one clock**;
- cleans the pupil signal and computes **pupil dilation per task**;
- cleans the gaze, detects **fixations**, and corrects gaze offsets;
- maps gaze onto the **screen recording** (areas of interest, dwell, rendered review videos);
- provides a browser tool, the **fixation stepper**, for labelling fixations by hand.

The full design record, with every decision and measurement behind it, is [SPEC.md](SPEC.md). This README is the
overview.

## Setup

```bash
uv sync                        # Python 3.12, exact versions from uv.lock
uv run pytest                  # unit tests (no recordings needed)
uv run python scripts/<script>.py recordings/<pid>
```

Rendering videos and screen mapping also need `ffmpeg` on the `PATH`. Open the notebooks with the project's `.venv`
kernel; they move to the repository root themselves, so they can be run from `notebooks/`.

## Repository layout

```
pupil_analysis/       library: loading Pupil data, clocks, pupil cleaning, gaze, fixations, screen mapping, AOIs
scripts/              one command-line step each (see "Processing a participant")
notebooks/            results and walkthroughs (notebooks/scratch/: early experiments, not maintained)
tools/                fixation_stepper.html, a standalone labelling page
tests/                pytest unit tests for pupil_analysis
slurm/                batch job for running the screen mapping on a cluster
SPEC.md               design record: methods, parameters, measured results, open questions
recordings/           participant data (not in the repository)
```

Notebooks:

| notebook | what it shows |
|---|---|
| `pupil_processing_walkthrough.ipynb` | raw pupil samples to per-task dilation for one participant, step by step, with the code |
| `gaze_processing_walkthrough.ipynb` | every gaze and fixation step of one rendered video, with the code |
| `pupil_dilation_results.ipynb` | the study's pupil dilation measure and the comparisons between tasks |
| `task_comparison.ipynb` | accuracy, time, NASA-TLX and pupil per chart type and task |
| `lhipa_results.ipynb` | LHIPA (Duchowski et al., CHI 2020) as an alternative pupil load measure |
| `tlx_report.ipynb`, `tlx_order.ipynb` | NASA-TLX by chart type, and by task order |

## Data per participant

Each participant has a folder `recordings/<pid>/` with:

- the Pupil Core recording folder (`000/`), opened once in Pupil Player and exported with the fixation and blink
  detectors on;
- the reVISit participant export (`VLAT_*_<uuid>.json`; all times are unix ms);
- the screen recording, renamed `<pid>_screen.mov`.

Each task is a **5 s grey fixation cross** followed by a **white chart slide** with a question, multiple-choice
options and a drawing canvas, then a NASA-TLX slide. Chart-type blocks are in latin-square order, and each block ends
with a Pupil Capture screen-marker validation.

## Processing a participant

Run in this order; each step reads the outputs of the earlier ones (details in SPEC.md, "Processing a new
participant").

| step | command | main output |
|---|---|---|
| 1. clocks and events | `scripts/event_timeline.py recordings/<pid>` | `<pid>_event_timeline.csv`, `<pid>_sync_params.json`, `<pid>_sync_check.csv` |
| 2. pupil | `scripts/task_pupil_dilation.py`, `scripts/pupil_quality.py` | `<pid>_pupil_dilation.csv`, `<pid>_pupil_quality.csv` |
| 3. AOI boxes | `scripts/aoi_dwell.py recordings/<pid>` | `<pid>_aois.csv` |
| 4. gaze on the screen | `scripts/screen_mapping.py recordings/<pid>` (try `--limit-s 60` first) | `<pid>_gaze_screen.csv`, `<pid>_screen_mapping.json` |
| 5. AOI dwell | `scripts/aoi_dwell.py recordings/<pid>` again | `<pid>_aoi_dwell.csv` |
| 6. figures and videos | `scripts/final_charts.py`, `scripts/render_sync_videos.sh <pid>` | per-task review videos |

Step 4 is the slow one (about 20–75 min per participant on 12 local workers); `scripts/pack_for_cluster.sh` and
`slurm/screen_mapping.sbatch` run it on a Slurm cluster.

Every output that involves a time shift or a gaze correction gets a `.provenance.json` record next to it: the
command, the git commit, and every offset that was measured and applied.

## Synchronising the clocks and the screen recording

Four clocks are involved (`pupil_analysis/timeline.py`):

| clock | origin | conversion to Pupil time |
|---|---|---|
| unix ms | reVISit `Date.now()` in the browser | `unix / 1000 + (start_time_synced_s − start_time_system_s)` from the recording's `info.player.json` |
| Pupil s | Pupil Capture's synced clock (pupil, gaze and blink timestamps) | — |
| world s | first world-camera frame | `pupil − world_timestamps[0]` |
| screen s | screen recording t = 0 | `pupil − screen_zero`, with `screen_zero` **measured** (below) |

The browser and Pupil Capture ran on the same computer, so unix → Pupil time is a fixed offset read from the
recording. The two videos are then fitted to the study log:

- **Brightness edges.** Chart slides are white and fixation slides are grey, so every chart on/off transition in the
  reVISit log should appear as a brightness edge in each video. `fit_offset` matches the logged transitions to the
  edges and reports per-transition residuals in `<pid>_sync_check.csv`.
- **World camera.** The white-fraction threshold is measured per participant (the midpoint between the fixation-slide
  and chart-slide levels), because camera exposure differs. The fit gives the world camera's constant lag behind
  the study log (display plus camera latency): 88–166 ms across participants, with 30/30 transitions matched in each
  session checked.
- **Screen recording.** Its start time cannot be read from the file (`creation_time` is the save time, with 1 s
  precision), so `screen_zero` is fitted the same way. The largest residual per participant is 27–65 ms (one
  transition unmatched on p6, where the chart went straight to the next page).
- Event times are kept as the times reVISit issued the stimulus; the measured lag is applied only where a video is
  shown (e.g. the screen panel is delayed by the world lag so both panels change slide together).

### Gaze on the screen recording

`scripts/screen_mapping.py` maps every gaze sample into screen-recording pixels by **registering each world-camera
frame to the screen frame shown at that moment** (`pupil_analysis/screen_register.py`); no markers are needed:

1. The screen frame for a world frame is known from the sync: screen time = world timestamp − world lag + screen offset.
2. The world frame is undistorted with the camera intrinsics, then matched to the screen frame: SIFT keypoints after
   CLAHE (which evens out the world camera's exposure), Lowe's ratio test, a RANSAC homography to select inliers,
   and the camera **pose** from those inliers (PnP on the calibrated camera). The 6-DOF pose is used instead of a
   free 8-DOF homography, which extrapolates badly when matches cluster on one side of the screen.
3. A second pass refines frames with ECC image alignment, from the first-pass pose and from the previous frame,
   keeping the better correlation.
4. Gaze samples are mapped through the homography of the world frame they fall in.

On the chart slides of p2–p6, 99.1–99.9% of the gaze was mapped. The first participant (an iPad session) was also
mapped with AprilTags on the tablet bezel; the content registration replaced them where the tags were too small to
detect.

The remaining distance between the gaze and the option clicked (median 1.1–6.3° per participant) is mostly **gaze
calibration error**, not mapping error: where it is large, the world camera alone already shows the gaze ring off
the options. Corrections for it are described below.

## Eye processing

### Pupil

From the Pupil Player offline pupil detection (`pupil_analysis/pupil.py`, `scripts/task_pupil_dilation.py`):

1. **Signal:** the 2D pupil diameter (ellipse major axis, eye-camera px) per eye. The 3D (mm) diameter is kept for
   reference only; its eye-model refits caused step artifacts, and the two eyes agree better in 2D.
2. **Confidence:** samples with confidence ≥ 0.8 (0.6 for one participant who squinted). Diameters wider than the
   eye image (192 px) are dropped.
3. **Artifact removal** (`clean_eye`, after Kret & Sjak-Shie 2019): dilation-speed outliers, deviations from a
   500 ms rolling median, and short islands between gaps, each with 50 ms padding. An alternative version drops only
   Pupil Player's detected blinks (`--cleaning pupil_labs`).
4. **Binning:** 50 ms median bins per eye.
5. **Baseline:** each eye's mean over the **whole 5 s fixation cross** before the task.
6. **Pupil dilation (the study's measure):** in each bin, each eye's size minus its own baseline, averaged over the
   eyes that have data (one eye alone where only one has data); smoothed with a 250 ms rolling mean; the **peak**
   from **2.5 s after chart onset** to submit. Peak, not mean, because task lengths differ.
7. **Normalisation:** z-scored within each participant over their tasks.

The first 2.5 s of each chart are left out because the chart is brighter than the grey cross: the light reflex
(constriction and recovery) ended by 2.45 s in every participant (SPEC.md, "Light adaptation"). The pupil stays
6–13% below baseline while the chart is shown, so comparisons are meaningful **between tasks within a participant**,
not as an absolute change from baseline.

### Gaze

Pupil Capture's recorded gaze switches between a binocular model and each eye's monocular model whenever one
eye's confidence drops (on one participant 7 times per second during charts), and the models disagree by about
100 world px, so the drawn gaze jumps. The processing (`pupil_analysis/eye_gaze.py`, `pupil_analysis/gaze.py`):

1. **Per-eye gaze.** Each 3D pupil sample is mapped with its own eye's monocular model from the calibration in
   force. This reproduces Capture's recorded monocular gaze exactly.
2. **Usable eyes.** An eye is usable if at least 75% of its samples over all the participant's charts have
   confidence ≥ 0.8. Both usable: averaged, with the other eye alone where one has no sample. Samples below 0.6 are
   dropped.
3. **Smoothing.** Kept eyes are put on a 120 Hz grid and smoothed with a centred 100 ms running median, which halves
   the sample-to-sample jitter and keeps every fixation (≥ 140 ms) and saccade step.
4. **Fixations.** Pupil Player's dispersion-duration detector, reimplemented (`pupil_analysis/fixations.py`) so it
   can run on any gaze version: 3D gaze-angle dispersion ≤ 1.01°, duration 140–300 ms, confidence > 0.6, run on the
   unsmoothed gaze. On Player's own gaze it reproduces Player's fixations (2409/2409 starts on one participant).
5. **Offset corrections**, each optional and recorded in the provenance:
   - **validation offset:** gaze − marker at Pupil Capture's validations, interpolated in time;
   - **fixation-cross drift:** before each task, the median offset between the gaze and the detected cross in the
     world image, applied to that task. Guarded: a task offset far (> 200 world px) from the participant's median is
     not applied, and a participant keeps the correction only if it brings the gaze closer to the options they
     clicked;
   - **manual shift:** chosen by eye in `scripts/shift_picker.py`, which overlays the gaze on each annotation stroke.

   A correction from the last fixation before the Next button press was tried and rejected: it made the answer-click
   distance worse in 6 of the 8 tasks where it was applied.

`scripts/render_gaze_variants.py` renders one task in each gaze version side by side, so each step can be judged
on the video.

## Fixation stepper

[`tools/fixation_stepper.html`](tools/fixation_stepper.html) is a standalone page for labelling fixations in a
rendered task video. It runs in the browser and never uploads anything: open it, then drop in the video with its
`_fixations.csv` (optionally the `_gaze.csv`, the `.provenance.json` and the participant's `_event_timeline.csv`).

- step fixation by fixation or frame by frame, replay the eye movement into each fixation;
- label with the number keys (default codes: DATA, TASK, Y_AXIS, X_AXIS, TITLE, TOOLBAR, ANN, ANN_SUPPORT) and
  add a memo per fixation;
- see time per label, a transition matrix between labels, the label sequence, and which fixations fall during
  pen strokes;
- export labels, the summary and the transition matrix as CSV.

Labels are saved in the browser per video file name; use **Export labels** to keep them.

With GitHub Pages turned on for this repository, it is hosted at
`https://rainacao.github.io/pupillabs_data_analysis/tools/fixation_stepper.html`.
