"""Build `gaze_processing_walkthrough.ipynb`: every gaze/fixation step of one next_aligned video, with the code.

    uv run --with nbformat python scripts/make_walkthrough_notebook.py
    uv run --with nbconvert --with nbformat jupyter nbconvert --to notebook --execute --inplace \\
        --ExecutePreprocessor.timeout=600 notebooks/gaze_processing_walkthrough.ipynb
"""

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Gaze and fixation processing for one video, step by step

This notebook re-runs, with the **same functions** the videos use, every transformation applied to the gaze and
fixations of one **next_aligned** video (`scripts/raw_gaze_video.py --next-align --pre-chart-s 1`). Each step shows
the source code of the function it calls, runs it, and shows the result. The last step checks that the notebook
reproduces exactly what was drawn in the rendered video (`videos_next_aligned/*_gaze.csv` and `*_fixations.csv`).

Change `PID`, `BLOCK`, `TASK` in the first code cell to check another video (it must have been rendered).

| Step | What happens | Code |
|---|---|---|
| 0 | Task times and the video window | `<pid>_event_timeline.csv`, `<pid>_sync_check.csv` |
| 1 | Each eye's pupil samples -> that eye's own gaze (Capture's monocular models) | `pupil_analysis/eye_gaze.py` |
| 2 | Choose the eye(s): most accurate at the validation markers | `pupil_analysis/gaze.py`, `scripts/raw_gaze_video.py` |
| 3 | Drop samples < 0.6 confidence, put on a 120 Hz grid, 100 ms running median (drawn dot only) | `pupil_analysis/eye_gaze.py` |
| 4 | Fixations on the unsmoothed gaze (Pupil Player's dispersion-duration method) | `pupil_analysis/fixations.py` |
| 5 | Next-button offset from the last fixation before the Next press | `pupil_analysis/next_button.py` |
| 6 | Apply the offset; map gaze and fixations onto the screen recording | `pupil_analysis/surface.py` |
| 7 | Check against the rendered video's files | |
| 8 | For comparison: fixations in the raw and AOI videos | `scripts/raw_gaze_video.py`, `scripts/sync_video.py` |
"""))

cells.append(code("""PID, BLOCK, TASK = "p4", "line", "value"   # the video to check
PRE_CHART_S, PAD = 1.0, 1.0               # video starts 1 s before the chart, ends 1 s after the Next press

import inspect
import io
import json
import os
import sys
from pathlib import Path

# run from the repository root; the scripts import each other by module name
while not Path("pyproject.toml").exists():
    os.chdir("..")
sys.path.insert(0, "scripts")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Code, Image, Markdown, display

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def show(*objs):
    \"\"\"Display the source code of functions / modules exactly as the videos run them.\"\"\"
    for o in objs:
        display(Markdown(f"**`{o.__module__}.{o.__qualname__}`** — `{os.path.relpath(inspect.getsourcefile(o))}`"))
        display(Code(inspect.getsource(o), language="python"))
"""))

cells.append(md("""## Step 0 — task times and the video window

All times are Pupil time (s). The chart starts when it appears and ends when Next is pressed (reVISit moves on).
The video covers `PRE_CHART_S` before the chart to `PAD` after the Next press."""))
cells.append(code("""pdir = Path("recordings") / PID
rec = next(p.parent for p in pdir.glob("*/info.player.json"))
timeline = pd.read_csv(pdir / f"{PID}_event_timeline.csv")
this = timeline[(timeline.block == BLOCK) & (timeline.task == TASK)]
g, c = this[this.event == "graph"].iloc[0], this[this.event == "fixation_cross"].iloc[0]
chart = (float(g.start_pupil_s), float(g.end_pupil_s))
cross = (float(c.start_pupil_s), float(c.end_pupil_s))
t_start, t_end = chart[0] - PRE_CHART_S, chart[1] + PAD
press_t = chart[1]
print(f"recording       {rec}")
print(f"fixation cross  {cross[0]:.3f} -> {cross[1]:.3f}  ({cross[1] - cross[0]:.2f} s)")
print(f"chart           {chart[0]:.3f} -> {chart[1]:.3f}  ({chart[1] - chart[0]:.2f} s); Next pressed at {press_t:.3f}")
print(f"video window    {t_start:.3f} -> {t_end:.3f}  ({t_end - t_start:.2f} s)")
display(this[["event", "start_pupil_s", "end_pupil_s", "answer", "is_correct"]])
"""))

cells.append(md("""## Step 1 — each eye's own gaze

Pupil Capture records three kinds of gaze: from both eyes (`gaze.3d.01.`) and from one eye (`gaze.3d.0.`,
`gaze.3d.1.`), switching whenever an eye's confidence drops. The three come from different models and sit ~100 px
apart, so the recorded gaze jumps. Here every pupil sample of each eye is mapped with **that eye's own monocular
model** from the calibration in force, which gives one consistent trace per eye.

Model (Pupil's `gazer_3d`): gaze point = eye-sphere centre + 500 mm × pupil normal (eye camera coordinates) →
`eye_camera_to_world_matrix` → scene camera → projected with the scene camera's intrinsics."""))
cells.append(code("""from pupil_analysis import eye_gaze as eye_gaze_module
from pupil_analysis.eye_gaze import calibrations, eye_gaze, project_norm
from pupil_analysis.surface import load_intrinsics

show(calibrations, project_norm, eye_gaze)
"""))
cells.append(code("""K, D = load_intrinsics(rec)
cals = calibrations(rec)
for t, params in cals:
    print(f"calibration at {t:.2f}: models {list(params)}")
eg = eye_gaze(rec, K, D)        # the whole recording (step 2 needs the validations)
print(f"{len(eg)} pupil samples mapped; per eye: {eg.eye.value_counts().to_dict()}")
eg.head()
"""))
cells.append(md("""**Check:** this reproduces Capture's own one-eye gaze. Every recorded `gaze.3d.0.` / `gaze.3d.1.` sample is
compared with the same pupil sample mapped here. Expected: 0 px, except

- during the in-session calibration itself (before the last calibration result), and
- degenerate samples whose gaze direction points sideways or behind the scene camera (`gz` ≤ ~1 mm): Capture
  clamps their position to ±100 image widths; here they are projected without the clamp. Both are far off-screen
  nonsense; they are listed below with their confidence (below 0.6 they are never used)."""))
cells.append(code("""from pupil_analysis.io import load_pldata

MID_CONF = 0.6
mono = [d for d in load_pldata(rec, "gaze") if d["topic"] in ("gaze.3d.0.", "gaze.3d.1.")]
m = pd.DataFrame([(d["base_data"][0]["timestamp"], d["base_data"][0]["id"], *d["norm_pos"]) for d in mono],
                 columns=["timestamp", "eye", "cx", "cy"]).merge(eg, on=["timestamp", "eye"])
m["dist_px"] = np.hypot((m.cx - m.x) * 1280, (m.cy - m.y) * 720)
after_cal = m[m.timestamp > cals[-1][0]]
off = after_cal[after_cal.dist_px > 1]
print(f"{len(m)} recorded one-eye samples; {len(after_cal)} after the last calibration: "
      f"median difference {after_cal.dist_px.median():.1e} px; {len(off)} differ by > 1 px "
      f"({int((off.confidence >= MID_CONF).sum())} of them with confidence >= {MID_CONF}, i.e. used)")
off[["timestamp", "eye", "confidence", "cx", "cy", "x", "y", "gz"]].rename(
    columns={"cx": "capture_x", "cy": "capture_y", "x": "here_x", "y": "here_y", "gz": "gaze_point_z_mm"})
"""))

cells.append(md("""## Step 2 — choose the eye(s)

1. An eye is a **candidate** if at least 75% of its samples during the charts have confidence ≥ 0.8.
2. Candidate versions: each candidate eye alone, and both averaged if both are candidates.
3. For each version, the **validation offset** at each Pupil Capture validation: the median gaze − marker
   distance while the participant looked at the markers (`pupil_analysis.gaze.validation_offsets`).
4. The version with the smallest median distance is used (`eyes_by_validation`). This does not use the answer
   clicks or the Next presses.

(The candidate list and the per-version validation offsets are stored in `<pid>_gaze_choice.json` by
`scripts/choose_gaze.py`; here they are recomputed.)"""))
cells.append(code("""from choose_gaze import GOOD_CONF, MIN_EYE_GOOD, chart_mask, offsets_px
from raw_gaze_video import EYE_GRID_HZ, MID, eyes_by_validation
from pupil_analysis.eye_gaze import combine
from pupil_analysis.gaze import validation_offsets

show(validation_offsets, eyes_by_validation)
"""))
cells.append(code("""charts = timeline[timeline.event == "graph"]
in_chart = chart_mask(eg.timestamp.to_numpy(), charts)
good = {e: float((eg[in_chart & (eg.eye == e)].confidence >= GOOD_CONF).mean()) for e in (0, 1)}
cand = [str(e) for e in (0, 1) if good[e] >= MIN_EYE_GOOD] or [str(max(good, key=lambda e: good[e]))]
versions = cand + (["01"] if len(cand) == 2 else [])
print(f"share of chart samples with confidence >= {GOOD_CONF}: eye 0 {good[0]:.1%}, eye 1 {good[1]:.1%}")
print(f"candidates (>= {MIN_EYE_GOOD:.0%}): {cand}; versions tried: {versions}")

t0, t1 = float(eg.timestamp.min()), float(eg.timestamp.max()) + 1e-3
rows = []
for eyes in versions:
    gv = combine(eg, eyes, t0, t1, MID, EYE_GRID_HZ, 0).dropna(subset=["x"])
    off = validation_offsets(rec, gv[gv.confidence >= GOOD_CONF].reset_index(drop=True))
    px = offsets_px(off)
    rows.append({"eyes": eyes, "validation_offsets_px (dx, dy)": px,
                 "median_distance_px": float(np.median([np.hypot(*p) for p in px]))})
val = pd.DataFrame(rows)
display(val)
choice = json.loads((pdir / f"{PID}_gaze_choice.json").read_text())
EYES, err = eyes_by_validation(choice)
print(f"chosen: eyes {EYES!r}   (from the stored choice: {err})")
assert EYES == val.loc[val.median_distance_px.idxmin(), "eyes"]
"""))

cells.append(md("""## Step 3 — confidence filter, common grid, smoothing

`combine` keeps the chosen eye(s)' samples with confidence ≥ 0.6, averages them per eye in 1/120 s bins, averages
the eyes present in each bin, then (for the drawn dot only) applies a centred 100 ms running median.

Two versions are built, as in the video:
- `gaze` (smoothed): what is drawn.
- `unsmoothed`: what fixations are detected on (from 1 s before the video start: the detector needs a run-in)."""))
cells.append(code("""show(combine)
"""))
cells.append(code("""from pupil_analysis.io import load_frame_lookup

world_ts = load_frame_lookup(rec).timestamp.to_numpy()


def build(smooth_s, start):
    out = combine(eg, EYES, start, t_end, MID, EYE_GRID_HZ, smooth_s).dropna(subset=["x"])
    out["frame"] = np.clip(np.searchsorted(world_ts, out.timestamp.to_numpy(), side="right") - 1, 0, len(world_ts) - 1)
    return out


gaze, unsmoothed = build(0.1, t_start), build(0.0, t_start - 1.0)
win = eg[eg.eye.isin([int(e) for e in EYES]) & (eg.timestamp >= t_start) & (eg.timestamp < t_end)]
print(f"eye(s) {EYES}: {len(win)} samples in the video window, {(win.confidence < MID).mean():.1%} below {MID} (dropped)")
print(f"on the 120 Hz grid: {len(gaze)} bins with data")

seg = (unsmoothed.timestamp >= chart[0]) & (unsmoothed.timestamp < chart[0] + 4)
sg = (gaze.timestamp >= chart[0]) & (gaze.timestamp < chart[0] + 4)
fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
for ax, col, scale, name in [(axes[0], "x", 1280, "x (world px)"), (axes[1], "y", 720, "y (world px, up)")]:
    ax.plot(unsmoothed.timestamp[seg] - chart[0], unsmoothed[col][seg] * scale, ".", ms=3, color="#999", label="unsmoothed")
    ax.plot(gaze.timestamp[sg] - chart[0], gaze[col][sg] * scale, color="#2a78d6", lw=1.5, label="100 ms median (drawn)")
    ax.set_ylabel(name)
axes[0].legend(loc="upper right")
axes[1].set_xlabel("s from chart onset (first 4 s)")
plt.tight_layout()
buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110)  # the scripts set the Agg backend: show as PNG
display(Image(buf.getvalue()))
plt.close(fig)
"""))

cells.append(md("""## Step 4 — fixations

Pupil Player's dispersion-duration method with Player's settings (from this project's Player exports):

- **dispersion** = the largest angle between any two gaze directions in the stretch (`gaze_point_3d`, from the
  scene camera) — at most **1.01°**;
- duration at least **140 ms**, at most **300 ms** (a longer steady look becomes a chain of fixations);
- samples with confidence > **0.6**;
- position = mean gaze position of the samples.

It is greedy from the start of its window (1 s before the video start here). Run on Player's own gaze, this code
finds all of Player's fixations (`scripts/check_fixation_detector.py`: 2409/2409 starts on p4)."""))
cells.append(code("""from pupil_analysis.fixations import detect_fixations, dispersion_deg
from raw_gaze_video import FIXATION_SETTINGS

print("FIXATION_SETTINGS =", FIXATION_SETTINGS)
show(dispersion_deg, detect_fixations)
"""))
cells.append(code("""fix = detect_fixations(unsmoothed, **FIXATION_SETTINGS)
fix = fix.assign(id=np.arange(1, len(fix) + 1))      # numbered from 1, as drawn
in_chart_fix = fix[(fix.start >= chart[0]) & (fix.start < chart[1])]
print(f"{len(fix)} fixations from 1 s before the video; {len(in_chart_fix)} start during the chart")
fix.assign(start_s=fix.start - chart[0]).tail(8)[["id", "start_s", "duration_ms", "x", "y", "dispersion_deg", "n"]]
"""))

cells.append(md("""## Step 5 — Next-button offset

- The Next press = the chart's end in the event timeline.
- The **last fixation that starts before the press** (no limit on how long before).
- The Next button's centre (screen-recording px, `<pid>_aois.csv`) is sent into that fixation's world-camera frame
  with the inverse of the frame's world→screen homography (cached content registration), then re-distorted.
- offset = fixation position − button position. Subtracting it puts that fixation on the button's centre. It is
  one offset for the whole task, and it replaces the validation offset and the cross drift."""))
cells.append(code("""from pupil_analysis import next_button
from pupil_analysis.next_button import last_fixation, next_offset, screen_to_norm

show(last_fixation, screen_to_norm, next_offset)
"""))
cells.append(code("""from screen_mapping import content_homographies
from sync_video import screen_content_size

sync = pd.read_csv(pdir / f"{PID}_sync_check.csv").groupby("clock").fitted_offset_s.first()
content_wh = screen_content_size(pdir / f"{PID}_screen.mov")
homs, _, _ = content_homographies(pdir, rec, timeline, K, D, content_wh, sync["world_video"], sync["screen_recording"])
aois = pd.read_csv(pdir / f"{PID}_aois.csv")
nb = aois[(aois.block == BLOCK) & (aois.task == TASK) & (aois.aoi == "next")].iloc[0]
box = (float(nb.x0), float(nb.y0), float(nb.x1), float(nb.y1))
o = next_offset(fix, press_t, box, world_ts, homs, K, D, np.inf)
last = fix[np.isclose(fix.start - press_t, o["fix_start_rel_s"])]
print(f"Next button box (screen px): {box}")
print(f"last fixation before the press: #{int(last.id.iloc[0])}, {o['fix_start_rel_s']:+.2f} s to {o['fix_end_rel_s']:+.2f} s "
      f"around the press, {o['fix_duration_ms']:.0f} ms")
print(f"offset: dx {o['dx_px']:+.1f} px, dy {o['dy_px']:+.1f} px (world camera, +y = gaze above the button)")
{k: v for k, v in o.items()}
"""))

cells.append(md("""## Step 6 — apply the offset; map onto the screen recording

The offset is subtracted from every gaze sample and fixation of the task. Gaze and fixations are then mapped from
the world camera onto the screen recording with each world frame's homography (`map_points`; frames without one —
outside the chart slides — get no screen position)."""))
cells.append(code("""from pupil_analysis.surface import map_points

show(map_points)
"""))
cells.append(code("""gaze_al = gaze.assign(x=gaze.x - o["dx"], y=gaze.y - o["dy"])
fix_al = fix.assign(x=fix.x - o["dx"], y=fix.y - o["dy"])

w_idx = np.clip(np.searchsorted(world_ts, np.arange(t_start, t_end, 1 / 60), side="right") - 1, 0, len(world_ts) - 1)
gaze_al = gaze_al[gaze_al.frame.isin(w_idx)]
homs_v = homs[homs.world_index.isin(w_idx)]
gs = map_points(gaze_al, homs_v, K, D)
print(f"{gs.sx.notna().mean():.0%} of the drawn gaze maps onto the screen")

# fixations on the screen: each at the world frame of its midpoint
mid = np.clip(np.searchsorted(world_ts, (fix_al.start + fix_al.end) / 2, side="right") - 1, 0, len(world_ts) - 1)
fs = map_points(fix_al.assign(frame=mid), homs, K, D)
fs_raw = map_points(fix.assign(frame=mid), homs, K, D)   # before the offset, for the picture
ch = (fs.start >= chart[0]) & (fs.start < chart[1])

fig, ax = plt.subplots(figsize=(11, 6.5))
a = aois[(aois.block == BLOCK) & (aois.task == TASK)]
for r in a.itertuples():
    ax.add_patch(plt.Rectangle((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0, fill=False,
                               lw=2 if r.aoi == "next" else 0.8, ec="#e34948" if r.aoi == "next" else "#aaa"))
    ax.text(r.x0, r.y0 - 8, r.aoi, fontsize=7, color="#666")
ax.plot(fs_raw.sx[ch], fs_raw.sy[ch], "o", ms=4, color="#bbb", label="fixations before the offset")
ax.plot(fs.sx[ch], fs.sy[ch], "o", ms=4, color="#2a78d6", label="fixations after the offset")
lf = fs[np.isclose(fs.start - press_t, o["fix_start_rel_s"])]
ax.plot(lf.sx, lf.sy, "*", ms=16, color="#e34948", label=f"last fixation before Next (#{int(lf.id.iloc[0])})")
ax.set_xlim(0, content_wh[0]); ax.set_ylim(content_wh[1], 0); ax.set_aspect("equal")
ax.set_title(f"{PID.upper()} {BLOCK}/{TASK}: fixations during the chart on the screen (px)")
ax.legend(loc="lower right", fontsize=8)
plt.tight_layout()
buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110)  # the scripts set the Agg backend: show as PNG
display(Image(buf.getvalue()))
plt.close(fig)
"""))

cells.append(md("""## Step 7 — check against the rendered video

The video wrote the gaze it drew (`*_gaze.csv`) and `scripts/video_fixations.py` wrote its fixations
(`*_fixations.csv`). Both should match this notebook exactly (to the files' rounding)."""))
cells.append(code("""stem = pdir / "videos_next_aligned" / f"{PID}_{BLOCK}-{TASK}_next_aligned"
vg = pd.read_csv(f"{stem}_gaze.csv")
mine = gs[["timestamp", "frame", "confidence", "x", "y", "sx", "sy"]].round(6).reset_index(drop=True)
assert len(vg) == len(mine), (len(vg), len(mine))
gdiff = {c: float(np.nanmax(np.abs(vg[c].to_numpy() - mine[c].to_numpy()))) for c in ["timestamp", "x", "y", "sx", "sy"]}
print("gaze: max |difference| per column:", gdiff)

vf = pd.read_csv(f"{stem}_fixations.csv")
mf = fix_al[(fix_al.end > t_start) & (fix_al.start < t_end)]
assert len(vf) == len(mf), (len(vf), len(mf))
fdiff = {"start_s": float(np.max(np.abs(vf.start_s - (mf.start - chart[0]).to_numpy()))),
         "duration_ms": float(np.max(np.abs(vf.duration_ms - mf.duration_ms.to_numpy()))),
         "x": float(np.max(np.abs(vf.x - mf.x.to_numpy()))), "y": float(np.max(np.abs(vf.y - mf.y.to_numpy())))}
print(f"fixations: {len(vf)} in the video, {int(vf.in_chart.sum())} during the chart; max |difference|:", fdiff)
assert max(gdiff.values()) < 1e-3 and max(fdiff.values()) < 1e-3
print("OK: the notebook reproduces the video's gaze and fixations.")
prov = json.loads(Path(f"{stem}.provenance.json").read_text())
print("title bar steps:")
for s in prov["gaze"]["correction"]["steps"]:
    print("  -", s)
"""))

cells.append(md("""## Step 8 — for comparison: the raw and AOI videos' fixations

- **raw** (`videos_raw`): the same detector on Pupil Capture's recorded gaze (mixed eyes, no corrections).
- **AOI** (`videos_aoi`, `scripts/sync_video.py`): Pupil Player's exported fixations (`exports/*/fixations.csv`),
  detected by Player on its own post-hoc gaze. The AOI corrections only move them.

Same algorithm and settings; the input gaze differs, so starts mostly agree but durations differ by ~10–20 ms and
short or borderline fixations appear in one version and not another."""))
cells.append(code("""from raw_gaze_video import raw_fixations
from sync_video import load_fixations

show(raw_fixations, load_fixations)
"""))
cells.append(code("""def chart_fix(f):
    f = f[(f.start >= chart[0]) & (f.start < chart[1])]
    return f.assign(start_s=(f.start - chart[0]).round(3), duration_ms=f.duration_ms.round(0))[["start_s", "duration_ms"]]

raw = chart_fix(raw_fixations(rec, chart[0] - 6.0, t_end))
player = chart_fix(load_fixations(rec))
aligned = chart_fix(fix_al)
summary = pd.DataFrame({
    "fixations during the chart": [len(player), len(raw), len(aligned)],
    "mean duration (ms)": [player.duration_ms.mean(), raw.duration_ms.mean(), aligned.duration_ms.mean()],
    "share of chart time fixating": [player.duration_ms.sum() / 1000 / (chart[1] - chart[0]),
                                     raw.duration_ms.sum() / 1000 / (chart[1] - chart[0]),
                                     aligned.duration_ms.sum() / 1000 / (chart[1] - chart[0])],
}, index=["AOI (Player)", "raw (recorded gaze)", "next_aligned"]).round(2)
display(summary)
first = pd.concat({"AOI": player.head(6).reset_index(drop=True), "raw": raw.head(6).reset_index(drop=True),
                   "next_aligned": aligned.head(6).reset_index(drop=True)}, axis=1)
first
"""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "notebooks/gaze_processing_walkthrough.ipynb")
print("wrote notebooks/gaze_processing_walkthrough.ipynb")
