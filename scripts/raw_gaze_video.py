"""Side-by-side video for one task with the raw gaze: world camera | screen recording, plus an annotation timeline.

    uv run python scripts/raw_gaze_video.py recordings/p4 line value
    scripts/render_raw_gaze_videos.sh p2 p3 p4 p5 p6      # the value-identification tasks, every participant

Writes `<participant>/videos_raw/<pid>_<block>-<task>_raw.mp4` (60 fps on the Pupil-time grid). It covers the task's
fixation cross through the end of the chart, plus `--pad` seconds each side (`--pre-chart-s N`: start N s before the chart instead). Next to it: `.provenance.json` and
`_gaze.csv`, the drawn gaze (`x`, `y` normalized world, bottom-left origin; `sx`, `sy` screen-recording px).

Gaze options (one at most):
- default: Pupil Capture's recorded gaze, no correction (`videos_raw`).
- `--corrected`: the AOI videos' corrections, validation offset + cross drift where kept (`videos_corrected`).
- `--next-correction`: one offset per task that puts the last fixation before the Next press on the Next button
  (`pupil_analysis.next_button`; the fixation must end <= NEXT_MAX_GAP_S before the press), on the raw gaze
  (`videos_next_corrected`).
- `--auto-gaze`: what `scripts/choose_gaze.py` chose for the participant (eye(s), validation offset, cross drift,
  smoothing, each only where it helped), listed in the title bar (`videos_cleaned`).
- `--eyes auto|0|1|01` (+ `--smooth-ms`, default 100): the chosen eye(s) only, each pupil sample mapped with its eye's
  monocular model, samples below 0.6 dropped, kept eyes averaged and smoothed with a centred running median
  (`pupil_analysis.eye_gaze`; `videos_eye_smoothed`). `auto` drops an eye with < 90% of samples >= 0.8 over the
  task. Fixations are detected on the same kept-eye gaze, before smoothing.

By default, unlike `scripts/sync_video.py`, the gaze is **not corrected**: Pupil Capture's recorded gaze as it is, with neither
the validation offset nor the fixation-cross drift. There is no pupil trace and no AOI band.

Fixations are detected on that same recorded gaze (`pupil_analysis.fixations`: Pupil Player's dispersion-duration
algorithm with Player's settings here, 1.01 deg, 140-300 ms, confidence > 0.6), so the rings sit on the drawn
gaze. Player's exported fixations come from its post-hoc gaze mapping, which can sit far from the recorded gaze
(median distance 41-627 world px on p2-p6, see SPEC.md). On Player's own gaze this code finds the same
fixations as Player (`scripts/check_fixation_detector.py`). Fixation numbers count from the start of each video.

Layout:
- Left: world camera.
  - Gaze samples of each frame, encoded by confidence (see below), and their mean.
  - The current fixation (yellow ring, numbered) and a list of the latest fixations.
- Right: the tablet screen recording.
  - The same gaze samples and the current fixation, mapped onto the screen through the per-frame world->screen
    homographies of `scripts/screen_mapping.py` (its cached content registration). This is geometry only and
    exists for chart frames only.
  - The chart's AOIs (`<pid>_aois.csv`), with the AOI under the mean gaze filled.
- Strip: time from chart onset, the slide, the pen state, the chosen option, the frame's gaze confidence, and the
  gazed AOI.
- Timeline: the fixation cross and chart, pen-down intervals (annotation strokes; erased strokes hatched),
  the answer click, and a moving cursor.

Gaze confidence (Pupil's 0-1 per sample) on both panels:
- >= 0.8: filled green dot. 0.8 is the floor used for the validation offsets.
- 0.6-0.8: hollow orange ring. 0.6 is the floor used for the drawn gaze and the screen mapping elsewhere.
- < 0.6: small red cross. Typically blinks or lost pupil; the position is unreliable.
- The mean ring is placed over the samples with confidence >= 0.6 and coloured by their mean confidence.
  The strip prints that mean and the share of the frame's samples below 0.6.
`--gaze-min-confidence` (default 0) drops samples below it entirely.

Sync is the same as in `sync_video.py`. The screen recording is placed with `<pid>_sync_check.csv` and delayed by
the world-camera lag. Pen, option and slide times come from `<pid>_event_timeline.csv` and are not delayed.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from screen_mapping import cached_cross, content_homographies
from sync_video import (
    FPS,
    TOP_H,
    ScreenFrames,
    WorldFrames,
    boxed_label,
    correctness,
    put,
    screen_content_size,
    slide_at,
)

from pupil_analysis.aoi import aois_from_frame, color_bgr, draw_aois, label_points
from pupil_analysis.drift import apply_offsets, cross_offsets, guard_offsets
from pupil_analysis.eye_gaze import combine, eye_gaze, select_eyes, usable_eyes
from pupil_analysis.fixations import detect_fixations, gaze_3d
from pupil_analysis.gaze import correct_gaze, smooth_gaze, validation_offsets
from pupil_analysis.io import load_frame_lookup, load_gaze, load_pldata
from pupil_analysis.next_button import next_offset
from pupil_analysis.provenance import write_record
from pupil_analysis.surface import load_intrinsics, map_points

HIGH, MID = 0.8, 0.6  # confidence levels (see the docstring)
GREEN, ORANGE, RED = (60, 200, 0), (0, 140, 255), (40, 40, 230)  # BGR
FIX_BGR = (0, 230, 255)  # yellow, as in sync_video.py
STRIP_H, TL_H, TITLE_H = 130, 120, 122
FIXATION_SETTINGS = {
    "max_dispersion_deg": 1.01,
    "min_duration_s": 0.14,
    "max_duration_s": 0.30,
    "min_confidence": 0.6,
}  # Pupil Player's, from exports/*/fixation_report.csv and the check
EYE_GOOD_CONF, EYE_MIN_GOOD_FRAC = 0.8, 0.9  # --eyes auto: drop an eye with < 90% of samples >= 0.8 (hand-set)
EYE_GRID_HZ = 120  # --eyes: common grid for the kept eyes (eye cameras run at ~124 Hz)
USABLE_MIN_FRAC = 0.75  # --usable-eyes: share of an eye's chart samples at >= EYE_GOOD_CONF (hand-set, study team)
NEXT_MAX_GAP_S = 1.0  # --next-correction: the fixation must end at most this long before the press (hand-set)


def level_color(c: float) -> tuple[int, int, int]:
    return GREEN if c >= HIGH else ORANGE if c >= MID else RED


def draw_conf_gaze(img, px: np.ndarray, conf: np.ndarray, scale: float = 1.0) -> None:
    """Gaze samples (image px) by confidence, plus the mean ring of those with confidence >= MID."""
    r = max(2, round(4 * scale))
    for (x, y), c in zip(px.astype(int), conf):
        if c >= HIGH:
            cv2.circle(img, (x, y), r, GREEN, -1, cv2.LINE_AA)
        elif c >= MID:
            cv2.circle(img, (x, y), r + 1, ORANGE, 2, cv2.LINE_AA)
        else:
            d = r + 1
            cv2.line(img, (x - d, y - d), (x + d, y + d), RED, 2, cv2.LINE_AA)
            cv2.line(img, (x - d, y + d), (x + d, y - d), RED, 2, cv2.LINE_AA)
    ok = conf >= MID
    if ok.any():
        m = px[ok].mean(axis=0).astype(int)
        col = level_color(float(conf[ok].mean()))
        cv2.circle(img, tuple(m), round(20 * scale), (255, 255, 255), 6, cv2.LINE_AA)  # halo: visible on any content
        cv2.circle(img, tuple(m), round(20 * scale), col, 3, cv2.LINE_AA)


def conf_legend(img, x0: int, y0: int) -> None:
    """Key for the confidence encoding, on a dark box."""
    w, h = 300, 112
    roi = img[y0 : y0 + h, x0 : x0 + w]
    roi[:] = (roi * 0.35).astype(np.uint8)
    put(img, "gaze confidence", (x0 + 10, y0 + 22), 0.6, (255, 255, 255), 1)
    rows = [(GREEN, f">= {HIGH}", "fill"), (ORANGE, f"{MID} - {HIGH}", "ring"), (RED, f"< {MID} (unreliable)", "x")]
    for k, (col, txt, kind) in enumerate(rows):
        cx, cy = x0 + 22, y0 + 46 + 24 * k
        if kind == "fill":
            cv2.circle(img, (cx, cy), 5, col, -1, cv2.LINE_AA)
        elif kind == "ring":
            cv2.circle(img, (cx, cy), 6, col, 2, cv2.LINE_AA)
        else:
            cv2.line(img, (cx - 5, cy - 5), (cx + 5, cy + 5), col, 2, cv2.LINE_AA)
            cv2.line(img, (cx - 5, cy + 5), (cx + 5, cy - 5), col, 2, cv2.LINE_AA)
        put(img, txt, (cx + 18, cy + 6), 0.55, (255, 255, 255), 1)


def apply_corrections(rec: Path, pdir: Path, block: str, task: str, gaze: pd.DataFrame, fixations: pd.DataFrame,
                      chart_start: float) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:  # fmt: skip
    """The corrections of the AOI videos and the screen mapping (`sync_video.py`, `screen_mapping.py`).

    1. Validation offset: median gaze - marker at each Pupil Capture validation (confidence >= 0.8), interpolated
       in time (`pupil_analysis.gaze`).
    2. Fixation-cross drift for this task, where `<pid>_drift_offsets.csv` has it applied: the per-task and
       per-participant guards turned it off for p2 and p3 (`pupil_analysis.drift`, SPEC.md).
    Fixations get the same shifts at their start time. Returns the corrected gaze, the fixations and a summary.
    """
    off = validation_offsets(rec, load_gaze(rec, min_confidence=0.8, source="recorded"))
    gaze = correct_gaze(gaze, off)
    fixations = correct_gaze(fixations, off, t_col="start")
    vdx, vdy = float(np.interp(chart_start, off.t, off.dx)) * 1280, float(np.interp(chart_start, off.t, off.dy)) * 720
    drift = pd.read_csv(pdir / f"{pdir.name}_drift_offsets.csv")
    d = drift[(drift.block == block) & (drift.task == task)]
    applied = bool(len(d)) and bool(d.applied.iloc[0])
    gaze = apply_offsets(gaze, drift)
    fixations = apply_offsets(fixations, drift, t_col="start")
    label = f"validation offset ({vdx:+.0f}, {vdy:+.0f} px)"
    if applied:
        label += f" + cross drift ({d.dx_px.iloc[0]:+.0f}, {d.dy_px.iloc[0]:+.0f} px)"
    else:
        label += ", no cross drift"
    return gaze, fixations, {
        "label": label, "validation_offset_px_at_chart_onset": [round(vdx, 1), round(vdy, 1)],
        "cross_drift_applied": applied,
        "cross_drift_px": [float(d.dx_px.iloc[0]), float(d.dy_px.iloc[0])] if applied else None,
        "cross_drift_reason": str(d.reason.iloc[0]) if len(d) and "reason" in d else None,
        "sign": "px subtracted from the gaze; +y = gaze above the target",
    }  # fmt: skip


def apply_next_correction(pdir: Path, block: str, task: str, gaze: pd.DataFrame, fixations: pd.DataFrame,
                          press_t: float, frame_ts: np.ndarray, homs: pd.DataFrame, K: np.ndarray, D: np.ndarray,
                          max_gap_s: float) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:  # fmt: skip
    """Shift the gaze so the last fixation before the Next press lands on the Next button (`pupil_analysis.next_button`).

    One offset for the whole video, on the raw gaze (no validation offset, no cross drift). Without a qualifying
    fixation the gaze is left raw and the summary says why.
    """
    a = pd.read_csv(pdir / f"{pdir.name}_aois.csv")
    nb = a[(a.block == block) & (a.task == task) & (a.aoi == "next")]
    if nb.empty:
        o: dict = {"applied": False, "reason": "no Next button AOI for this task"}
    else:
        b = nb.iloc[0]
        box = (float(b.x0), float(b.y0), float(b.x1), float(b.y1))
        o = next_offset(fixations, press_t, box, frame_ts, homs, K, D, max_gap_s) | {"next_box": list(box)}
    if o["applied"]:
        gaze = gaze.assign(x=gaze.x - o["dx"], y=gaze.y - o["dy"])
        fixations = fixations.assign(x=fixations.x - o["dx"], y=fixations.y - o["dy"])
        label = f"Next-button offset ({o['dx_px']:+.0f}, {o['dy_px']:+.0f} px)"
    else:
        label = f"NO Next-button offset ({o['reason']}); gaze is raw"
    summary = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}
    return gaze, fixations, {"label": label, "method": "next_button", "max_gap_s": max_gap_s, **summary,
                             "sign": "subtracted from the gaze; dx_px/dy_px in world px, +y = gaze above the button"}  # fmt: skip


def eye_selected_gaze(rec: Path, t_start: float, t_end: float, task_window: tuple[float, float], mode: str,
                      smooth_s: float, world_ts: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:  # fmt: skip
    """Gaze from the chosen eye(s), each mapped with its own monocular model (`pupil_analysis.eye_gaze`).

    `mode` "auto": keep the eyes with >= EYE_MIN_GOOD_FRAC of samples at confidence >= EYE_GOOD_CONF over
    `task_window` (fixation cross start -> chart end); otherwise "0", "1" or "01". Samples below MID confidence are
    dropped (not drawn, not used). Kept eyes are averaged on an EYE_GRID_HZ grid and smoothed with a centred running
    median over `smooth_s`. Fixations are detected on the unsmoothed kept-eye gaze.
    """
    K, D = load_intrinsics(rec)
    eg = eye_gaze(rec, K, D, t_start - 1.0, t_end + 1.0)
    sel = select_eyes(eg, pd.DataFrame([{"start": task_window[0], "end": task_window[1]}]), EYE_GOOD_CONF,
                      EYE_MIN_GOOD_FRAC).iloc[0]  # fmt: skip
    eyes = str(sel.eyes) if mode == "auto" else mode
    g = combine(eg, eyes, t_start, t_end, MID, EYE_GRID_HZ, smooth_s).dropna(subset=["x"])
    g["frame"] = np.clip(np.searchsorted(world_ts, g.timestamp.to_numpy(), side="right") - 1, 0, len(world_ts) - 1)
    unsmoothed = combine(eg, eyes, t_start - 1.0, t_end, MID, EYE_GRID_HZ, 0).dropna(subset=["x"])
    fix = detect_fixations(unsmoothed, **FIXATION_SETTINGS)
    fix = fix.assign(id=np.arange(1, len(fix) + 1))
    names = {"0": "eye 0 only", "1": "eye 1 only", "01": "both eyes"}
    frac = f"conf>={EYE_GOOD_CONF}: eye0 {sel.good_frac_0:.0%}, eye1 {sel.good_frac_1:.0%}"
    label = f"{names[eyes]} ({frac}), {smooth_s * 1000:.0f} ms median"
    return g, fix, {"method": "eye_select", "label": label, "mode": mode, "eyes": eyes,
                    "good_frac_eye0": round(float(sel.good_frac_0), 3), "good_frac_eye1": round(float(sel.good_frac_1), 3),
                    "auto_rule": f"keep eyes with >= {EYE_MIN_GOOD_FRAC:.0%} of samples at confidence >= {EYE_GOOD_CONF} "
                                 "over fixation cross start -> chart end",
                    "auto_choice": str(sel.eyes), "min_confidence": MID, "grid_hz": EYE_GRID_HZ,
                    "smooth_median_s": smooth_s, "offsets": "none (monocular models as calibrated)"}  # fmt: skip


def auto_gaze(rec: Path, pdir: Path, block: str, task: str, t_start: float, t_end: float,
              task_window: tuple[float, float], world_ts: np.ndarray,
              target: str = "answer") -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:  # fmt: skip
    """The cleaned gaze chosen by `scripts/choose_gaze.py` (`<pid>_gaze_choice.json`).

    Eye(s) mapped with their monocular models, samples below MID dropped; then the validation offset and this task's
    cross drift where the choice keeps them; then the running median where the choice applies smoothing.
    Fixations are detected on the same gaze before smoothing and get the same offsets.
    """
    suffix = "" if target == "answer" else f"_{target}"
    choice = json.loads((pdir / f"{pdir.name}_gaze_choice{suffix}.json").read_text())
    tname = {"answer": "the answer clicks", "next": "the Next presses"}[target]
    ch, sm, dr = choice["chosen"], choice["smoothing"], choice["cross_drift"]
    eyes = ch["eyes"]
    K, D = load_intrinsics(rec)
    eg = eye_gaze(rec, K, D, t_start - 2.0, t_end + 1.0)

    def build(smooth_s: float, t0: float) -> pd.DataFrame:
        g = combine(eg, eyes, t0, t_end, MID, EYE_GRID_HZ, smooth_s).dropna(subset=["x"])
        g["frame"] = np.clip(np.searchsorted(world_ts, g.timestamp.to_numpy(), side="right") - 1, 0, len(world_ts) - 1)
        return g

    gaze, unsmoothed = build(float(sm["median_s"]), t_start), build(0.0, t_start - 1.0)
    names = {"0": "eye 0", "1": "eye 1"}
    good = choice["eye_good_share"]
    if eyes == "01":
        steps = ["both eyes, each mapped on its own and averaged"]
    else:
        other = "1" if eyes == "0" else "0"
        why = (f"low confidence, {good[other]:.0%} of samples >= 0.8" if other not in choice["candidate_eyes"]
               else f"less accurate at {tname}")  # fmt: skip
        steps = [f"{names[eyes]} only ({names[other]} dropped: {why})"]
    steps.append(f"samples < {MID} confidence dropped")
    if ch["validation_offset"]:
        off = pd.DataFrame(choice["validation_offsets"])
        gaze, unsmoothed = correct_gaze(gaze, off), correct_gaze(unsmoothed, off)
        vdx = float(np.interp(task_window[1], off.t, off.dx)) * 1280
        vdy = float(np.interp(task_window[1], off.t, off.dy)) * 720
        steps.append(f"validation offset ({vdx:+.0f}, {vdy:+.0f} px)")
    drift_px = None
    if dr["kept"]:
        row = [t for t in dr["tasks"] if t["block"] == block and t["task"] == task]
        if row and row[0]["applied"]:
            r = row[0]
            o = pd.DataFrame([{"dx": r["dx"], "dy": r["dy"], "cross_start": task_window[0],
                               "chart_end": task_window[1], "applied": True}])  # fmt: skip
            gaze, unsmoothed = apply_offsets(gaze, o), apply_offsets(unsmoothed, o)
            drift_px = (r["dx_px"], r["dy_px"])
            steps.append(f"cross drift ({r['dx_px']:+.0f}, {r['dy_px']:+.0f} px)")
    if sm["applied"]:
        steps.append(f"smoothing: {sm['median_s'] * 1000:.0f} ms running median")
    fix = detect_fixations(unsmoothed, **FIXATION_SETTINGS)
    fix = fix.assign(id=np.arange(1, len(fix) + 1))
    if not ch["validation_offset"]:
        steps.append("no validation offset (not needed)")
    if drift_px is None:
        steps.append("no cross drift" + ("" if dr["kept"] else " (did not help)"))
    steps.append(f"chosen to fit {tname}")
    if not sm["applied"]:
        steps.append("no smoothing (not needed)")
    return gaze, fix, {"method": "auto", "label": "; ".join(steps), "steps": steps, "choice": ch,
                       "cross_drift_px": drift_px, "smoothing": sm}  # fmt: skip


def eyes_by_validation(choice: dict) -> tuple[str, dict[str, float]]:
    """The candidate eye set (`<pid>_gaze_choice.json` versions) with the smallest median gaze-marker distance at the
    Pupil Capture validations (world px). Independent of the answer clicks and the Next presses."""
    err: dict[str, float] = {}
    for v in choice["versions"]:
        err[v["eyes"]] = float(np.median([np.hypot(dx, dy) for dx, dy in v["validation_offsets_px"]]))
    return min(err, key=lambda e: err[e]), err


def next_aligned_gaze(rec: Path, pdir: Path, block: str, task: str, t_start: float, t_end: float,
                      press_t: float, world_ts: np.ndarray, homs: pd.DataFrame, K: np.ndarray,
                      D: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:  # fmt: skip
    """Cleaned gaze aligned so the task's last fixation before the Next press is on the Next button's centre.

    Eye(s): the candidate set most accurate at the validation markers (`eyes_by_validation`). Samples below MID
    dropped; 100 ms running median. Fixations are detected on the unsmoothed gaze; the last one starting before
    the press (`pupil_analysis.next_button`, no gap limit) gives one offset for the task, which replaces the
    validation offset and the cross drift.
    """
    choice = json.loads((pdir / f"{pdir.name}_gaze_choice.json").read_text())
    eyes, err = eyes_by_validation(choice)
    eg = eye_gaze(rec, K, D, t_start - 2.0, t_end + 1.0)

    def build(smooth_s: float, t0: float) -> pd.DataFrame:
        g = combine(eg, eyes, t0, t_end, MID, EYE_GRID_HZ, smooth_s).dropna(subset=["x"])
        g["frame"] = np.clip(np.searchsorted(world_ts, g.timestamp.to_numpy(), side="right") - 1, 0, len(world_ts) - 1)
        return g

    gaze, unsmoothed = build(0.1, t_start), build(0.0, t_start - 1.0)
    fix = detect_fixations(unsmoothed, **FIXATION_SETTINGS)
    fix = fix.assign(id=np.arange(1, len(fix) + 1))
    a = pd.read_csv(pdir / f"{pdir.name}_aois.csv")
    nb = a[(a.block == block) & (a.task == task) & (a.aoi == "next")].iloc[0]
    box = (float(nb.x0), float(nb.y0), float(nb.x1), float(nb.y1))
    o = next_offset(fix, press_t, box, world_ts, homs, K, D, np.inf)
    names = {"0": "eye 0 only", "1": "eye 1 only", "01": "both eyes averaged"}
    errs = ", ".join(f"{names[k].replace(' only', '').replace(' averaged', '')} {v:.0f} px" for k, v in err.items())
    steps = [f"{names[eyes]} (most accurate at the validation markers: {errs})", f"samples < {MID} confidence dropped",
             "smoothing: 100 ms running median"]  # fmt: skip
    if o["applied"]:
        gaze = gaze.assign(x=gaze.x - o["dx"], y=gaze.y - o["dy"])
        fix = fix.assign(x=fix.x - o["dx"], y=fix.y - o["dy"])
        last = fix[np.isclose(fix.start - press_t, o["fix_start_rel_s"])]
        fid = int(last.id.iloc[0]) if len(last) else -1
        steps.append(f"Next-button offset ({o['dx_px']:+.0f}, {o['dy_px']:+.0f} px) from fixation #{fid} "
                     f"({o['fix_start_rel_s']:+.2f} s to {o['fix_end_rel_s']:+.2f} s around the Next press)")  # fmt: skip
    else:
        steps.append(f"NO Next-button offset: {o['reason']}")
    steps.append("no validation offset, no cross drift (replaced by the Next-button offset)")
    summary = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}
    return gaze, fix, {"method": "next_aligned", "label": "; ".join(steps), "steps": steps, "eyes": eyes,
                       "validation_error_px": err, "next_offset": summary, "next_box": list(box)}  # fmt: skip


RECORDED_KIND = {"filtered": "filtered_smoothed", "validation": "validation_shift", "cross": "cross_shift",
                 "next": "next_shift", "validation_cross": "validation_cross_shift", "manual": "manual_shift"}  # fmt: skip


def recorded_variant_gaze(variant: str, rec: Path, pdir: Path, block: str, task: str, t_start: float, t_end: float,
                          chart: tuple[float, float], world_ts: np.ndarray, homs: pd.DataFrame, K: np.ndarray,
                          D: np.ndarray, timeline: pd.DataFrame, content_wh, screen_off: float,
                          smooth_s: float,
                          manual_px: tuple[float, float] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:  # fmt: skip
    """`--recorded`: Capture's recorded gaze (eye models mixed, as recorded), samples < MID dropped, binned at
    EYE_GRID_HZ and smoothed with a centred running median of `smooth_s`; then, unless `variant` is "filtered", ONE
    constant shift over the whole video:

    - validation: the validation offset (`pupil_analysis.gaze`, gaze >= 0.8 vs Capture's validation markers),
      interpolated at chart onset.
    - cross: this task's fixation-cross offset (`pupil_analysis.drift.cross_offsets`) measured on the recorded gaze
      >= MID, with no validation offset first. Applied even where the per-task guard would turn it off (reported).
    - next: the last fixation before the Next press moved onto the Next button's centre (`next_offset`, no gap limit).

    Fixations: `raw_fixations` on the recorded gaze (unsmoothed; the detector itself drops samples <= 0.6), shifted
    by the same offset. The shift (`shift_dx_px`, `shift_dy_px`, world px, +y = gaze was above the target) is
    subtracted from the gaze.
    """
    g = smooth_gaze(load_gaze(rec, min_confidence=0.0, source="recorded"), t_start, t_end, MID, EYE_GRID_HZ, smooth_s)
    g["frame"] = np.clip(np.searchsorted(world_ts, g.timestamp.to_numpy(), side="right") - 1, 0, len(world_ts) - 1)
    fix = raw_fixations(rec, t_start - 1.0, t_end)
    steps = ["recorded gaze (eye models mixed)", f"samples < {MID} confidence dropped",
             f"smoothing: {smooth_s * 1000:.0f} ms running median"]  # fmt: skip
    info: dict[str, Any] = {"method": f"recorded_{variant}", "min_confidence": MID, "grid_hz": EYE_GRID_HZ,
                            "smooth_median_s": smooth_s}  # fmt: skip
    dx = dy = None  # normalized world shift
    if variant == "validation":
        off = validation_offsets(rec, load_gaze(rec, min_confidence=0.8, source="recorded"))
        dx, dy = float(np.interp(chart[0], off.t, off.dx)), float(np.interp(chart[0], off.t, off.dy))
        steps.append(f"validation shift ({dx * 1280:+.0f}, {dy * 720:+.0f} px, at chart onset)")
        info["validation_offsets_px"] = [[round(a * 1280, 1), round(b * 720, 1)] for a, b in zip(off.dx, off.dy)]
        info["validation_times_rel_chart_s"] = [round(t - chart[0], 1) for t in off.t]
    elif variant == "manual":
        if manual_px is None:
            raise SystemExit("--recorded manual needs --shift DX DY (world px, +y = gaze was above the target)")
        dx, dy = manual_px[0] / 1280, manual_px[1] / 720
        steps.append(f"manual shift ({manual_px[0]:+.0f}, {manual_px[1]:+.0f} px)")
    elif variant == "validation_cross":
        off = validation_offsets(rec, load_gaze(rec, min_confidence=0.8, source="recorded"))
        vdx, vdy = float(np.interp(chart[0], off.t, off.dx)), float(np.interp(chart[0], off.t, off.dy))
        targets, positions = cached_cross(pdir, rec, timeline, homs, K, D, content_wh, screen_off)
        rg = load_gaze(rec, min_confidence=MID, source="recorded")
        all_off = guard_offsets(cross_offsets(rg.assign(x=rg.x - vdx, y=rg.y - vdy), targets, positions, K, D))
        r = all_off[(all_off.block == block) & (all_off.task == task)]
        steps.append(f"validation shift ({vdx * 1280:+.0f}, {vdy * 720:+.0f} px, at chart onset)")
        dx, dy = vdx, vdy
        info |= {"validation_shift_px": [round(vdx * 1280, 1), round(vdy * 720, 1)]}
        if r.empty or not np.isfinite(r.dx.iloc[0]):
            steps.append("NO cross shift: cross not found or too few gaze samples on it")
        else:
            o = r.iloc[0]
            dx, dy = vdx + float(o.dx), vdy + float(o.dy)
            steps.append(
                f"then fixation-cross shift on the validation-shifted gaze ({o.dx_px:+.0f}, {o.dy_px:+.0f} px)"
            )
            steps.append(f"total ({dx * 1280:+.0f}, {dy * 720:+.0f} px)")
            info |= {"cross_shift_px": [round(float(o.dx_px), 1), round(float(o.dy_px), 1)],
                     "cross_n_samples": int(o.n), "cross_spread_px": round(float(o.spread_px), 1),
                     "per_task_guard_would_apply": bool(o.applied)}  # fmt: skip
    elif variant == "cross":
        targets, positions = cached_cross(pdir, rec, timeline, homs, K, D, content_wh, screen_off)
        all_off = guard_offsets(cross_offsets(load_gaze(rec, min_confidence=MID, source="recorded"), targets,
                                              positions, K, D))  # fmt: skip
        r = all_off[(all_off.block == block) & (all_off.task == task)]
        if r.empty or not np.isfinite(r.dx.iloc[0]):
            steps.append("NO cross shift: cross not found or too few gaze samples on it")
        else:
            o = r.iloc[0]
            dx, dy = float(o.dx), float(o.dy)
            steps.append(f"fixation-cross shift ({o.dx_px:+.0f}, {o.dy_px:+.0f} px)")
            info |= {"cross_n_samples": int(o.n), "cross_spread_px": round(float(o.spread_px), 1),
                     "per_task_guard_would_apply": bool(o.applied), "per_task_guard_reason": str(o.get("reason", ""))}  # fmt: skip
    elif variant == "next":
        a = pd.read_csv(pdir / f"{pdir.name}_aois.csv")
        nb = a[(a.block == block) & (a.task == task) & (a.aoi == "next")]
        if nb.empty:
            steps.append("NO Next shift: no Next button AOI for this task")
        else:
            b = nb.iloc[0]
            box = (float(b.x0), float(b.y0), float(b.x1), float(b.y1))
            o = next_offset(fix, chart[1], box, world_ts, homs, K, D, np.inf)
            info["next_offset"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}
            if o["applied"]:
                dx, dy = float(o["dx"]), float(o["dy"])
                steps.append(f"Next-button shift ({o['dx_px']:+.0f}, {o['dy_px']:+.0f} px) from the last fixation "
                             f"({o['fix_start_rel_s']:+.2f} s to {o['fix_end_rel_s']:+.2f} s around the press)")  # fmt: skip
            else:
                steps.append(f"NO Next shift: {o['reason']}")
    if dx is not None and dy is not None:
        g = g.assign(x=g.x - dx, y=g.y - dy)
        fix = fix.assign(x=fix.x - dx, y=fix.y - dy)
    info |= {"label": "; ".join(steps), "steps": steps,
             "shift_dx_px": None if dx is None else round(dx * 1280, 1),
             "shift_dy_px": None if dy is None else round(dy * 720, 1),
             "sign": "subtracted from the gaze over the whole video; world px, +y = gaze was above the target"}  # fmt: skip
    return g, fix, info


def usable_eyes_gaze(rec: Path, timeline: pd.DataFrame, t_start: float, t_end: float, chart: tuple[float, float],
                     world_ts: np.ndarray, smooth_s: float,
                     single: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:  # fmt: skip
    """`--single-eye` (`single`): only the eye with the larger share of chart samples at confidence >= EYE_GOOD_CONF,
    otherwise as below.

    `--usable-eyes`: each eye mapped with its own monocular model (`pupil_analysis.eye_gaze`); an eye is usable if
    >= USABLE_MIN_FRAC of its samples over ALL the participant's charts have confidence >= EYE_GOOD_CONF
    (`usable_eyes`; neither -> the better one). Nothing is chosen from clicks, buttons or markers.

    Samples < MID dropped; usable eyes averaged per EYE_GRID_HZ bin; where one of two usable eyes has no sample in a
    bin, that bin is the other eye alone (`eyes_present`, counted in the summary and shown in the strip). Then a
    centred running median of `smooth_s`. No shift. Fixations on the unsmoothed gaze.
    """
    K, D = load_intrinsics(rec)
    charts = timeline[(timeline.event == "graph") & timeline.in_recording.astype(str).eq("True")]
    iv = pd.DataFrame({"start": charts.start_pupil_s, "end": charts.end_pupil_s})
    eg_all = eye_gaze(rec, K, D, float(iv.start.min()) - 1.0, float(iv.end.max()) + 1.0)
    eyes, share = usable_eyes(eg_all, iv, EYE_GOOD_CONF, USABLE_MIN_FRAC)
    if single:
        eyes = str(max(share, key=lambda e: share[e]))
    eg = eye_gaze(rec, K, D, t_start - 2.0, t_end + 1.0)
    g = combine(eg, eyes, t_start, t_end, MID, EYE_GRID_HZ, smooth_s).dropna(subset=["x"])
    g["frame"] = np.clip(np.searchsorted(world_ts, g.timestamp.to_numpy(), side="right") - 1, 0, len(world_ts) - 1)
    fix = detect_fixations(combine(eg, eyes, t_start - 1.0, t_end, MID, EYE_GRID_HZ, 0).dropna(subset=["x"]),
                           **FIXATION_SETTINGS)  # fmt: skip
    fix = fix.assign(id=np.arange(1, len(fix) + 1))
    shares = f"eye 0 {share[0]:.0%}, eye 1 {share[1]:.0%} of chart samples >= {EYE_GOOD_CONF}"
    rule = f"usable = >= {USABLE_MIN_FRAC:.0%}"
    info: dict[str, Any] = {"method": "usable_eyes", "eyes": eyes, "good_share_all_charts": share,
                            "rule": f"{rule} of the eye's samples over all charts at confidence >= {EYE_GOOD_CONF}",
                            "min_confidence": MID, "grid_hz": EYE_GRID_HZ, "smooth_median_s": smooth_s}  # fmt: skip
    if eyes == "01":
        ch = g[(g.timestamp >= chart[0]) & (g.timestamp < chart[1])]
        one = ch.eyes_present != "01"
        runs = int((one & ~one.shift(fill_value=False)).sum())
        a0, a1 = float((ch.eyes_present == "0").mean()), float((ch.eyes_present == "1").mean())
        steps = [f"both eyes usable ({shares}; {rule}), each mapped on its own and averaged",
                 (f"one eye alone where the other dropped out: {a0 + a1:.1%} of chart bins "
                  f"(eye 0 alone {a0:.1%}, eye 1 alone {a1:.1%}; {runs} episodes)")]  # fmt: skip
        info |= {"chart_bins_eye0_alone": round(a0, 4), "chart_bins_eye1_alone": round(a1, 4),
                 "chart_one_eye_episodes": runs}  # fmt: skip
    elif single:
        other = "1" if eyes == "0" else "0"
        steps = [f"EYE {eyes} ONLY: the most confident eye ({shares}); eye {other} not used"]
        info["method"] = "single_eye"
    else:
        other = "1" if eyes == "0" else "0"
        why = "not usable" if share[int(eyes)] >= USABLE_MIN_FRAC else "neither usable; the better one"
        steps = [f"eye {eyes} only ({shares}; {rule}; eye {other} {why})"]
    steps += [f"samples < {MID} confidence dropped", f"smoothing: {smooth_s * 1000:.0f} ms running median", "no shift"]
    return g, fix, info | {"label": "; ".join(steps), "steps": steps}


def title_bar(width: int, pid: str, block: str, task: str, steps: list[str]) -> np.ndarray:
    """Top bar: participant and task in large type, then the gaze correction steps applied to this video."""
    img = np.full((TITLE_H, width, 3), 40, np.uint8)
    name = f"P{int(pid.lstrip('p')):02d}" if pid.lstrip("p").isdigit() else pid
    put(img, f"{name}   {block} / {task}", (16, 42), 1.25, (255, 255, 255), 3)
    text = "gaze corrections: " + ("; ".join(steps) if steps else "none (raw recorded gaze)")
    lines, cur = [], ""
    for word in text.split(" "):  # wrap to the bar's width, at most 2 lines
        trial = f"{cur} {word}".strip()
        if cv2.getTextSize(trial, cv2.FONT_HERSHEY_SIMPLEX, 0.68, 2)[0][0] > width - 32 and cur:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    lines.append(cur)
    for k, line in enumerate(lines[:2]):
        put(img, line + (" ..." if k == 1 and len(lines) > 2 else ""), (16, 80 + 30 * k), 0.68, (225, 225, 225), 2)
    return img


def out_dir_path(pdir: Path, name: str) -> Path:
    out = pdir / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def raw_fixations(rec: Path, t0: float, t1: float) -> pd.DataFrame:
    """Fixations on the recorded gaze over [t0, t1] (Pupil s), numbered from 1."""
    g = gaze_3d([d for d in load_pldata(rec, "gaze") if t0 <= d["timestamp"] <= t1])
    f = detect_fixations(g, **FIXATION_SETTINGS)
    return f.assign(id=np.arange(1, len(f) + 1))


def draw_fixation_list(img, fixations: pd.DataFrame, t: float, onset: float, n: int = 8) -> None:
    """Box with the latest `n` fixations started by `t`; the ongoing one in yellow."""
    started = fixations[fixations.start <= t].tail(n)
    x0, y0, w, line_h = 1280 - 330, 50, 318, 26
    h = 34 + line_h * max(len(started), 1)
    roi = img[y0 : y0 + h, x0 : x0 + w]
    roi[:] = (roi * 0.35).astype(np.uint8)
    put(img, "fixations (start, duration)", (x0 + 10, y0 + 24), 0.6, (255, 255, 255), 1)
    for k, f in enumerate(started.to_dict("records")):
        ongoing = f["end"] > t
        txt = f"#{f['id']:<4} {f['start'] - onset:+6.2f} s  {f['duration_ms']:4.0f} ms" + ("  <" if ongoing else "")
        put(img, txt, (x0 + 10, y0 + 34 + line_h * (k + 1) - 6), 0.6, FIX_BGR if ongoing else (220, 220, 220),
            2 if ongoing else 1)  # fmt: skip


def draw_fixation(img, x: float, y: float, fid: int, scale: float = 1.0) -> None:
    c = (int(x), int(y))
    cv2.circle(img, c, round(34 * scale), FIX_BGR, 3, cv2.LINE_AA)
    put(img, f"#{fid}", (c[0] + round(38 * scale), c[1] - round(20 * scale)), 0.7, FIX_BGR)


def timeline_panel(width: int, t0: float, t1: float, cross: tuple[float, float], chart: tuple[float, float],
                   strokes: pd.DataFrame, picks: pd.DataFrame):  # fmt: skip
    """Static annotation timeline (BGR image) and a function mapping Pupil time to its x."""
    img = np.full((TL_H, width, 3), 255, np.uint8)
    x_l, x_r = 150, width - 30
    y_a, y_b = 34, 74  # the bar

    def to_x(t: float) -> int:
        return int(np.clip(x_l + (t - t0) / (t1 - t0) * (x_r - x_l), x_l, x_r))  # events outside the window: edge

    cv2.rectangle(img, (x_l, y_a), (x_r, y_b), (235, 235, 235), -1)
    cv2.rectangle(img, (to_x(cross[0]), y_a), (to_x(cross[1]), y_b), (205, 205, 205), -1)
    if to_x(cross[1]) - to_x(cross[0]) > 60:
        put(img, "cross", (to_x(cross[0]) + 6, y_a - 8), 0.55, (90, 90, 90), 1)
    cv2.rectangle(img, (to_x(chart[0]), y_a), (to_x(chart[1]), y_b), (250, 232, 214), -1)
    put(img, "chart", (to_x(chart[0]) + 6, y_a - 8), 0.55, (90, 90, 90), 1)
    for s in strokes.to_dict("records"):
        a, b = to_x(s["start_pupil_s"]), max(to_x(s["end_pupil_s"]), to_x(s["start_pupil_s"]) + 2)
        cv2.rectangle(img, (a, y_a + 4), (b, y_b - 4), (0, 0, 220), -1)
        if str(s.get("kept", True)) != "True":  # erased later: hatch it white
            for x in range(a - (y_b - y_a), b, 6):
                cv2.line(img, (x, y_b - 4), (x + (y_b - y_a - 8), y_a + 4), (255, 255, 255), 1)
            cv2.rectangle(img, (a, y_a + 4), (b, y_b - 4), (0, 0, 220), 1)
    for p in picks.to_dict("records"):
        x = to_x(p["start_pupil_s"])
        cv2.line(img, (x, y_a - 4), (x, y_b + 4), (148, 103, 189), 3)
    put(img, "annotation", (12, y_a + 18), 0.6, (0, 0, 0), 1)
    put(img, "timeline", (12, y_a + 38), 0.6, (0, 0, 0), 1)
    # tick labels: seconds from chart onset
    for s in range(int(np.floor(t0 - chart[0])), int(np.ceil(t1 - chart[0])) + 1):
        if s % 5 == 0 and t0 <= chart[0] + s <= t1:
            x = to_x(chart[0] + s)
            cv2.line(img, (x, y_b), (x, y_b + 6), (120, 120, 120), 1)
            put(img, f"{s:+d} s" if s else "0", (x - 14, y_b + 24), 0.5, (90, 90, 90), 1)
    n_kept = int(strokes.kept.astype(str).eq("True").sum()) if "kept" in strokes else len(strokes)
    pen_s = float((strokes.end_pupil_s - strokes.start_pupil_s).sum())
    key = (f"red = pen down ({len(strokes)} strokes, {pen_s:.1f} s total; {len(strokes) - n_kept} erased, hatched)"
           "   purple = option chosen")  # fmt: skip
    put(img, key, (x_l, TL_H - 10), 0.55, (90, 90, 90), 1)
    return img, to_x, (y_a - 10, y_b + 10)


def faststart(path: Path) -> None:
    """Move the mp4 index (moov) to the front so players show the duration and scrub bar at once.

    OpenCV writes it at the end; QuickTime copes, but browser-based players (VS Code's preview, Chrome) may not.
    """
    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found: mp4 index left at the end of the file")
        return
    tmp = path.with_name(path.stem + ".faststart.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(path), "-c", "copy", "-movflags", "+faststart", str(tmp)]
    if subprocess.run(cmd, check=False).returncode == 0:
        tmp.replace(path)
    else:
        tmp.unlink(missing_ok=True)
        print(f"ffmpeg faststart failed for {path}; file left as written")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("participant_dir", type=Path)
    ap.add_argument("block", help="chart type, e.g. area")
    ap.add_argument("task", help="task name as in the study, e.g. value or value-absolute")
    ap.add_argument("--pad", type=float, default=1.0, help="seconds before the cross and after the chart")
    ap.add_argument("--pre-chart-s", type=float,
                    help="start this many seconds before the chart instead of before the cross (e.g. 1)")  # fmt: skip
    ap.add_argument("--gaze-min-confidence", type=float, default=0.0, help="drop gaze below this (default 0: all)")
    ap.add_argument("--out-dir", help="output folder, relative to the participant folder (default videos_raw, or "
                    "videos_corrected with --corrected)")  # fmt: skip
    corr = ap.add_mutually_exclusive_group()
    corr.add_argument("--corrected", action="store_true",
                      help="apply the gaze corrections of the AOI videos (validation offset + cross drift where kept)")  # fmt: skip
    corr.add_argument("--next-correction", action="store_true",
                      help="shift the raw gaze so the last fixation before the Next press is on the Next button "
                           "(videos_next_corrected)")  # fmt: skip
    corr.add_argument("--eyes", choices=["auto", "0", "1", "01"],
                      help="gaze from the chosen eye(s) only, each eye with its own monocular model, smoothed "
                           "(videos_eye_smoothed); auto drops an eye whose confidence is poor in this task")  # fmt: skip
    corr.add_argument("--next-align", action="store_true",
                      help="cleaned gaze shifted so the last fixation before the Next press is on the Next button "
                           "(videos_next_aligned)")  # fmt: skip
    corr.add_argument("--auto-gaze", action="store_true",
                      help="the cleaned gaze chosen by scripts/choose_gaze.py: eye(s), offsets and smoothing as "
                           "needed (videos_cleaned)")  # fmt: skip
    corr.add_argument("--recorded", choices=list(RECORDED_KIND),
                      help="recorded gaze, low confidence dropped and smoothed, then one shift: none (filtered), "
                           "validation, cross or next")  # fmt: skip
    corr.add_argument("--usable-eyes", action="store_true",
                      help="eye(s) with >= 75%% of chart samples at confidence >= 0.8, averaged if both, smoothed, "
                           "no shift")  # fmt: skip
    corr.add_argument(
        "--single-eye",
        action="store_true",
        help="only the eye with more chart samples at confidence >= 0.8, smoothed, no shift",
    )
    ap.add_argument("--shift", type=float, nargs=2, metavar=("DX", "DY"),
                    help="shift in world px subtracted from the gaze (+y = gaze was above); with --recorded manual on version 2's "
                         "gaze, otherwise on top of the chosen gaze mode")  # fmt: skip
    ap.add_argument("--next-shift", action="store_true",
                    help="after the chosen gaze mode: shift so its last fixation before the Next press is on the "
                         "Next button's centre (no gap limit)")  # fmt: skip
    ap.add_argument(
        "--fixations-csv",
        action="store_true",
        help="also write <video>_fixations.csv (the fixations drawn, times from chart onset)",
    )
    ap.add_argument("--choice", choices=["answer", "next"], default="answer",
                    help="with --auto-gaze: the choice fitted to the answer clicks or to the Next presses "
                         "(videos_cleaned or videos_cleaned_next)")  # fmt: skip
    ap.add_argument("--smooth-ms", type=float, default=100.0, help="with --eyes: running-median window (ms)")
    args = ap.parse_args()
    kind = ("corrected" if args.corrected else "next_corrected" if args.next_correction else
            "eye_smoothed" if args.eyes else "cleaned" if args.auto_gaze else "raw")  # fmt: skip
    if args.auto_gaze and args.choice != "answer":
        kind = f"cleaned_{args.choice}"
    if args.next_align:
        kind = "next_aligned"
    if args.recorded:
        kind = RECORDED_KIND[args.recorded]
        if args.recorded == "manual" and args.shift:
            kind = f"manual_shift_{args.shift[0]:+.0f}_{args.shift[1]:+.0f}"
    if args.usable_eyes:
        kind = "usable_eyes"
    if args.single_eye:
        kind = "single_eye"
    if args.next_shift:
        kind = f"{kind}_next_shift"
    if args.shift and args.recorded != "manual":
        kind = f"{kind}_shift_{args.shift[0]:+.0f}_{args.shift[1]:+.0f}"
    args.out_dir = args.out_dir or f"videos_{kind}"
    pdir: Path = args.participant_dir
    pid = pdir.name
    rec = next(p.parent for p in pdir.glob("*/info.player.json"))
    timeline = pd.read_csv(pdir / f"{pid}_event_timeline.csv")
    sync = pd.read_csv(pdir / f"{pid}_sync_check.csv").groupby("clock").fitted_offset_s.first()
    screen_off, world_lag = sync["screen_recording"], sync["world_video"]

    this = timeline[(timeline.block == args.block) & (timeline.task == args.task)]
    graph, cross = this[this.event == "graph"], this[this.event == "fixation_cross"]
    if graph.empty:
        raise SystemExit(f"{args.block}/{args.task} not in {pid}_event_timeline.csv")
    g = graph.iloc[0]
    chart = (float(g.start_pupil_s), float(g.end_pupil_s))
    cross_t = (
        (float(cross.start_pupil_s.iloc[0]), float(cross.end_pupil_s.iloc[0])) if len(cross) else (chart[0], chart[0])
    )
    strokes = this[this.event == "annotation_stroke"]
    picks = this[this.event == "answer_select"]

    t_start = chart[0] - args.pre_chart_s if args.pre_chart_s is not None else cross_t[0] - args.pad
    t_end = chart[1] + args.pad
    T = np.arange(t_start, t_end, 1 / FPS)
    world_ts = load_frame_lookup(rec).timestamp.to_numpy()
    w_idx = np.clip(np.searchsorted(world_ts, T, side="right") - 1, 0, len(world_ts) - 1)

    # raw recorded gaze, every confidence (no validation offset, no drift)
    gaze = load_gaze(rec, min_confidence=args.gaze_min_confidence, source="recorded")
    gaze = gaze[gaze.frame.isin(w_idx)]
    fixations = raw_fixations(rec, t_start - 1.0, t_end)
    correction: dict[str, Any] = {}
    if args.eyes:
        gaze, fixations, correction = eye_selected_gaze(rec, t_start, t_end, (cross_t[0], chart[1]), args.eyes,
                                                        args.smooth_ms / 1000, world_ts)  # fmt: skip
        gaze = gaze[gaze.frame.isin(w_idx)]
        print(f"gaze: {correction['label']}")
    if args.auto_gaze:
        gaze, fixations, correction = auto_gaze(rec, pdir, args.block, args.task, t_start, t_end,
                                                (cross_t[0], chart[1]), world_ts, args.choice)  # fmt: skip
        gaze = gaze[gaze.frame.isin(w_idx)]
        print(f"gaze: {correction['label']}")
    if args.corrected:
        gaze, fixations, correction = apply_corrections(rec, pdir, args.block, args.task, gaze, fixations, chart[0])
        print(f"correction: {correction['label']}")
    # mapped onto the screen with the cached content registration (geometry only)
    screen_video = pdir / f"{pid}_screen.mov"
    content_wh = screen_content_size(screen_video)
    K, D = load_intrinsics(rec)
    homs, _, reg_info = content_homographies(pdir, rec, timeline, K, D, content_wh, world_lag, screen_off)
    if args.next_align:
        gaze, fixations, correction = next_aligned_gaze(rec, pdir, args.block, args.task, t_start, t_end, chart[1],
                                                        world_ts, homs, K, D)  # fmt: skip
        gaze = gaze[gaze.frame.isin(w_idx)]
        print(f"gaze: {correction['label']}")
    if args.next_correction:
        gaze, fixations, correction = apply_next_correction(pdir, args.block, args.task, gaze, fixations, chart[1],
                                                            world_ts, homs, K, D, NEXT_MAX_GAP_S)  # fmt: skip
        print(f"correction: {correction['label']}")
    if args.recorded:
        gaze, fixations, correction = recorded_variant_gaze(
            args.recorded, rec, pdir, args.block, args.task, t_start, t_end, chart, world_ts, homs, K, D, timeline,
            content_wh, screen_off, args.smooth_ms / 1000, tuple(args.shift) if args.shift else None)  # fmt: skip
        gaze = gaze[gaze.frame.isin(w_idx)]
        print(f"gaze: {correction['label']}")
    if args.usable_eyes or args.single_eye:
        gaze, fixations, correction = usable_eyes_gaze(rec, timeline, t_start, t_end, chart, world_ts,
                                                       args.smooth_ms / 1000, args.single_eye)  # fmt: skip
        gaze = gaze[gaze.frame.isin(w_idx)]
        print(f"gaze: {correction['label']}")
    if args.next_shift:  # Next-button shift on top of the chosen gaze mode, from its own fixations
        a = pd.read_csv(pdir / f"{pid}_aois.csv")
        nb = a[(a.block == args.block) & (a.task == args.task) & (a.aoi == "next")]
        if nb.empty:
            o: dict = {"applied": False, "reason": "no Next button AOI for this task"}
        else:
            b = nb.iloc[0]
            o = next_offset(fixations, chart[1], (float(b.x0), float(b.y0), float(b.x1), float(b.y1)), world_ts, homs,
                            K, D, np.inf)  # fmt: skip
        if o["applied"]:
            gaze = gaze.assign(x=gaze.x - o["dx"], y=gaze.y - o["dy"])
            fixations = fixations.assign(x=fixations.x - o["dx"], y=fixations.y - o["dy"])
            step = (f"Next-button shift ({o['dx_px']:+.0f}, {o['dy_px']:+.0f} px) from the last fixation "
                    f"({o['fix_start_rel_s']:+.2f} s to {o['fix_end_rel_s']:+.2f} s around the press)")  # fmt: skip
        else:
            step = f"NO Next shift: {o['reason']}"
        raw_steps: Any = correction.get("steps") or [correction.get("label", "")]
        steps_ns = [*(str(x) for x in list(raw_steps) if x and x != "no shift"), step]
        correction = {**correction, "steps": steps_ns, "label": "; ".join(steps_ns),
                      "next_offset": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()},
                      "shift_dx_px": round(o["dx_px"], 1) if o["applied"] else None,
                      "shift_dy_px": round(o["dy_px"], 1) if o["applied"] else None}  # fmt: skip
        print(f"gaze: {correction['label']}")
    if args.shift and args.recorded != "manual":  # a manual shift on top of any other gaze mode
        sdx, sdy = args.shift[0] / 1280, args.shift[1] / 720
        gaze = gaze.assign(x=gaze.x - sdx, y=gaze.y - sdy)
        fixations = fixations.assign(x=fixations.x - sdx, y=fixations.y - sdy)
        step = f"manual shift ({args.shift[0]:+.0f}, {args.shift[1]:+.0f} px)"
        raw_prev: Any = correction.get("steps") or [correction.get("label", "")]
        prev = [str(x) for x in list(raw_prev) if x and x != "no shift"]
        steps_all = [*prev, step]
        correction = {**correction, "steps": steps_all, "label": "; ".join(steps_all)}
        correction |= {"shift_dx_px": args.shift[0], "shift_dy_px": args.shift[1]}
        print(f"gaze: {correction['label']}")
    if args.fixations_csv:
        f = fixations[(fixations.end > t_start) & (fixations.start < t_end)]
        pd.DataFrame({"id": f.id.astype(int), "start_pupil_s": f.start, "start_s": f.start - chart[0],
                      "end_s": f.end - chart[0], "duration_ms": f.duration_ms, "x": f.x, "y": f.y,
                      "in_chart": (f.start >= chart[0]) & (f.start < chart[1])}).round(4).to_csv(
            out_dir_path(pdir, args.out_dir) / f"{pid}_{args.block}-{args.task}_{kind}_fixations.csv", index=False)  # fmt: skip
    homs = homs[homs.world_index.isin(w_idx)]
    gaze = map_points(gaze, homs, K, D)
    gaze_csv = out_dir_path(pdir, args.out_dir) / f"{pid}_{args.block}-{args.task}_{kind}_gaze.csv"
    cols = ["timestamp", "frame", "confidence", "x", "y", "sx", "sy"] + (
        ["eyes_present"] if args.usable_eyes or args.single_eye else []
    )
    gaze[cols].round(6).to_csv(gaze_csv, index=False)
    screen_w = round(content_wh[0] / content_wh[1] * TOP_H / 2) * 2
    scale = TOP_H / content_wh[1]
    by_frame = {int(d.frame.iloc[0]): d for _, d in gaze.groupby("frame")}
    hom_frames = set(homs.world_index.astype(int))

    aois_path = pdir / f"{pid}_aois.csv"
    aois = []
    if aois_path.exists():
        a = pd.read_csv(aois_path)
        aois = aois_from_frame(a[(a.block == args.block) & (a.task == args.task)])
    print(f"{len(gaze)} gaze samples ({(gaze.confidence < MID).mean():.0%} below {MID}), "
          f"{gaze.sx.notna().mean():.0%} mapped to the screen; {len(fixations)} fixations; {len(aois)} AOIs")  # fmt: skip

    width = 1280 + screen_w
    tl_img, to_x, (ty0, ty1) = timeline_panel(width, t_start, t_end, cross_t, chart, strokes, picks)
    frame_h = TOP_H + STRIP_H + TL_H
    out_dir = out_dir_path(pdir, args.out_dir)
    out = out_dir / f"{pid}_{args.block}-{args.task}_{kind}.mp4"
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter.fourcc(*"avc1"), FPS, (width, TITLE_H + frame_h))
    raw_steps: Any = correction.get("steps") or ([correction["label"]] if correction else [])
    steps: list[str] = [str(x) for x in list(raw_steps)]
    title = title_bar(width, pid, args.block, args.task, steps)
    world = WorldFrames(rec)
    screen = ScreenFrames(screen_video, t_start - world_lag + screen_off, len(T), (screen_w, TOP_H), content_wh)
    try:
        for i, t in enumerate(T):
            r = t - chart[0]
            wi = int(w_idx[i])
            frame = np.full((frame_h, width, 3), 255, np.uint8)
            d = by_frame.get(wi)
            cur_fix = fixations[(fixations.start <= t) & (fixations.end > t)]

            wf = world.get(wi)
            wf = wf.copy() if wf is not None else np.full((720, 1280, 3), 128, np.uint8)
            if d is not None:
                draw_conf_gaze(wf, np.c_[d.x * 1280, (1 - d.y) * 720], d.confidence.to_numpy())
            for f in cur_fix.to_dict("records"):
                draw_fixation(wf, f["x"] * 1280, (1 - f["y"]) * 720, f["id"])
            draw_fixation_list(wf, fixations, t, chart[0])
            conf_legend(wf, 12, 720 - 124)
            frame[:TOP_H, :1280] = wf

            sf = screen.next()
            on_chart = chart[0] <= t - world_lag < chart[1]  # the delayed screen panel shows the chart
            cur_aoi = None
            dm = d[d.sx.notna()] if d is not None else None
            ok = dm[dm.confidence >= MID] if dm is not None else None
            if aois and ok is not None and len(ok) and chart[0] <= t < chart[1]:
                cur_aoi = str(label_points(np.array([ok.sx.mean()]), np.array([ok.sy.mean()]), aois, content_wh)[0])
            if aois and on_chart:
                draw_aois(sf, aois, scale, highlight=cur_aoi, labels=True)
            if dm is not None and len(dm):
                draw_conf_gaze(sf, np.c_[dm.sx, dm.sy] * scale, dm.confidence.to_numpy(), 0.8)
            if len(cur_fix) and wi in hom_frames:
                fx = map_points(cur_fix.assign(frame=wi), homs, K, D)
                for f in fx.dropna(subset=["sx"]).to_dict("records"):
                    draw_fixation(sf, f["sx"] * scale, f["sy"] * scale, f["id"], 0.8)
            frame[:TOP_H, 1280:] = sf
            world_note = f"corrected gaze: {correction['label']}" if correction else "raw gaze, no correction"
            if correction.get("method") in ("auto", "next_aligned"):
                world_note = "cleaned gaze (steps above)"
            if str(correction.get("method", "")).startswith("recorded_") or correction.get("method") in (
                "usable_eyes",
                "single_eye",
            ):
                world_note = "gaze: steps in the title bar"
            if correction.get("method") == "single_eye":
                world_note = f"gaze: EYE {correction['eyes']} ONLY (most confident)"
            if correction.get("method") == "eye_select":
                world_note = f"gaze: {correction['label']}"
            if correction.get("method") == "next_button":
                world_note = correction["label"] if correction.get("applied") else f"raw gaze: {correction['label']}"
            boxed_label(frame, f"world camera + {world_note}  (frame {wi})", (12, 30))
            boxed_label(
                frame, f"screen recording + {kind} gaze mapped" + (" + AOIs" if aois else ""), (1292, TOP_H - 16)
            )

            # strip
            y0 = TOP_H
            put(frame, f"t = {r:+6.2f} s from chart onset", (16, y0 + 40), 0.9)
            put(frame, slide_at(t, timeline), (430, y0 + 40), 0.9)
            active = strokes[(strokes.start_pupil_s <= t) & (strokes.end_pupil_s > t)]
            if len(active):
                cv2.circle(frame, (1150, y0 + 32), 12, (0, 0, 220), -1)
                put(frame, f"PEN DOWN - stroke {int(active.stroke_n.iloc[0])}", (1172, y0 + 42), 0.9, (0, 0, 220))
            else:
                put(frame, f"pen up ({len(strokes)} stroke(s) in this task)", (1150, y0 + 42), 0.7, (120, 120, 120))
            chosen = picks[picks.start_pupil_s <= t]
            if len(chosen):
                c = chosen.iloc[-1]
                fresh = t - c.start_pupil_s < 1.0
                txt = (f"OPTION CHOSEN: {c.answer} ({correctness(c.is_correct)})" if fresh else
                       f"chosen at {c.start_pupil_s - chart[0]:+.2f} s: {c.answer} ({correctness(c.is_correct)})")  # fmt: skip
                put(frame, txt, (1640, y0 + 42), 0.8 if fresh else 0.7, (148, 103, 189) if fresh else (120, 120, 120))
            if d is not None and len(d):
                cf = d.confidence.to_numpy()
                good = cf[cf >= MID]
                mean_txt = f"{good.mean():.2f}" if len(good) else "--"
                col = level_color(float(good.mean())) if len(good) else RED
                cv2.circle(frame, (28, y0 + 92), 10, col, -1, cv2.LINE_AA)
                put(frame, f"gaze confidence {mean_txt}  ({len(cf)} samples, {np.mean(cf < MID):.0%} below {MID})",
                    (48, y0 + 100), 0.8)  # fmt: skip
                if correction.get("method") == "single_eye":
                    put(frame, f"eye {correction['eyes']} only", (760, y0 + 100), 0.8, (0, 110, 220))
                elif correction.get("eyes") == "01" and "eyes_present" in d:
                    ep = str(d.eyes_present.mode().iloc[0])
                    txt, col = (("both eyes", (90, 90, 90)) if ep == "01" else
                                (f"eye {ep} only (eye {1 - int(ep)} dropped out)", (0, 110, 220)))  # fmt: skip
                    put(frame, txt, (760, y0 + 100), 0.8, col)
            else:
                put(frame, "gaze confidence: no samples in this frame", (16, y0 + 100), 0.8, (120, 120, 120))
            if aois:
                if cur_aoi is None:
                    put(frame, "gaze AOI: -- (chart slide only)", (1150, y0 + 100), 0.8, (120, 120, 120))
                else:
                    known = cur_aoi in {x.name for x in aois} or cur_aoi in ("other", "off_screen")
                    if known:
                        cv2.rectangle(frame, (1150, y0 + 80), (1174, y0 + 104), color_bgr(cur_aoi), -1)
                    tag = " (chosen option)" if any(x.name == cur_aoi and x.chosen for x in aois) else ""
                    put(frame, f"gaze AOI: {cur_aoi.replace('_', ' ')}{tag}", (1186, y0 + 100), 0.8)

            frame[TOP_H + STRIP_H :] = tl_img
            cx = to_x(t)
            cv2.line(frame, (cx, TOP_H + STRIP_H + ty0), (cx, TOP_H + STRIP_H + ty1), (0, 0, 0), 2)
            writer.write(np.vstack([title, frame]))
    finally:
        writer.release()
        world.close()
        screen.close()
    faststart(out)
    print(f"wrote {out} ({len(T)} frames, {len(T) / FPS:.1f} s)")

    sync_params_path = pdir / f"{pid}_sync_params.json"
    write_record(
        out.with_suffix(".provenance.json"),
        {
            "video": out,
            "task": {"block": args.block, "task": args.task, "chart_pupil_s": chart, "fixation_cross_pupil_s": cross_t},
            "window": {"start_pupil_s": t_start, "end_pupil_s": t_end, "pad_s": args.pad, "fps": FPS, "frames": len(T)},
            "gaze": {"source": ("per-eye monocular mapping of pupil.pldata (pupil_analysis.eye_gaze)"
                                if args.eyes or args.auto_gaze or args.next_align or args.usable_eyes or args.single_eye
                                else "recorded (Pupil Capture gaze.pldata)"), "corrected": bool(correction),
                     "correction": correction or None,
                     "min_confidence": args.gaze_min_confidence,
                     "confidence_levels": {"filled green": f">= {HIGH}", "orange ring": f"{MID}-{HIGH}",
                                           "red cross": f"< {MID}"},
                     "mean_ring": f"mean of the frame's samples with confidence >= {MID}"},
            "fixations": {"how": "pupil_analysis.fixations.detect_fixations on the recorded gaze (uncorrected), "
                                 "from 1 s before the video start; with --corrected / --next-correction, each fixation "
                                 "is shifted by the correction at its start", "settings": FIXATION_SETTINGS},
            "screen_mapping": {"how": "per-frame homographies from the cached content registration "
                                      "(screen_mapping.content_homographies); no gaze offsets",
                               "registration": reg_info},
            "aois": str(aois_path) if aois else None,
            "shifts_applied": {"screen_recording": {"screen_time = pupil_time + offset_s": screen_off,
                                                    "extra_delay_s": world_lag}},
            "sync_params": json.loads(sync_params_path.read_text()) if sync_params_path.exists() else None,
        },
    )  # fmt: skip


if __name__ == "__main__":
    main()
