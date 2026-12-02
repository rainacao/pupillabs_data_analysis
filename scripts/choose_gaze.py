"""Choose, per participant, which eye(s), offsets and smoothing the cleaned gaze uses, from measurements.

    PYTHONPATH=scripts uv run python scripts/choose_gaze.py p2 p3 p4 p5 p6
    PYTHONPATH=scripts uv run python scripts/choose_gaze.py p2 p3 p4 p5 p6 --target next

Writes `recordings/<pid>/<pid>_gaze_choice.json` (`--target answer`, default) or `<pid>_gaze_choice_next.json`
(`--target next`), read by `scripts/raw_gaze_video.py --auto-gaze [--choice next]`.

Targets (the gaze is assumed to be on it just before the press; both are always computed, one is used to choose):
- `answer`: median mapped gaze over the 0.3 s before each answer click vs the chosen option's box
  (`screen_mapping.click_check`).
- `next`: median mapped gaze over the 0.3 s before the Next press (end of the chart slide) vs the Next button's box.

Steps:
1. Eyes. Each eye's pupil samples mapped with its own monocular model (`pupil_analysis.eye_gaze`). An eye is a
   candidate if at least MIN_EYE_GOOD of its samples over the charts have confidence >= 0.8 (hand-set). Candidate
   versions: each candidate eye alone, and both if both are candidates.
2. Validation offset (`pupil_analysis.gaze`): each version with and without it.
3. Pick the version and offset with the smallest median distance to the target (15 presses).
4. Cross drift on the chosen gaze (`pupil_analysis.drift`): per-task offset to the fixation cross, the per-task
   guard, and the participant gate (kept only if it lowers the target's median distance).
5. Smoothing: a centred running median of SMOOTH_S. Applied when the chosen gaze has spikes: more than
   MAX_SPIKE_FRAC of chart samples further than SPIKE_PX from the median-filtered trace (hand-set).

The target used to choose is not an independent check of the result; the other target and the validation accuracy
(printed) are.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from screen_mapping import cached_cross, click_check, content_homographies
from sync_video import screen_content_size

from pupil_analysis.drift import apply_offsets, cross_offsets, guard_offsets, participant_gate
from pupil_analysis.eye_gaze import combine, eye_gaze
from pupil_analysis.gaze import correct_gaze, validation_offsets
from pupil_analysis.io import load_frame_lookup
from pupil_analysis.surface import load_intrinsics, map_points

ROOT = Path("recordings")
GOOD_CONF, MIN_EYE_GOOD = 0.8, 0.75
MIN_CONF, GRID_HZ = 0.6, 120
SMOOTH_S, SPIKE_PX, MAX_SPIKE_FRAC = 0.1, 20.0, 0.01


def chart_mask(t: np.ndarray, charts: pd.DataFrame) -> np.ndarray:
    m = np.zeros(len(t), bool)
    for a, b in zip(charts.start_pupil_s, charts.end_pupil_s):
        m |= (t >= a) & (t < b)
    return m


WINDOW_S = 0.3  # as screen_mapping.CLICK_WINDOW_S


def next_check(tl: pd.DataFrame, gs: pd.DataFrame, aois: pd.DataFrame) -> pd.DataFrame:
    """Per chart: median mapped gaze over WINDOW_S before the Next press (chart end) vs the Next button's box."""
    rows = []
    for e in tl[tl.event == "graph"].itertuples():
        box = aois[(aois.block == e.block) & (aois.task == e.task) & (aois.aoi == "next")]
        g = gs[(gs.timestamp >= e.end_pupil_s - WINDOW_S) & (gs.timestamp <= e.end_pupil_s)].dropna(subset=["sx"])
        if box.empty or len(g) < 5:
            continue
        x0, y0, x1, y1 = box.iloc[0][["x0", "y0", "x1", "y1"]].astype(float)
        gx, gy = float(g.sx.median()), float(g.sy.median())
        rows.append({"block": e.block, "task": e.task, "dist_px": float(np.hypot(max(x0 - gx, 0.0, gx - x1),
                                                                               max(y0 - gy, 0.0, gy - y1)))})  # fmt: skip
    return pd.DataFrame(rows, columns=["block", "task", "dist_px"])


def scores(tl, g, homs, K, D, aois) -> dict[str, float]:
    """Median distance (screen px) at the answer clicks and at the Next presses, and how many were on target."""
    gs = map_points(g, homs, K, D)
    cl, _ = click_check(tl, gs, aois)
    nx = next_check(tl, gs, aois)
    return {"answer": float(cl.dist_px.median()) if len(cl) else np.nan,
            "next": float(nx.dist_px.median()) if len(nx) else np.nan,
            "answer_on": int((cl.dist_px == 0).sum()) if len(cl) else 0, "answer_n": len(cl),
            "next_on": int((nx.dist_px == 0).sum()) if len(nx) else 0, "next_n": len(nx)}  # fmt: skip


def offsets_px(off: pd.DataFrame) -> list[list[float]]:
    return [[round(dx * 1280, 1), round(dy * 720, 1)] for dx, dy in zip(off.dx, off.dy)]


def choose(pid: str, target: str = "answer") -> dict:
    pdir = ROOT / pid
    rec = next(p.parent for p in pdir.glob("*/info.player.json"))
    tl = pd.read_csv(pdir / f"{pid}_event_timeline.csv")
    charts = tl[tl.event == "graph"]
    sync = pd.read_csv(pdir / f"{pid}_sync_check.csv").groupby("clock").fitted_offset_s.first()
    K, D = load_intrinsics(rec)
    wh = screen_content_size(pdir / f"{pid}_screen.mov")
    homs, _, _ = content_homographies(pdir, rec, tl, K, D, wh, sync["world_video"], sync["screen_recording"])
    aois = pd.read_csv(pdir / f"{pid}_aois.csv")
    ts = load_frame_lookup(rec).timestamp.to_numpy()
    eg = eye_gaze(rec, K, D)
    in_chart = chart_mask(eg.timestamp.to_numpy(), charts)
    good = {e: float((eg[in_chart & (eg.eye == e)].confidence >= GOOD_CONF).mean()) for e in (0, 1)}
    cand = [str(e) for e in (0, 1) if good[e] >= MIN_EYE_GOOD] or [str(max(good, key=lambda e: good[e]))]
    versions = cand + (["01"] if len(cand) == 2 else [])
    t0, t1 = float(eg.timestamp.min()), float(eg.timestamp.max()) + 1e-3

    def gaze_of(eyes: str, smooth_s: float) -> pd.DataFrame:
        g = combine(eg, eyes, t0, t1, MIN_CONF, GRID_HZ, smooth_s).dropna(subset=["x"])
        g["frame"] = np.clip(np.searchsorted(ts, g.timestamp.to_numpy(), side="right") - 1, 0, len(ts) - 1)
        return g

    table, best = [], None
    for eyes in versions:
        g = gaze_of(eyes, 0)
        off = validation_offsets(rec, g[g.confidence >= GOOD_CONF].reset_index(drop=True))
        for use_val in (False, True):
            gz = correct_gaze(g, off) if use_val else g
            sc = scores(tl, gz, homs, K, D, aois)
            d = sc[target]
            row = {"eyes": eyes, "validation_offset": use_val, "click_median_px": round(d, 1),
                   "scores": {k: round(v, 1) for k, v in sc.items()}, "validation_offsets_px": offsets_px(off)}  # fmt: skip
            table.append(row)
            if best is None or d < best[0]:
                best = (d, eyes, use_val, off, sc)
    assert best is not None
    click0, eyes, use_val, val_off, sc0 = best

    # cross drift on the chosen gaze
    g = gaze_of(eyes, 0)
    g = correct_gaze(g, val_off) if use_val else g
    targets, positions = cached_cross(pdir, rec, tl, homs, K, D, wh, float(sync["screen_recording"]))
    drift = guard_offsets(cross_offsets(g, targets, positions, K, D))
    sc_d = scores(tl, apply_offsets(g, drift), homs, K, D, aois)
    click_d = sc_d[target]
    drift, kept = participant_gate(drift, click0, click_d)
    final = sc_d if kept else sc0

    # smoothing: spikes against the median-filtered trace, over the charts
    raw, sm = gaze_of(eyes, 0), gaze_of(eyes, SMOOTH_S)
    j = raw.merge(sm[["timestamp", "x", "y"]], on="timestamp", suffixes=("", "_m"))
    j = j[chart_mask(j.timestamp.to_numpy(), charts)]
    dev = np.hypot((j.x - j.x_m) * 1280, (j.y - j.y_m) * 720)
    spike_frac = float((dev > SPIKE_PX).mean())
    step = float(np.nanmedian(np.hypot(np.diff(raw.x) * 1280, np.diff(raw.y) * 720)))
    smooth = spike_frac > MAX_SPIKE_FRAC

    drift_rows = drift[["block", "task", "dx", "dy", "dx_px", "dy_px", "applied", "reason"]].copy()
    drift_rows = drift_rows.astype(object).where(drift_rows.notna(), None)
    return {
        "participant": pid,
        "target": target,
        "final_scores": {k: round(v, 1) for k, v in final.items()},
        "eye_good_share": {str(k): round(v, 3) for k, v in good.items()},
        "candidate_eyes": cand,
        "versions": table,
        "chosen": {"eyes": eyes, "validation_offset": use_val, "click_median_px": round(click0, 1),
                   "validation_offsets_px_of_chosen_eyes": offsets_px(val_off)},
        "validation_offsets": val_off.to_dict("records"),
        "cross_drift": {"kept": kept, "click_median_px_with": round(click_d, 1),
                        "scores_with": {k: round(v, 1) for k, v in sc_d.items()},
                        "tasks": drift_rows.to_dict("records")},
        "smoothing": {"applied": smooth, "median_s": SMOOTH_S if smooth else 0.0,
                      "spike_share": round(spike_frac, 4), "spike_px": SPIKE_PX, "max_spike_share": MAX_SPIKE_FRAC,
                      "median_sample_step_px": round(step, 2)},
        "settings": {"good_conf": GOOD_CONF, "min_eye_good_share": MIN_EYE_GOOD, "min_conf": MIN_CONF,
                     "grid_hz": GRID_HZ},
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pids", nargs="+")
    ap.add_argument("--target", choices=["answer", "next"], default="answer",
                    help="what the gaze should be on just before the press (default: %(default)s)")  # fmt: skip
    args = ap.parse_args()
    for pid in args.pids:
        c = choose(pid, args.target)
        suffix = "" if args.target == "answer" else "_next"
        out = ROOT / pid / f"{pid}_gaze_choice{suffix}.json"
        out.write_text(json.dumps(c, indent=1, default=float))
        ch, dr, sm = c["chosen"], c["cross_drift"], c["smoothing"]
        n_drift = sum(bool(t["applied"]) for t in dr["tasks"])
        print(f"{pid}: eye good share {c['eye_good_share']} -> eyes {ch['eyes']}, validation offset "
              f"{ch['validation_offset']} (click {ch['click_median_px']} px); cross drift kept {dr['kept']} "
              f"({n_drift} tasks, click with {dr['click_median_px_with']} px); smoothing {sm['applied']} "
              f"(spikes {sm['spike_share']:.2%}, median step {sm['median_sample_step_px']} px); "
              f"final {c['final_scores']}")  # fmt: skip
        for v in c["versions"]:
            print(f"    {v}")


if __name__ == "__main__":
    main()
