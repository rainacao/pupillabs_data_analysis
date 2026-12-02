"""Pupil change before, during and after annotation periods.

An annotation period ("bout") is a run of pen strokes on one chart, merged when the next stroke starts less than
`gap_s` after the previous one ends. Around each bout:
- before: up to `pre_s` before its start;
- during: its start to its end (pen down, plus pauses shorter than `gap_s`);
- after: up to `post_s` after its end.
The before and after windows stop at the neighbouring bouts, so no window contains another bout's pen activity.
They also stay inside the analysed part of the chart, [task_from, task_end): past the light adaptation at chart
onset, and before the slide changes.
"""

import numpy as np
import pandas as pd


def merge_bouts(strokes: pd.DataFrame, gap_s: float) -> pd.DataFrame:
    """Bouts from the strokes of one chart (`start_pupil_s`, `end_pupil_s`): `start`, `end`, `n_strokes`."""
    s = strokes.sort_values("start_pupil_s")
    out: list[dict] = []
    for a, b in zip(s.start_pupil_s, s.end_pupil_s):
        if out and a - out[-1]["end"] < gap_s:
            out[-1]["end"] = max(out[-1]["end"], b)
            out[-1]["n_strokes"] += 1
        else:
            out.append({"start": a, "end": b, "n_strokes": 1})
    return pd.DataFrame(out, columns=["start", "end", "n_strokes"])


def bout_windows(bouts: pd.DataFrame, task_from: float, task_end: float, pre_s: float, post_s: float) -> pd.DataFrame:
    """Adds `before_from`, `after_to` (Pupil s) and `during_from` (the bout start, moved past `task_from`).

    before = [before_from, start), during = [during_from, end), after = [end, after_to); empty when from >= to.
    """
    b = bouts.sort_values("start").reset_index(drop=True)
    prev_end = np.r_[-np.inf, b.end.to_numpy()[:-1]]
    next_start = np.r_[b.start.to_numpy()[1:], np.inf]
    return b.assign(
        before_from=np.maximum.reduce([b.start - pre_s, prev_end, np.full(len(b), task_from)]),
        during_from=np.maximum(b.start, task_from),
        after_to=np.minimum.reduce([b.end + post_s, next_start, np.full(len(b), task_end)]),
    )


def window_mean(t: np.ndarray, v: np.ndarray, t0: float, t1: float, min_s: float, bin_s: float) -> float:
    """Mean of `v` over bins with centre `t` in [t0, t1); NaN unless at least `min_s` of bins have data."""
    sel = (t >= t0) & (t < t1) & np.isfinite(v)
    return float(v[sel].mean()) if sel.sum() * bin_s >= min_s - 1e-9 else np.nan
