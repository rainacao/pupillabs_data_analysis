"""Gaze accuracy offsets measured at Pupil Capture validations, and their correction.

During a validation, Pupil Capture shows markers and logs where each one was detected in the
world image (`validation.data` notifications, `ref_list`). The gaze at those moments should land
on the marker, so `gaze - marker` is the mapping's offset at that point in the session.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from pupil_analysis.io import load_pldata


def validation_offsets(rec_dir: str | Path, gaze: pd.DataFrame, max_dt: float = 0.02) -> pd.DataFrame:
    """Median gaze - marker offset per validation, in normalized world coordinates.

    `gaze` needs `timestamp`, `x`, `y` (norm_pos). Each marker sample is paired with the nearest
    gaze sample within `max_dt` s. Columns: `t` (validation mid-time, Pupil s), `dx`, `dy`, `n`.
    """
    gt, gx, gy = gaze.timestamp.to_numpy(), gaze.x.to_numpy(), gaze.y.to_numpy()
    rows = []
    for note in load_pldata(rec_dir, "notify"):
        if note.get("subject") != "validation.data":
            continue
        ref = note["ref_list"]
        rt = np.array([r["timestamp"] for r in ref])
        rx = np.array([r["norm_pos"][0] for r in ref])
        ry = np.array([r["norm_pos"][1] for r in ref])
        i = np.clip(np.searchsorted(gt, rt), 1, len(gt) - 1)
        j = np.where(np.abs(gt[i - 1] - rt) < np.abs(gt[i] - rt), i - 1, i)
        ok = np.abs(gt[j] - rt) <= max_dt
        if ok.sum() == 0:
            continue
        rows.append(
            {
                "t": float(np.median(rt)),
                "dx": float(np.median(gx[j][ok] - rx[ok])),
                "dy": float(np.median(gy[j][ok] - ry[ok])),
                "n": int(ok.sum()),
            }
        )
    return pd.DataFrame(rows, columns=["t", "dx", "dy", "n"]).sort_values("t").reset_index(drop=True)


def correct_gaze(df: pd.DataFrame, offsets: pd.DataFrame, t_col: str = "timestamp") -> pd.DataFrame:
    """Subtract the validation offset from `x`, `y`, interpolated linearly in time between validations.

    Before the first / after the last validation, that validation's offset is used.
    """
    if offsets.empty:
        return df
    t = df[t_col].to_numpy()
    out = df.copy()
    out["x"] = df.x - np.interp(t, offsets.t, offsets.dx)
    out["y"] = df.y - np.interp(t, offsets.t, offsets.dy)
    return out


def smooth_gaze(df: pd.DataFrame, t0: float, t1: float, min_conf: float, grid_hz: float,
                median_s: float) -> pd.DataFrame:  # fmt: skip
    """Recorded gaze over [t0, t1): samples below `min_conf` dropped, the rest averaged per bin of a `grid_hz` grid,
    then a centred running median over `median_s` (0 = none). Bins without samples are dropped (not filled).

    Returns `timestamp` (bin centre), `x`, `y`, `confidence` (mean of the samples in the bin), `n` (samples).
    The eye models are not separated: a bin mixes whatever samples the recorded stream has in it.
    """
    use = df[(df.confidence >= min_conf) & (df.timestamp >= t0) & (df.timestamp < t1)]
    dt = 1 / grid_hz
    n_bins = int(np.ceil((t1 - t0) / dt))
    b = ((use.timestamp - t0) // dt).astype(int)
    per = use.assign(bin=b).groupby("bin")[["x", "y", "confidence"]].mean().assign(n=use.groupby(b).size())
    g = per.reindex(range(n_bins))
    has = g.x.notna()
    if median_s > 0:
        w = max(1, round(median_s * grid_hz))
        for c in ("x", "y"):
            g[c] = g[c].rolling(w, center=True, min_periods=1).median()
    g.insert(0, "timestamp", t0 + (np.arange(n_bins) + 0.5) * dt)
    return g[has.to_numpy()].reset_index(drop=True)
