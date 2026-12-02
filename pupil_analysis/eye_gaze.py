"""Per-eye gaze: each eye's pupil mapped on its own with Pupil Capture's monocular models.

Pupil Capture's recorded gaze mixes binocular samples (`gaze.3d.01.`) with monocular ones (`gaze.3d.0.`,
`gaze.3d.1.`) when an eye's pupil confidence drops. The three come from different models of the same calibration,
so the gaze jumps when the mix changes. Mapping every pupil sample of one eye with that eye's monocular model gives
one consistent trace per eye (`eye_gaze`), at the eye camera's rate.

Model (Pupil `gazer_3d`, monocular): in eye-camera coordinates, gaze point = sphere centre + `gaze_distance` x
pupil normal; it goes to scene-camera coordinates through `eye_camera_to_world_matrix` and is projected with the
scene camera's intrinsics. Calibration results are `calibration.result.v2` notifications; each pupil sample uses
the latest one before it (the earliest one before that). eye 0 = `right_model`, eye 1 = `left_model`.

`select_eyes` then keeps, per interval, the eyes good enough to use, and `combine` averages the kept eyes'
positions on a common time grid with an optional centred running median.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from pupil_analysis.io import load_pldata
from pupil_analysis.surface import WORLD_SIZE, distort_px

MODEL_KEY = {0: "right_model", 1: "left_model"}


def calibrations(rec_dir: str | Path) -> list[tuple[float, dict]]:
    """(timestamp, params) of each Gazer3D calibration result, in time order."""
    out = [(float(n["timestamp"]), n["params"]) for n in load_pldata(rec_dir, "notify")
           if n.get("subject") == "calibration.result.v2" and n.get("gazer_class_name") == "Gazer3D"]  # fmt: skip
    return sorted(out, key=lambda x: x[0])


def project_norm(p3: np.ndarray, K: np.ndarray, D: np.ndarray, size: tuple[int, int] = WORLD_SIZE) -> np.ndarray:
    """Scene-camera 3D points (N, 3) -> normalized image position (N, 2; bottom-left origin)."""
    ud = p3[:, :2] / p3[:, 2:3] * [K[0, 0], K[1, 1]] + K[:2, 2]
    px = distort_px(ud, K, D)
    return np.c_[px[:, 0] / size[0], 1 - px[:, 1] / size[1]]


def eye_gaze(rec_dir: str | Path, K: np.ndarray, D: np.ndarray, t0: float = -np.inf, t1: float = np.inf,
             size: tuple[int, int] = WORLD_SIZE) -> pd.DataFrame:  # fmt: skip
    """Monocular gaze of every 3D pupil sample in [t0, t1]: `timestamp`, `eye`, `confidence`, `x`, `y` (norm_pos),
    `gx`, `gy`, `gz` (gaze_point_3d, scene-camera mm)."""
    cals = calibrations(rec_dir)
    if not cals:
        raise ValueError("no calibration.result.v2 in notify.pldata")
    cal_t = np.array([c[0] for c in cals])
    rows = [(d["timestamp"], d["id"], d["confidence"], *d["sphere"]["center"], *d["circle_3d"]["normal"])
            for d in load_pldata(rec_dir, "pupil")
            if "3d" in d["topic"] and t0 <= d["timestamp"] <= t1 and "sphere" in d]  # fmt: skip
    p = pd.DataFrame(rows, columns=["timestamp", "eye", "confidence", "cx", "cy", "cz", "nx", "ny", "nz"])
    p = p.sort_values("timestamp").reset_index(drop=True)
    which = np.clip(np.searchsorted(cal_t, p.timestamp.to_numpy(), side="right") - 1, 0, len(cals) - 1)
    x, y = np.full(len(p), np.nan), np.full(len(p), np.nan)
    p3 = np.full((len(p), 3), np.nan)
    for k in np.unique(which):
        for eye in (0, 1):
            sel = (which == k) & (p.eye.to_numpy() == eye)
            if not sel.any():
                continue
            model = cals[k][1][MODEL_KEY[eye]]
            M = np.asarray(model["eye_camera_to_world_matrix"], float)
            c = p.loc[sel, ["cx", "cy", "cz"]].to_numpy()
            n = p.loc[sel, ["nx", "ny", "nz"]].to_numpy()
            g = c + n * float(model["gaze_distance"])
            w = g @ M[:3, :3].T + M[:3, 3]
            x[sel], y[sel] = project_norm(w, K, D, size).T
            p3[sel] = w
    return p[["timestamp", "eye", "confidence"]].assign(x=x, y=y, gx=p3[:, 0], gy=p3[:, 1], gz=p3[:, 2])


def select_eyes(eg: pd.DataFrame, intervals: pd.DataFrame, good_conf: float, min_good_frac: float) -> pd.DataFrame:
    """Per interval (`start`, `end`, plus any labels) and eye: the share of samples with confidence >= `good_conf`
    (`good_frac_0`, `good_frac_1`), and the eyes to use (`eyes`: "0", "1" or "01").

    An eye is dropped when its share is below `min_good_frac`. If both are, the better one is kept.
    """
    out = []
    for iv in intervals.to_dict("records"):
        s = eg[(eg.timestamp >= iv["start"]) & (eg.timestamp < iv["end"])]
        frac = {e: float((s[s.eye == e].confidence >= good_conf).mean()) if (s.eye == e).any() else 0.0
                for e in (0, 1)}  # fmt: skip
        keep = [e for e in (0, 1) if frac[e] >= min_good_frac] or [max(frac, key=lambda e: frac[e])]
        out.append(iv | {"good_frac_0": frac[0], "good_frac_1": frac[1], "eyes": "".join(map(str, keep))})
    return pd.DataFrame(out)


def combine(eg: pd.DataFrame, eyes: str, t0: float, t1: float, min_conf: float, grid_hz: float,
            median_s: float) -> pd.DataFrame:  # fmt: skip
    """Gaze from the eyes in `eyes` over [t0, t1): each kept eye's samples with confidence >= `min_conf`, binned on a
    `grid_hz` grid (mean per eye and bin), averaged across the kept eyes present in the bin, then a centred running
    median over `median_s` (0 = none). Bins without data stay NaN and the median skips them.

    Returns `timestamp` (bin centre), `x`, `y`, `confidence` (mean of the samples used), `n_eyes`, `eyes_present`
    ("0", "1" or "01": the kept eyes with samples in the bin; when one is missing the bin is that eye alone), and the
    unsmoothed mean `gx`, `gy`, `gz` (for fixation detection).
    """
    use = eg[eg.eye.isin([int(e) for e in eyes]) & (eg.confidence >= min_conf)
             & (eg.timestamp >= t0) & (eg.timestamp < t1)]  # fmt: skip
    dt = 1 / grid_hz
    n_bins = int(np.ceil((t1 - t0) / dt))
    b = ((use.timestamp - t0) // dt).astype(int)
    cols = ["x", "y", "confidence", "gx", "gy", "gz"]
    per_eye = use.assign(bin=b).groupby(["bin", "eye"])[cols].mean()
    present = per_eye.reset_index().groupby("bin").eye.agg(lambda e: "".join(str(int(x)) for x in sorted(e)))
    both = per_eye.groupby(level="bin")[cols].mean().assign(n_eyes=per_eye.groupby(level="bin").size(),
                                                           eyes_present=present)  # fmt: skip
    g = both.reindex(range(n_bins))
    if median_s > 0:
        w = max(1, round(median_s * grid_hz))
        for c in ("x", "y"):
            g[c] = g[c].rolling(w, center=True, min_periods=1).median()
        g.loc[both.reindex(range(n_bins)).x.isna(), ["x", "y"]] = np.nan
    g.insert(0, "timestamp", t0 + (np.arange(n_bins) + 0.5) * dt)
    return g.reset_index(drop=True)


def usable_eyes(eg: pd.DataFrame, intervals: pd.DataFrame, good_conf: float = 0.8,
                min_good_frac: float = 0.75) -> tuple[str, dict[int, float]]:  # fmt: skip
    """Eyes usable over all `intervals` pooled (`start`, `end`): those with at least `min_good_frac` of their samples
    at confidence >= `good_conf`. Neither passes -> the one with the larger share. Returns ("0" | "1" | "01", shares).
    """
    t = eg.timestamp.to_numpy()
    inside = np.zeros(len(eg), bool)
    for a, b in zip(intervals.start.to_numpy(), intervals.end.to_numpy()):
        inside |= (t >= a) & (t < b)
    s = eg[inside]
    share = {e: float((s[s.eye == e].confidence >= good_conf).mean()) if (s.eye == e).any() else 0.0 for e in (0, 1)}
    keep = [e for e in (0, 1) if share[e] >= min_good_frac] or [max(share, key=lambda e: share[e])]
    return "".join(map(str, keep)), share
