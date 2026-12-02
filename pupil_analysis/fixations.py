"""Dispersion-duration fixation detection, as Pupil Player's offline fixation detector does it ("3d gaze" method).

Used to detect fixations on the same gaze a video draws (e.g. Pupil Capture's recorded gaze). Player's own
`fixations.csv` comes from Player's post-hoc gaze mapping, which can sit far from the recorded gaze.

Algorithm (Pupil `fixation_detector.detect_fixations`):
1. Keep gaze with confidence > `min_confidence`, in time order.
2. Grow a window until it spans `min_duration_s`. If its dispersion exceeds `max_dispersion_deg`, drop its first
   sample and continue.
3. Otherwise extend it with every sample up to `max_duration_s` after its start. If that is still within the
   dispersion limit, it is the fixation. If not, binary-search the longest prefix within the limit.
4. Samples after the fixation go back into the queue.

The dispersion is the largest angle between any two gaze directions (`gaze_point_3d`, from the scene camera), in
degrees. A fixation's position is the mean `norm_pos` of its samples.
"""

from collections import deque

import numpy as np
import pandas as pd


def dispersion_deg(v: np.ndarray) -> float:
    """Largest pairwise angle (degrees) between the rows of `v` (unit vectors)."""
    cos = np.clip(v @ v.T, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos.min())))


def detect_fixations(gaze: pd.DataFrame, max_dispersion_deg: float = 1.01, min_duration_s: float = 0.14,
                     max_duration_s: float = 0.30, min_confidence: float = 0.6) -> pd.DataFrame:  # fmt: skip
    """Fixations in `gaze` (`timestamp`, `x`, `y`, `confidence`, `gx`, `gy`, `gz` = gaze_point_3d).

    Returns `id`, `start`, `end` (Pupil s; end = last sample), `duration_ms`, `x`, `y` (mean norm_pos),
    `dispersion_deg`, `n`.
    """
    g = gaze[gaze.confidence > min_confidence].sort_values("timestamp")
    ts = g.timestamp.to_numpy()
    v = g[["gx", "gy", "gz"]].to_numpy(float, copy=True)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    xy = g[["x", "y"]].to_numpy(float)
    remaining = deque(range(len(g)))
    work: list[int] = []
    out = []

    def disp(idx: list[int]) -> float:
        return dispersion_deg(v[idx])

    def emit(idx: list[int]) -> None:
        out.append({"start": ts[idx[0]], "end": ts[idx[-1]], "duration_ms": (ts[idx[-1]] - ts[idx[0]]) * 1000,
                    "x": xy[idx, 0].mean(), "y": xy[idx, 1].mean(), "dispersion_deg": disp(idx), "n": len(idx)})  # fmt: skip

    while remaining:
        if len(work) < 2 or ts[work[-1]] - ts[work[0]] < min_duration_s:
            work.append(remaining.popleft())
            continue
        if disp(work) > max_dispersion_deg:
            work.pop(0)
            continue
        left = len(work)
        while remaining and ts[remaining[0]] <= ts[work[0]] + max_duration_s:
            work.append(remaining.popleft())
        if disp(work) <= max_dispersion_deg:
            emit(work)
            work = []
            continue
        right = len(work)
        while left < right - 1:
            mid = (left + right) // 2
            if disp(work[: mid + 1]) <= max_dispersion_deg:
                left = mid
            else:
                right = mid
        emit(work[:left])
        remaining.extendleft(reversed(work[left:]))
        work = []
    f = pd.DataFrame(out, columns=["start", "end", "duration_ms", "x", "y", "dispersion_deg", "n"])
    f.insert(0, "id", np.arange(len(f)))
    return f


def gaze_3d(datums: list[dict]) -> pd.DataFrame:
    """Gaze datums (`load_pldata(rec, "gaze")` or Player's mapping) as the frame `detect_fixations` takes."""
    p3 = np.array([d["gaze_point_3d"] for d in datums], float)
    return pd.DataFrame({"timestamp": [d["timestamp"] for d in datums], "x": [d["norm_pos"][0] for d in datums],
                         "y": [d["norm_pos"][1] for d in datums], "confidence": [d["confidence"] for d in datums],
                         "gx": p3[:, 0], "gy": p3[:, 1], "gz": p3[:, 2]})  # fmt: skip
