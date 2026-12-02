"""Dispersion-duration fixation detection (pupil_analysis.fixations) on synthetic gaze."""

import numpy as np
import pandas as pd

from pupil_analysis.fixations import detect_fixations, dispersion_deg


def gaze(angles_deg: np.ndarray, hz: float = 200.0, conf: float = 0.9) -> pd.DataFrame:
    """Gaze along the horizontal at the given angles (degrees), one sample per 1/hz s."""
    a = np.radians(angles_deg)
    return pd.DataFrame({"timestamp": np.arange(len(a)) / hz, "x": angles_deg / 100, "y": 0.5, "confidence": conf,
                         "gx": np.sin(a), "gy": 0.0, "gz": np.cos(a)})  # fmt: skip


def test_dispersion_deg():
    v = np.array([[0.0, 0.0, 1.0], [np.sin(np.radians(2)), 0.0, np.cos(np.radians(2))]])
    assert abs(dispersion_deg(v) - 2.0) < 1e-6


def test_two_fixations_split_by_a_jump():
    # 0.2 s at 0 deg, then 0.2 s at 10 deg: two fixations, each within 1 deg
    f = detect_fixations(gaze(np.r_[np.zeros(40), np.full(40, 10.0)]))
    assert len(f) == 2 and abs(f.x.iloc[1] - 0.1) < 1e-9
    assert f.start.iloc[1] == 40 / 200


def test_capped_at_max_duration_and_short_runs_dropped():
    f = detect_fixations(gaze(np.zeros(140)))  # 0.7 s still: fixations of at most 0.3 s
    assert (f.duration_ms <= 300 + 1e-9).all() and len(f) == 2
    assert detect_fixations(gaze(np.zeros(20))).empty  # 0.1 s < min duration
    assert detect_fixations(gaze(np.zeros(100), conf=0.5)).empty  # below the confidence floor
