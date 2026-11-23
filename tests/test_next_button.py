import numpy as np
import pandas as pd

from pupil_analysis.next_button import last_fixation, next_offset, screen_to_norm
from pupil_analysis.surface import apply_h, undistort_px

K = np.array([[800.0, 0, 640], [0, 800.0, 360], [0, 0, 1]])
D = np.zeros(5)


def fixations(rows):
    return pd.DataFrame(rows, columns=["start", "end", "duration_ms", "x", "y"])


def test_last_fixation_gap():
    f = fixations([[0.0, 0.2, 200, 0.1, 0.1], [1.0, 1.25, 250, 0.2, 0.2], [3.5, 3.7, 200, 0.3, 0.3]])
    got, why = last_fixation(f, 2.0, 1.0)
    assert got is not None and got.start == 1.0 and why == "ok"  # starts after the press are ignored
    got, why = last_fixation(f, 2.5, 1.0)
    assert got is None and "1.25 s" in why


def test_screen_to_norm_inverts_mapping():
    H = np.array([[2.0, 0.1, 30], [0.05, 2.2, -10], [1e-5, 0, 1]])
    norm = np.array([0.3, 0.6])
    ud = undistort_px(np.array([[norm[0] * 1280, (1 - norm[1]) * 720]]), K, D)
    screen = apply_h(H, ud)[0]
    assert np.allclose(screen_to_norm(tuple(screen), H, K, D), norm, atol=1e-6)


def test_next_offset_puts_fixation_on_button():
    H = np.eye(3)  # screen px = undistorted world px
    button = (600.0, 300.0, 700.0, 340.0)  # centre (650, 320) -> norm (650/1280, 1 - 320/720)
    f = fixations([[1.0, 1.2, 200, 0.55, 0.50]])
    homs = pd.DataFrame({"world_index": [1, 2, 3], "H": [H, H, H]})
    frame_ts = np.array([0.9, 1.05, 1.15, 1.3])
    o = next_offset(f, 1.5, button, frame_ts, homs, K, D, 1.0)
    assert o["applied"]
    assert np.isclose(f.x[0] - o["dx"], 650 / 1280) and np.isclose(f.y[0] - o["dy"], 1 - 320 / 720)
    assert np.isclose(o["dx_px"], 0.55 * 1280 - 650)
    none = next_offset(f, 1.5, button, frame_ts, homs.iloc[:0], K, D, 1.0)
    assert not none["applied"] and "homography" in none["reason"]
