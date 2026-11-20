"""Per-task drift correction from the fixation cross (pupil_analysis.drift), on synthetic geometry."""

import cv2
import numpy as np
import pandas as pd

from pupil_analysis.drift import (
    CROSS_SETTLE_S,
    MAX_DEV_PX,
    MIN_SAMPLES,
    apply_offsets,
    cross_offsets,
    find_cross,
    guard_offsets,
    participant_gate,
    screen_to_world_norm,
    track_cross,
)
from pupil_analysis.surface import apply_h, map_points

K = np.array([[800.0, 0, 640], [0, 800.0, 360], [0, 0, 1]])
D = np.array([-0.3, 0.1, 0.0, 0.0, 0.0])
H = np.array([[3.0, 0.1, -200], [0.05, 3.0, -100], [1e-5, 2e-5, 1.0]])  # undistorted world px -> screen px
HOMS = pd.DataFrame({"world_index": [0, 1], "H": [H, H], "n_tags": [0, 0], "tags": ["t", "t"]})
TARGET = (1900.0, 1080.0)
WIN = pd.DataFrame([{"block": "area", "task": "value", "cross_start": 0.0, "cross_end": 5.0, "chart_end": 20.0,
                     "target_x": TARGET[0], "target_y": TARGET[1]}])  # fmt: skip


def test_screen_to_world_norm_round_trip():
    pts = np.array([[100.0, 200.0], [1900.0, 1080.0], [3500.0, 2000.0]])
    xy = screen_to_world_norm(H, pts, K, D)
    df = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "frame": 0})
    back = map_points(df, HOMS, K, D)
    np.testing.assert_allclose(back[["sx", "sy"]].to_numpy(), pts, atol=0.05)


CROSS_UD = apply_h(np.linalg.inv(H), np.array([TARGET]))[0]  # where the cross is in the (undistorted) world image
POSITIONS = pd.DataFrame({"world_index": [0, 1], "cx": CROSS_UD[0], "cy": CROSS_UD[1]})


def gaze_on_cross(offset, n=200, outliers=0.2, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 5, n, endpoint=False)
    xy = screen_to_world_norm(H, np.array([TARGET]), K, D)[0] + offset + rng.normal(0, 0.002, (n, 2))
    k = int(outliers * n)
    xy[:k] = rng.uniform(0.1, 0.9, (k, 2))  # glances away (before settling and later)
    rng.shuffle(xy)
    return pd.DataFrame({"timestamp": t, "frame": (t > 2.5).astype(int), "x": xy[:, 0], "y": xy[:, 1]})


def test_cross_offset_recovers_known_offset_and_correction_lands_on_cross():
    g = gaze_on_cross(np.array([0.02, -0.03]))
    off = cross_offsets(g, WIN, POSITIONS, K, D)
    assert off.n.iloc[0] == (g.timestamp >= CROSS_SETTLE_S).sum()
    np.testing.assert_allclose(off[["dx", "dy"]].to_numpy()[0], [0.02, -0.03], atol=0.002)
    fixed = map_points(apply_offsets(g, off), HOMS, K, D)
    on = fixed[fixed.timestamp >= CROSS_SETTLE_S]
    assert np.hypot(on.sx.median() - TARGET[0], on.sy.median() - TARGET[1]) < 15


def test_apply_offsets_only_inside_the_task_window():
    g = pd.DataFrame({"timestamp": [-1.0, 0.5, 19.9, 20.0], "x": 0.5, "y": 0.5})
    off = WIN.assign(dx=0.1, dy=-0.2)
    out = apply_offsets(g, off)
    np.testing.assert_allclose(out.x, [0.5, 0.4, 0.4, 0.5])
    np.testing.assert_allclose(out.y, [0.5, 0.7, 0.7, 0.5])


def test_too_few_samples_gives_no_correction():
    g = gaze_on_cross(np.zeros(2), n=MIN_SAMPLES)  # only 80% fall after the settle time
    off = cross_offsets(g, WIN, POSITIONS, K, D)
    assert off.dx.isna().all()
    out = apply_offsets(g, off)
    np.testing.assert_allclose(out[["x", "y"]], g[["x", "y"]])


def slide(cross_at=None, blob_at=None):
    img = np.full((720, 1280), 120, np.uint8)
    if cross_at is not None:
        x, y = cross_at
        cv2.rectangle(img, (x - 8, y - 2), (x + 8, y + 2), 30, -1)
        cv2.rectangle(img, (x - 2, y - 8), (x + 2, y + 8), 30, -1)
    if blob_at is not None:
        x, y = blob_at
        cv2.rectangle(img, (x - 8, y - 8), (x + 8, y + 8), 30, -1)  # a filled square: not a plus
    return cv2.GaussianBlur(img, (3, 3), 0)


def test_find_cross_finds_the_plus_and_ignores_square_blobs():
    img = slide(cross_at=(640, 360), blob_at=(600, 350))
    p = find_cross(img, (610, 350))
    assert p is not None and np.hypot(p[0] - 640.5, p[1] - 360.5) < 1.5
    assert find_cross(slide(blob_at=(600, 350)), (610, 350)) is None
    assert find_cross(slide(cross_at=(640, 360)), (400, 360)) is None  # outside the search radius


def test_track_cross_follows_a_moving_cross_beyond_the_search_radius():
    # the cross drifts 12 px per frame; the guess is right only for the last frame
    xs = [500 + 12 * k for k in range(15)]
    frames = [(k, slide(cross_at=(x, 360))) for k, x in enumerate(xs)]
    found = track_cross(frames, (xs[-1], 360))
    assert sorted(found) == list(range(15))
    assert abs(found[0][0] - (xs[0] + 0.5)) < 1.5


def offsets_table(dx_px, w=1280, h=720):
    """One task per offset (world px; NaN = not measured), back to back in time."""
    dx_px = np.asarray(dx_px, float)
    n = len(dx_px)
    return pd.DataFrame({"block": "area", "task": [f"t{i}" for i in range(n)], "cross_start": 30.0 * np.arange(n),
                         "chart_end": 30.0 * np.arange(n) + 20, "dx": dx_px / w, "dy": 0.0, "dx_px": dx_px,
                         "dy_px": 0.0})  # fmt: skip


def test_guard_skips_offsets_far_from_the_participant_median():
    off = guard_offsets(offsets_table([10, 20, 30, 40, 30 + MAX_DEV_PX + 50, np.nan]))
    assert off.applied.tolist() == [True, True, True, True, False, False]
    assert off.median_dx_px.iloc[0] == 30
    assert off.reason.iloc[4].startswith("not applied: offset") and off.reason.iloc[5].startswith("not applied: fewer")
    g = pd.DataFrame({"timestamp": [5.0, 125.0], "x": 0.5, "y": 0.5})  # in task t0 (applied), t4 (skipped)
    out = apply_offsets(g, off)
    np.testing.assert_allclose(out.x, [0.5 - 10 / 1280, 0.5])


def test_participant_gate_turns_everything_off_unless_the_click_check_improves():
    off = guard_offsets(offsets_table([10, 20, 30]))
    kept, keep = participant_gate(off, click_before_px=100, click_after_px=50)
    assert keep and kept.applied.all()
    dropped, keep = participant_gate(off, click_before_px=100, click_after_px=100)
    assert not keep and not dropped.applied.any()
    assert dropped.reason.str.contains("participant gate").all()
    g = pd.DataFrame({"timestamp": [5.0], "x": 0.5, "y": 0.5})
    np.testing.assert_allclose(apply_offsets(g, dropped).x, [0.5])
