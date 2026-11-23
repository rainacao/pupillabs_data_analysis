"""Gaze offset from the last fixation before the Next press: assume it was on the Next button.

Per task, a single offset in normalized world coordinates:
1. The Next press is the end of the chart slide (`graph` end in the event timeline: reVISit advances on Next).
2. The last fixation that starts before the press, if it ends at most `max_gap_s` before it.
3. The Next button's centre (screen-recording px, `<pid>_aois.csv`) is mapped into that fixation's world frame with
   the inverse of the frame's world->screen homography, then distorted back to the camera image.
4. offset = fixation position - button position. Subtracting it puts that fixation on the button's centre.

Unlike the validation offset and the cross drift (`pupil_analysis.gaze`, `pupil_analysis.drift`), the reference is
an assumption about where the participant looked, not a shown target.
"""

import numpy as np
import pandas as pd

from pupil_analysis.drift import ud_to_norm
from pupil_analysis.surface import WORLD_SIZE, apply_h


def last_fixation(fixations: pd.DataFrame, press_t: float, max_gap_s: float) -> tuple[pd.Series | None, str]:
    """The last fixation starting before `press_t` and ending no more than `max_gap_s` before it, and why not."""
    before = fixations[fixations.start < press_t]
    if before.empty:
        return None, "no fixation before the press"
    f = before.sort_values("start").iloc[-1]
    gap = press_t - float(f.end)
    if gap > max_gap_s:
        return None, f"last fixation ends {gap:.2f} s before the press (> {max_gap_s:g} s)"
    return f, "ok"


def screen_to_norm(pt: tuple[float, float], H: np.ndarray, K: np.ndarray, D: np.ndarray,
                   size: tuple[int, int] = WORLD_SIZE) -> np.ndarray:  # fmt: skip
    """Screen-recording px -> normalized world position (bottom-left origin), through the inverse of `H`."""
    ud = apply_h(np.linalg.inv(H), np.array([pt], float))
    return ud_to_norm(ud, K, D, size)[0]


def next_offset(fixations: pd.DataFrame, press_t: float, button: tuple[float, float, float, float],
                frame_ts: np.ndarray, homs: pd.DataFrame, K: np.ndarray, D: np.ndarray, max_gap_s: float,
                size: tuple[int, int] = WORLD_SIZE) -> dict:  # fmt: skip
    """Offset (`dx`, `dy` normalized; `dx_px`, `dy_px` world px, +y up) from the last fixation before `press_t`.

    `button`: (x0, y0, x1, y1) screen px. `frame_ts`: world frame timestamps. `homs`: `world_index`, `H`.
    The fixation's frame is the world frame at its midpoint; without a homography there, the nearest frame
    with one, within the fixation. `applied` is False (with `reason`) when no fixation or homography qualifies.
    """
    w, h = size
    out: dict = {"applied": False, "dx": np.nan, "dy": np.nan, "dx_px": np.nan, "dy_px": np.nan}
    f, why = last_fixation(fixations, press_t, max_gap_s)
    if f is None:
        return out | {"reason": why}
    out |= {"fix_start_rel_s": float(f.start) - press_t, "fix_end_rel_s": float(f.end) - press_t,
            "fix_duration_ms": float(f.duration_ms), "fix_x": float(f.x), "fix_y": float(f.y)}  # fmt: skip
    i0 = int(np.searchsorted(frame_ts, f.start, side="right") - 1)
    i1 = int(np.searchsorted(frame_ts, f.end, side="right") - 1)
    mid = int(np.searchsorted(frame_ts, (f.start + f.end) / 2, side="right") - 1)
    have = homs.world_index.to_numpy()
    cand = have[(have >= i0) & (have <= i1)]
    if len(cand) == 0:
        return out | {"reason": "no screen homography during the fixation"}
    frame = int(cand[np.argmin(np.abs(cand - mid))])
    H = homs.set_index("world_index").H.at[frame]
    cx, cy = (button[0] + button[2]) / 2, (button[1] + button[3]) / 2
    bx, by = screen_to_norm((cx, cy), H, K, D, size)
    dx, dy = float(f.x) - bx, float(f.y) - by
    return out | {"applied": True, "reason": "applied", "frame": frame, "button_x": bx, "button_y": by,
                  "dx": dx, "dy": dy, "dx_px": dx * w, "dy_px": dy * h}  # fmt: skip
