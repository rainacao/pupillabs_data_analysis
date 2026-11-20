"""Per-task gaze drift correction from the fixation cross shown before each chart.

Every chart is preceded by a 5 s fixation cross. The participant is asked to look at it, so the gaze during the
cross (after `CROSS_SETTLE_S`, the time to reach it) minus the cross position is the gaze error at that moment in
the session. That error is subtracted from the gaze of the cross and of the chart that follows it (until the
chart's answer is submitted).

The cross is found directly in the world-camera image (a dark plus on the grey slide), frame by frame, so the
offset needs no screen registration of the low-texture cross slide (registering it to the screen recording slid
sideways by ~40 world px on p6). The search starts from the cross's screen position sent into the world image
through the registration of a chart frame shortly after the cross, then follows the cross backwards in time
through the cross frames.

The offset is measured and applied in normalized world-camera coordinates (`x`, `y`, bottom-left origin), the
same space as the validation-offset correction in `pupil_analysis.gaze`, so it applies to the gaze drawn on the
world camera as well as to the gaze mapped onto the screen. The input gaze is already corrected at the Pupil
Capture validations; the cross offset is the residual after that correction, so applying it replaces the
validation correction within each task window.

Two guards decide where the offset is applied (`guard_offsets`, `participant_gate`; the decision and its reason are
kept per task in the `applied` and `reason` columns of `<pid>_drift_offsets.csv`):

- per task: an offset more than MAX_DEV_PX from the participant's median offset is a tracking failure or a look
  away during the cross (p3: gaze off the monitor while the cross is on screen), not drift; that task is not
  corrected.
- per participant: if the corrected gaze is not closer to the chosen option at the answer clicks (check D, which
  does not use the crosses) than the uncorrected gaze, the participant's error is not a uniform shift that the
  cross measures, and no task is corrected.
"""

import cv2
import numpy as np
import pandas as pd

from pupil_analysis.surface import WORLD_SIZE, apply_h, distort_px

CROSS_SETTLE_S = 1.0  # hand-set: gaze reaches the cross within 1 s of its onset (same window as check B)
MIN_SAMPLES = 30  # hand-set: fewer gaze samples on frames with a detected cross -> no correction for that task
CROSS_SEARCH_PX = 80  # hand-set: search radius around the guess when not tracking, undistorted world px
CROSS_TRACK_PX = 30  # hand-set: search radius around the cross found in the neighbouring frame
CROSS_TRACK_GAP = 10  # frames: a detection this many frames away still seeds the search
CROSS_CONTRAST = 25  # hand-set: black-hat contrast of the cross against the grey slide (as aoi.LINE_CONTRAST)
CROSS_SIZE_PX = (5, 45)  # hand-set: accepted width/height of the cross's bounding box, world px
# hand-set from p2-p6 (SPEC.md): the 3 failed p3 crosses are 282-408 px from p3's median offset, every other task
# <= 146 px from its participant's; any value in between gives the same decisions
MAX_DEV_PX = 200


def is_plus(mask: np.ndarray) -> bool:
    """A filled centre and empty corners in the 3 x 3 grid of the component's box (a plus, not a blob or bar)."""
    h, w = mask.shape
    ys, xs = [0, h // 3, h - h // 3, h], [0, w // 3, w - w // 3, w]
    cell = [[mask[ys[i] : ys[i + 1], xs[j] : xs[j + 1]].mean() for j in range(3)] for i in range(3)]
    corners = max(cell[0][0], cell[0][2], cell[2][0], cell[2][2])
    return cell[1][1] > 0.4 and corners < 0.25


def find_cross(gray_ud: np.ndarray, guess: tuple[float, float], radius: float = CROSS_SEARCH_PX):
    """The fixation cross in an undistorted grey world frame: the dark plus nearest `guess` (undistorted px).

    Black-hat (dark details smaller than the kernel) within `radius` of the guess, thresholded at CROSS_CONTRAST;
    of the components whose box is CROSS_SIZE_PX, square-ish and plus-shaped, the one closest to the guess.
    Returns its box centre, or None.
    """
    h, w = gray_ud.shape
    gx, gy = guess
    pad = CROSS_SIZE_PX[1]
    x0, x1 = int(max(gx - radius - pad, 0)), int(min(gx + radius + pad, w))
    y0, y1 = int(max(gy - radius - pad, 0)), int(min(gy + radius + pad, h))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (CROSS_SIZE_PX[1], CROSS_SIZE_PX[1]))
    bw = (cv2.morphologyEx(gray_ud[y0:y1, x0:x1], cv2.MORPH_BLACKHAT, k) > CROSS_CONTRAST).astype(np.uint8)
    if not bw.any():
        return None
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw)
    best, best_d = None, np.inf
    lo, hi = CROSS_SIZE_PX
    for i in range(1, n):
        bx, by, bw_, bh_, _ = st[i]
        if not (lo <= bw_ <= hi and lo <= bh_ <= hi and 0.6 <= bw_ / bh_ <= 1.6):
            continue
        cx, cy = x0 + bx + bw_ / 2, y0 + by + bh_ / 2
        d = np.hypot(cx - gx, cy - gy)
        if d <= radius and d < best_d and is_plus(lab[by : by + bh_, bx : bx + bw_] == i):
            best, best_d = (cx, cy), d
    return best


def track_cross(grays: list[tuple[int, np.ndarray]], guess: tuple[float, float]) -> dict[int, tuple[float, float]]:
    """Cross position per frame (`grays`: (world index, undistorted grey frame), in time order).

    Walks backwards from the last frame (closest to the chart frame the guess comes from). Each frame is searched
    within CROSS_TRACK_PX of the latest detection if it is at most CROSS_TRACK_GAP frames away, else within
    CROSS_SEARCH_PX of the guess.
    """
    found: dict[int, tuple[float, float]] = {}
    last, last_i = None, None
    for i, g in reversed(grays):
        if last is not None and last_i is not None and last_i - i <= CROSS_TRACK_GAP:
            p = find_cross(g, last, CROSS_TRACK_PX)
        else:
            p = find_cross(g, guess, CROSS_SEARCH_PX)
        if p is not None:
            found[i] = p
            last, last_i = p, i
    return found


def cross_positions(world_video, video_frame: np.ndarray, timestamps: np.ndarray, windows: pd.DataFrame,
                    K: np.ndarray, D: np.ndarray) -> pd.DataFrame:  # fmt: skip
    """Detect the cross in every world frame of each window (`windows`: `cross_start`, `cross_end`, `guess_x`,
    `guess_y` in undistorted world px). Returns `world_index`, `cx`, `cy` (undistorted world px)."""
    from pupil_analysis.screen_register import undistort_maps

    mx, my = undistort_maps(K, D)
    windows = windows.sort_values("cross_start")
    wins = [(np.flatnonzero((timestamps >= w["cross_start"]) & (timestamps < w["cross_end"]) & (video_frame >= 0)),
             (w["guess_x"], w["guess_y"])) for w in windows.to_dict("records") if np.isfinite(w["guess_x"])]  # fmt: skip
    want = {int(video_frame[i]): (k, int(i)) for k, (idx, _) in enumerate(wins) for i in idx}
    grays: list[list[tuple[int, np.ndarray]]] = [[] for _ in wins]
    rows = []
    cap = cv2.VideoCapture(str(world_video))
    try:
        done = 0
        for v in range(max(want) + 1 if want else 0):
            if not cap.grab():
                break
            if v not in want:
                continue
            k, wi = want[v]
            ok, img = cap.retrieve()
            if ok:
                grays[k].append((wi, cv2.remap(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), mx, my, cv2.INTER_LINEAR)))
            # a window is complete once its last frame is read: track it and free its frames
            while done < len(wins) and (not len(wins[done][0]) or v >= int(video_frame[wins[done][0][-1]])):
                for i, (x, y) in track_cross(grays[done], wins[done][1]).items():
                    rows.append({"world_index": i, "cx": x, "cy": y})
                grays[done] = []
                done += 1
    finally:
        cap.release()
    for k in range(done, len(wins)):  # the video ended inside a window
        for i, (x, y) in track_cross(grays[k], wins[k][1]).items():
            rows.append({"world_index": i, "cx": x, "cy": y})
    return pd.DataFrame(rows, columns=["world_index", "cx", "cy"])


def screen_to_world_norm(H: np.ndarray, pts: np.ndarray, K: np.ndarray, D: np.ndarray,
                         size: tuple[int, int] = WORLD_SIZE) -> np.ndarray:  # fmt: skip
    """Screen px (N, 2) -> normalized world coordinates (N, 2; bottom-left origin) through world->screen `H`."""
    return ud_to_norm(apply_h(np.linalg.inv(H), pts), K, D, size)


def ud_to_norm(ud: np.ndarray, K: np.ndarray, D: np.ndarray, size: tuple[int, int] = WORLD_SIZE) -> np.ndarray:
    """Undistorted world px (N, 2) -> normalized world coordinates (N, 2; bottom-left origin)."""
    w, h = size
    px = distort_px(ud, K, D)
    return np.c_[px[:, 0] / w, 1 - px[:, 1] / h]


def cross_offsets(gaze: pd.DataFrame, windows: pd.DataFrame, positions: pd.DataFrame, K: np.ndarray,
                  D: np.ndarray, size: tuple[int, int] = WORLD_SIZE) -> pd.DataFrame:  # fmt: skip
    """Median gaze - cross offset per task, in normalized world coordinates.

    `gaze`: `timestamp`, `frame`, `x`, `y` (normalized). `windows`: one row per task with `cross_start`,
    `cross_end`, `chart_end` (Pupil s). `positions`: the cross per world frame (`world_index`, `cx`, `cy`,
    undistorted px; from `cross_positions`). Only gaze samples on frames with a detected cross count.

    Returns `windows` plus `n_frames` (cross frames after the settle time with the cross found), `n` (gaze
    samples used), `dx`, `dy` (NaN when `n < MIN_SAMPLES`), their size in world px (`dx_px`, `dy_px`, +y = up)
    and `spread_px` (median distance of the samples from their median, world px; large when the participant did
    not hold their gaze on the cross).
    """
    w, h = size
    pos = positions.set_index("world_index")
    norm = pd.DataFrame(ud_to_norm(pos[["cx", "cy"]].to_numpy(), K, D, size), index=pos.index, columns=["tx", "ty"])
    rows = []
    for win in windows.to_dict("records"):
        g = gaze[(gaze.timestamp >= win["cross_start"] + CROSS_SETTLE_S) & (gaze.timestamp < win["cross_end"])]
        g = g.join(norm, on="frame", how="inner")
        dd = np.c_[g.x - g.tx, g.y - g.ty]
        row = dict(win) | {"n_frames": int(g.frame.nunique()), "n": len(dd)}
        if len(dd) >= MIN_SAMPLES:
            dx, dy = np.median(dd, axis=0)
            row |= {"dx": dx, "dy": dy, "dx_px": dx * w, "dy_px": dy * h,
                    "spread_px": float(np.median(np.hypot((dd[:, 0] - dx) * w, (dd[:, 1] - dy) * h)))}  # fmt: skip
        else:
            row |= {"dx": np.nan, "dy": np.nan, "dx_px": np.nan, "dy_px": np.nan, "spread_px": np.nan}
        rows.append(row)
    return pd.DataFrame(rows)


def guard_offsets(off: pd.DataFrame, max_dev_px: float = MAX_DEV_PX) -> pd.DataFrame:
    """Per-task guard. Adds the participant's median offset (`median_dx_px`, `median_dy_px`, over the tasks with an
    offset), each task's distance from it (`dev_px`), `applied` (bool) and `reason`."""
    out = off.copy()
    mx, my = out.dx_px.median(), out.dy_px.median()
    out["median_dx_px"], out["median_dy_px"] = mx, my
    out["dev_px"] = np.hypot(out.dx_px - mx, out.dy_px - my)
    has = out.dx.notna()
    far = has & (out.dev_px > max_dev_px)
    out["applied"] = has & ~far
    out["reason"] = "applied"
    out.loc[~has, "reason"] = f"not applied: fewer than {MIN_SAMPLES} gaze samples on frames with the cross found"
    out.loc[far, "reason"] = [f"not applied: offset {d:.0f} px from the participant's median offset "
                              f"(> {max_dev_px:.0f}; tracking failure or look away)" for d in out.dev_px[far]]  # fmt: skip
    return out


def participant_gate(off: pd.DataFrame, click_before_px: float, click_after_px: float) -> tuple[pd.DataFrame, bool]:
    """Per-participant guard: keep the correction only if it lowers the median answer-click distance (check D).
    Returns the offsets (all `applied` False, with the reason, when it does not) and whether it is kept."""
    keep = bool(click_after_px < click_before_px)
    out = off.copy()
    if not keep:
        why = (f"not applied: participant gate (answer-click median {click_before_px:.0f} px without the correction, "
               f"{click_after_px:.0f} px with it)")  # fmt: skip
        out.loc[out.applied, "reason"] = why
        out["applied"] = False
    return out, keep


def apply_offsets(df: pd.DataFrame, offsets: pd.DataFrame, t_col: str = "timestamp") -> pd.DataFrame:
    """Subtract each task's cross offset from `x`, `y` for samples in [cross_start, chart_end).

    Samples outside every task window, or in a task without an offset or with `applied` False (when the column
    exists), are unchanged. Adds `drift_dx`, `drift_dy` (the offset applied; 0 where none).
    """
    out = df.copy()
    t = df[t_col].to_numpy()
    ddx, ddy = np.zeros(len(df)), np.zeros(len(df))
    use = offsets.dropna(subset=["dx", "dy"])
    if "applied" in use:
        use = use[use.applied.astype(bool)]
    for o in use.to_dict("records"):
        sel = (t >= o["cross_start"]) & (t < o["chart_end"])
        ddx[sel], ddy[sel] = o["dx"], o["dy"]
    out["x"] = df.x - ddx
    out["y"] = df.y - ddy
    out["drift_dx"], out["drift_dy"] = ddx, ddy
    return out
