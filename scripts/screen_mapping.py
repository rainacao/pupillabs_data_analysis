"""Map gaze onto the tablet screen recording via the AprilTags on the tablet bezel, and check the mapping.

    uv run python scripts/screen_mapping.py recordings/p1

Steps (see `pupil_analysis.surface`):
1. Tags 4-7: Pupil Player's detections (`exports/*/surfaces/marker_detections.csv`), filled in with OpenCV's
   detector where Player missed one (cached in `<pid>_tags_opencv.csv`). Corners are undistorted with
   `world.intrinsics`.
2. A fixed model of the 16 tag corners in a common plane, from frames that see all four tags.
3. The display: during Pupil Capture's validation markers the whole screen is white, so the display is the
   bright quadrilateral in the world image. Its corners are measured in every such frame, mapped into
   the tag plane and median-combined, then sent to the screen recording's content corners
   (2386 x 1668 px above the letterbox). This makes the tag model a table of screen-recording px.
4. Per world frame (>= 2 tags): the camera pose relative to the tablet (PnP with the calibrated camera;
   screen px are a metric frame of the plane), giving a homography from undistorted world px to screen px.
   `--method homography` fits a free 8-DOF homography instead; it extrapolates badly when only the two
   right-hand tags are visible (p1: up to 205 px at the far marker).
5. Gaze: Pupil Capture's recorded gaze, offset-corrected at the validations (`pupil_analysis.gaze`), mapped
   per sample.

Checks:
- Geometry only: Pupil Capture logs where each validation marker was detected in the world image
  (`validation.data` ref_list). Mapped to the screen, it should land on the marker's centre in the screen
  recording. Gaze is not involved.
- End to end: mapped gaze during each fixation cross vs the cross's position in the screen recording.

Writes `<pid>_gaze_screen.csv`, `<pid>_screen_mapping_check.csv`, `<pid>_screen_mapping.json`
(model, display corners, check summary, provenance) and `<pid>_screen_mapping_check.png`.
"""

import argparse
import subprocess
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sync_video import screen_content_size

from pupil_analysis.drift import (
    CROSS_SETTLE_S,
    MAX_DEV_PX,
    MIN_SAMPLES,
    apply_offsets,
    cross_offsets,
    cross_positions,
    guard_offsets,
    participant_gate,
)
from pupil_analysis.gaze import correct_gaze, validation_offsets
from pupil_analysis.io import load_frame_lookup, load_gaze, load_pldata, timestamps_to_frames
from pupil_analysis.provenance import write_record
from pupil_analysis.screen_register import plausible, register_frames, track_frames_parallel
from pupil_analysis.surface import (
    apply_h,
    detect_tags_opencv,
    display_quad,
    fit_tag_model,
    frame_homographies,
    frame_poses,
    load_intrinsics,
    load_player_tags,
    map_points,
    merge_tags,
    model_to_screen,
    undistorted_corners,
)

MIN_TAGS = 2
MIN_ECC = 0.0  # content registration: accepted ECC correlation (set from the p1 comparison with tags)
GUESS_AFTER_S = 0.5  # drift correction: chart frame used to predict where the cross was (hand-set)
CLICK_WINDOW_S = 0.3  # check D: gaze window before an answer click (hand-set)
DISPLAY_MIN_TAGS = 3  # frames used to locate the display corners


def screen_gray(video: Path, start_s: float, dur_s: float, fps: float, content_wh, scale: int = 2) -> np.ndarray:
    """Grey frames of the screen-recording content at `fps` from `start_s`, downscaled by `scale`."""
    w, h = content_wh[0] // scale, content_wh[1] // scale
    vf = f"fps={fps},crop={content_wh[0]}:{content_wh[1]}:0:0,scale={w}:{h}"
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start_s:.4f}", "-t", f"{dur_s:.4f}", "-i", str(video), "-an",
           "-vf", vf, "-pix_fmt", "gray", "-f", "rawvideo", "-"]  # fmt: skip
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w)


def dark_blob_centre(g: np.ndarray, thresh: int = 60, min_area: int = 50, top: int = 0) -> tuple[float, float] | None:
    """Centroid of the largest dark connected component below row `top` (in g's px)."""
    bw = (g < thresh).astype(np.uint8)
    bw[:top] = 0
    n, _, stats, cent = cv2.connectedComponentsWithStats(bw)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (float(cent[k][0]), float(cent[k][1])) if stats[k, cv2.CC_STAT_AREA] >= min_area else None


def cross_targets(timeline: pd.DataFrame, video: Path, screen_wh, screen_off: float) -> pd.DataFrame:
    """The fixation cross before each chart: its screen position and the task window it corrects.

    The cross is the largest dark blob in the screen frame 1 s after the cross onset, below the menu/tool bars.
    Columns: block, task, cross_start, cross_end, chart_start, chart_end (Pupil s), target_x, target_y (screen px).
    """
    ev = timeline[timeline.in_recording.astype(str).eq("True")]
    charts = ev[ev.event == "graph"]
    rows = []
    for c in ev[ev.event == "fixation_cross"].itertuples():
        chart = charts[(charts.block == c.block) & (charts.task == c.task) & (charts.start_pupil_s >= c.start_pupil_s)]
        g0 = screen_gray(video, c.start_pupil_s + screen_off + 1.0, 0.1, 10, screen_wh)[0]
        cent = dark_blob_centre(g0, thresh=40, top=150)
        if cent is None or chart.empty:
            continue
        rows.append({"block": c.block, "task": c.task, "cross_start": c.start_pupil_s, "cross_end": c.end_pupil_s,
                     "chart_start": chart.start_pupil_s.iloc[0], "chart_end": chart.end_pupil_s.iloc[0],
                     "target_x": cent[0] * 2, "target_y": cent[1] * 2})  # fmt: skip
    return pd.DataFrame(rows)


def find_cross(rec: Path, lookup: pd.DataFrame, homs: pd.DataFrame, targets: pd.DataFrame, K: np.ndarray,
               D: np.ndarray) -> pd.DataFrame:  # fmt: skip
    """The fixation cross in each world frame of each task's cross window (`pupil_analysis.drift.cross_positions`).

    The search starts at the cross sent into the world image through a chart frame GUESS_AFTER_S into the chart (the
    first chart frames still show the cross: world-camera lag). Returns `world_index`, `cx`, `cy` (undistorted px).
    """
    ts = lookup.timestamp.to_numpy()
    hom_t = ts[homs.world_index.to_numpy()]
    guesses = []
    for w in targets.to_dict("records"):
        k = np.flatnonzero(hom_t >= w["chart_start"] + GUESS_AFTER_S)
        H = homs.H.iloc[k[0]] if len(k) and hom_t[k[0]] < w["chart_end"] else None
        guesses.append(apply_h(np.linalg.inv(H), np.array([[w["target_x"], w["target_y"]]]))[0]
                       if H is not None else (np.nan, np.nan))  # fmt: skip
    targets = targets.assign(guess_x=[g[0] for g in guesses], guess_y=[g[1] for g in guesses])
    print("finding the fixation cross in the world video ...")
    return cross_positions(rec / "world.mp4", lookup.video_frame.to_numpy(), ts, targets, K, D)


def cached_cross(pdir: Path, rec: Path, timeline: pd.DataFrame, homs: pd.DataFrame, K: np.ndarray, D: np.ndarray,
                 screen_wh, screen_off: float) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """(`cross_targets`, cross positions), the positions cached in `<pid>_cross_positions.csv`."""
    targets = cross_targets(timeline, pdir / f"{pdir.name}_screen.mov", screen_wh, screen_off)
    cache = pdir / f"{pdir.name}_cross_positions.csv"
    if cache.exists():
        return targets, pd.read_csv(cache)
    positions = find_cross(rec, load_frame_lookup(rec), homs, targets, K, D)
    positions.to_csv(cache, index=False)
    return targets, positions


def click_check(timeline: pd.DataFrame, gs: pd.DataFrame, aois: pd.DataFrame, x: str = "sx", y: str = "sy"):
    """Check D: per answer click, the median mapped gaze over CLICK_WINDOW_S before it vs the chosen option's box.

    The click time is reVISit's answer_select (between mousedown and mouseup, SPEC.md).
    """
    rows = []
    for e in timeline[timeline.event == "answer_select"].itertuples():
        box = aois[(aois.block == e.block) & (aois.task == e.task) & aois.chosen.astype(str).eq("True")]
        g = gs[(gs.timestamp >= e.start_pupil_s - CLICK_WINDOW_S) & (gs.timestamp <= e.start_pupil_s)]
        g = g.dropna(subset=[x])
        if box.empty or len(g) < 5:
            continue
        x0, y0, x1, y1 = box.iloc[0][["x0", "y0", "x1", "y1"]].astype(float)
        gx, gy = float(g[x].median()), float(g[y].median())
        dx, dy = max(x0 - gx, 0.0, gx - x1), max(y0 - gy, 0.0, gy - y1)
        rows.append({"block": e.block, "task": e.task, "n": len(g), "gaze_x": gx, "gaze_y": gy,
                     "option_box": [x0, y0, x1, y1], "dist_px": float(np.hypot(dx, dy))})  # fmt: skip
    cl = pd.DataFrame(rows)
    summary = {}
    if len(cl):
        summary = {"n": len(cl), "on_chosen_option": round(float((cl.dist_px == 0).mean()), 3),
                   "median_dist_px": round(float(cl.dist_px.median()), 1),
                   "max_dist_px": round(float(cl.dist_px.max()), 1), "window_s": CLICK_WINDOW_S,
                   "how": "median mapped gaze over the window before the click; distance to the chosen option's "
                          "band (0 = inside)"}  # fmt: skip
    return cl, summary


def tag_homographies(pdir: Path, rec: Path, timeline: pd.DataFrame, K: np.ndarray, D: np.ndarray, screen_wh,
                     method: str = "pose", redetect: bool = False) -> tuple[pd.DataFrame, dict]:  # fmt: skip
    """Per-frame homographies (undistorted world px -> screen content px) from the bezel AprilTags (steps 1-4).

    Returns the table (`world_index`, `H`, `n_tags`, `tags`) and a provenance dict.
    """
    pid = pdir.name

    # 1. tags
    cache = pdir / f"{pid}_tags_opencv.csv"
    if redetect or not cache.exists():
        print("detecting tags with OpenCV ...")
        detect_tags_opencv(rec).to_csv(cache, index=False)
    tags = merge_tags(load_player_tags(rec), pd.read_csv(cache))
    tags_ud = undistorted_corners(tags, K, D)
    n_per = tags.groupby("world_index").size()
    print(f"tags: {len(tags)} detections in {len(n_per)} frames "
          f"({(tags.source == 'opencv').sum()} filled in by OpenCV)")  # fmt: skip

    # 2. tag model (plane coordinates)
    model = fit_tag_model(tags_ud)
    homs_plane = frame_homographies(tags_ud, model, MIN_TAGS).set_index("world_index")

    # 3. display corners during the validation markers (screen all white)
    lookup = load_frame_lookup(rec)
    vm = timeline[(timeline.event == "validation_markers") & timeline.in_recording]
    cand = [f for a, b in zip(vm.start_world_frame, vm.end_world_frame) for f in range(int(a), int(b) + 1)
            if f in homs_plane.index and homs_plane.at[f, "n_tags"] >= DISPLAY_MIN_TAGS]  # fmt: skip
    video_frame = lookup.video_frame.to_numpy()
    want = {int(video_frame[f]): f for f in cand if video_frame[f] >= 0}
    quads = []
    cap = cv2.VideoCapture(str(rec / "world.mp4"))
    try:
        for v in range(max(want) + 1 if want else 0):
            if not cap.grab():
                break
            if v in want:
                q = display_quad(cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2GRAY), K, D)
                if q is not None:
                    quads.append(apply_h(homs_plane.at[want[v], "H"], q))
    finally:
        cap.release()
    if not quads:
        raise SystemExit("display corners not found in any validation frame")
    quads = np.array(quads)
    display_model = np.median(quads, axis=0)
    model_screen, G = model_to_screen(model, display_model, screen_wh)
    per_frame = np.array([apply_h(G, q) for q in quads])
    corner_spread = np.median(np.linalg.norm(per_frame - apply_h(G, display_model), axis=2), axis=0)
    print(f"display corners from {len(quads)}/{len(cand)} frames; median per-frame deviation (screen px) "
          f"TL/TR/BR/BL: {np.round(corner_spread, 1).tolist()}")  # fmt: skip

    # 4. per-frame mapping to screen px: camera pose from the tags (PnP), or a free homography
    if method == "pose":
        homs = frame_poses(tags_ud, model_screen, K, MIN_TAGS)
    else:
        homs = frame_homographies(tags_ud, model_screen, MIN_TAGS)

    info = {
        "tag_cache": cache,
        "tags": {"detections": len(tags), "frames": len(n_per),
                 "filled_by_opencv": int((tags.source == "opencv").sum()),
                 "frames_with_homography": len(homs), "min_tags": MIN_TAGS, "method": method,
                 "model_screen_px": {int(t): np.round(c, 2).tolist() for t, c in model_screen.items()}},
        "display": {"how": "automatic: bright quadrilateral in world frames during the validation markers, "
                           "edges fit after undistortion, corners mapped to the tag plane and median-combined",
                    "frames_used": len(quads), "frames_tried": len(cand), "min_tags": DISPLAY_MIN_TAGS,
                    "median_per_frame_deviation_px_TL_TR_BR_BL": np.round(corner_spread, 1).tolist()},
        "model_screen": model_screen,
    }  # fmt: skip
    return homs, info


def content_homographies(pdir: Path, rec: Path, timeline: pd.DataFrame, K: np.ndarray, D: np.ndarray, screen_wh,
                         world_lag: float, screen_off: float, rerun: bool = False, workers: int = 8,
                         limit_s: float | None = None,
                         slides: str = "graph",
                         only: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:  # fmt: skip
    """Per-frame homographies by registering each world frame to the synced screen-recording frame.

    `slides="graph"` registers only the world frames during the chart slides (`graph` events of the event
    timeline, i.e. the reVISit chart shown -> answer submitted); `"all"` every frame from the first to the last
    study event. Cached in `<pid>_screen_registration_<slides>.npz`; with `limit_s`, only frames within the first
    `limit_s` seconds from the first selected frame, cached separately.
    Returns (accepted frames as `world_index`, `H`, `n_tags`, `tags`;
    all frames with their scores; provenance dict).
    """
    pid = pdir.name
    suffix = f"_{slides}" + (f"_{only.replace('/', '-')}" if only else "") + (f"_first{limit_s:g}s" if limit_s else "")
    cache = pdir / f"{pid}_screen_registration{suffix}.npz"
    lookup = load_frame_lookup(rec)
    ev = timeline[timeline.in_recording.astype(str).eq("True")]
    ts = lookup.timestamp.to_numpy()
    if slides == "graph":
        sel = np.zeros(len(ts), bool)
        charts = ev[ev.event == "graph"]
        if only:
            block, task = only.split("/")
            charts = charts[(charts.block == block) & (charts.task == task)]
            if charts.empty:
                raise SystemExit(f"--only {only}: no such chart in the event timeline")
        for g in charts.itertuples():
            sel |= (ts >= g.start_pupil_s) & (ts < g.end_pupil_s)
    else:
        sel = (ts >= ev.start_pupil_s.min() - 1.0) & (ts <= ev.end_pupil_s.max() + 1.0)
    frames = np.flatnonzero(sel)
    if limit_s and len(frames):
        frames = frames[ts[frames] <= ts[frames[0]] + limit_s]
    if rerun or not cache.exists():
        print(f"registering {len(frames)} world frames to the screen recording ({workers} workers) ...")
        rows = register_frames(rec / "world.mp4", lookup.video_frame.to_numpy(), ts, frames,
                               pdir / f"{pid}_screen.mov", screen_wh, world_lag, screen_off, K, D, workers)  # fmt: skip
        H = np.stack([r["H"] if r["H"] is not None else np.full((3, 3), np.nan) for r in rows])
        col = {
            k: np.array([r[k] for r in rows])
            for k in ("world_index", "screen_s", "n_matches", "n_inliers", "ncc", "rms")
        }
        np.savez_compressed(cache, H=H, world_index=col["world_index"], screen_s=col["screen_s"],
                            n_matches=col["n_matches"], n_inliers=col["n_inliers"], ncc=col["ncc"], rms=col["rms"])  # fmt: skip
    z = np.load(cache)
    reg = pd.DataFrame({k: z[k] for k in ("world_index", "screen_s", "n_matches", "n_inliers", "ncc", "rms")})
    reg["H"] = list(z["H"])
    reg["plausible"] = [bool(np.isfinite(h).all()) and plausible(h, screen_wh) for h in reg.H]

    # pass 2: ECC refinement from the SIFT pose and from the previous frame (tracks through low-texture slides)
    track_cache = pdir / f"{pid}_screen_tracking{suffix}.npz"
    if rerun or not track_cache.exists():
        print("ECC refinement and tracking (sequential) ...")
        sift = {int(w): h for w, h, ok in zip(reg.world_index, reg.H, reg.plausible) if ok}
        rows = track_frames_parallel(rec / "world.mp4", lookup.video_frame.to_numpy(), ts, sift, frames,
                            pdir / f"{pid}_screen.mov", screen_wh, world_lag, screen_off, K, D, workers)  # fmt: skip
        np.savez_compressed(track_cache, world_index=np.array([r["world_index"] for r in rows]),
                            H=np.stack([r["H"] if r["H"] is not None else np.full((3, 3), np.nan) for r in rows]),
                            ecc=np.array([r["ecc"] for r in rows]), init=np.array([r["init"] for r in rows]))  # fmt: skip
    zt = np.load(track_cache)
    trk = pd.DataFrame({"world_index": zt["world_index"], "ecc": zt["ecc"], "init": zt["init"]})
    trk["H_ecc"] = list(zt["H"])
    reg = reg.merge(trk, on="world_index", how="left")
    reg["accepted"] = reg.ecc >= MIN_ECC
    acc = reg[reg.accepted]
    homs = pd.DataFrame({"world_index": acc.world_index.astype(int), "H": acc.H_ecc,
                         "n_tags": acc.n_inliers, "tags": "content-" + acc.init.astype(str)})  # fmt: skip
    print(f"content registration: {len(acc)}/{len(reg)} frames accepted (ECC correlation >= {MIN_ECC}); "
          f"init from SIFT {(acc.init == 'sift').sum()}, tracked {(acc.init == 'track').sum()}")  # fmt: skip
    info = {"registration_cache": cache, "tracking_cache": track_cache, "slides": slides, "frames": len(reg), "accepted": len(acc),
            "min_ecc": MIN_ECC, "accepted_from_sift": int((acc.init == "sift").sum()),
            "accepted_tracked": int((acc.init == "track").sum()),
            "median_ecc_accepted": float(acc.ecc.median()) if len(acc) else None,
            "how": "pass 1: SIFT + RANSAC inliers + camera pose (PnP), undistorted world frame -> synced screen "
                   "frame (screen time = pupil - world lag + screen offset); pass 2: ECC (homography) against the "
                   "screen frame with a black bezel border, from the pass-1 pose and from the previous frame, "
                   "keeping the higher correlation; pupil_analysis.screen_register"}  # fmt: skip
    return homs, reg, info


def compare_mappings(a: pd.DataFrame, b: pd.DataFrame, screen_wh, K: np.ndarray, D: np.ndarray) -> pd.DataFrame:
    """Per common frame: distance between two mappings over a 5 x 4 grid of screen points (screen px).

    Grid points are sent to the world image through `b`'s inverse and back through `a`.
    """
    w, h = screen_wh
    grid = np.array([[x, y] for y in np.linspace(0.1, 0.9, 4) * h for x in np.linspace(0.1, 0.9, 5) * w])
    A, B = a.set_index("world_index").H, b.set_index("world_index").H
    rows = []
    for f in np.intersect1d(A.index, B.index):
        world = apply_h(np.linalg.inv(B[f]), grid)
        d = np.linalg.norm(apply_h(A[f], world) - grid, axis=1)
        rows.append({"world_index": int(f), "median_px": float(np.median(d)), "max_px": float(d.max())})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("participant_dir", type=Path)
    ap.add_argument(
        "--method",
        choices=["content", "pose", "homography"],
        default="content",
        help="per-frame mapping: register the world frame to the synced screen frame (default), or "
        "the bezel tags with a camera pose (6 DOF) or a free homography (8 DOF)",
    )
    ap.add_argument("--redetect", action="store_true", help="rerun OpenCV tag detection")
    ap.add_argument("--reregister", action="store_true", help="rerun the content registration")
    ap.add_argument("--workers", type=int, default=8, help="processes for the content registration")
    ap.add_argument(
        "--limit-s",
        type=float,
        default=None,
        help="content registration of only the first N s of the selected slides (quick validation run)",
    )
    ap.add_argument(
        "--only",
        default=None,
        metavar="BLOCK/TASK",
        help="content method: register only this chart, e.g. area/value (cached separately)",
    )
    ap.add_argument("--slides", choices=["graph", "all"], default="graph",
                    help="content method: register only the chart slides (default; where the AOIs are) or every "
                         "frame of the study (also fixation crosses and validations, for checks A and B)")  # fmt: skip
    ap.add_argument(
        "--no-drift-correction",
        action="store_true",
        help="content method: do not correct each task's gaze with the offset at its fixation cross",
    )
    ap.add_argument("--no-participant-gate", action="store_true",
                    help="keep the cross correction even if it does not lower the answer-click error (check D)")  # fmt: skip
    ap.add_argument(
        "--min-confidence",
        type=float,
        default=0.6,
        help="gaze confidence floor for the mapped samples (default 0.6); validation offsets use 0.8",
    )
    args = ap.parse_args()
    pdir: Path = args.participant_dir
    pid = pdir.name
    rec = next(p.parent for p in pdir.glob("*/info.player.json"))
    timeline = pd.read_csv(pdir / f"{pid}_event_timeline.csv")
    sync = pd.read_csv(pdir / f"{pid}_sync_check.csv").groupby("clock").fitted_offset_s.first()
    screen_off, world_lag = sync["screen_recording"], sync["world_video"]
    K, D = load_intrinsics(rec)
    video = pdir / f"{pid}_screen.mov"
    screen_wh = screen_content_size(video)
    print(f"screen recording content: {screen_wh[0]} x {screen_wh[1]} px")
    lookup = load_frame_lookup(rec)

    # tags (when the bezel tags can be detected; p1 only so far)
    # With the content method the tags are only a cross-check, so OpenCV's slow whole-video tag detection is not
    # started for it; an existing cache (or --redetect) is used.
    tag_homs, tag_info = None, None
    if args.method != "content" or args.redetect or (pdir / f"{pid}_tags_opencv.csv").exists():
        try:
            tag_homs, tag_info = tag_homographies(pdir, rec, timeline, K, D, screen_wh,
                                                  "pose" if args.method == "content" else args.method,
                                                  args.redetect)  # fmt: skip
        except (SystemExit, ValueError, IndexError, KeyError) as e:  # no tags found (monitor sessions)
            print(f"no tag-based mapping: {type(e).__name__}: {e}")
    reg, content_info = None, None
    if args.method == "content":
        homs, reg, content_info = content_homographies(pdir, rec, timeline, K, D, screen_wh, world_lag, screen_off,
                                                       args.reregister, args.workers, args.limit_s, args.slides, args.only)  # fmt: skip
    elif tag_homs is None:
        raise SystemExit(f"--method {args.method} needs the bezel tags, which were not found")
    else:
        homs = tag_homs

    # 5. gaze
    gaze = load_gaze(rec, min_confidence=args.min_confidence, source="recorded")
    offsets = validation_offsets(rec, load_gaze(rec, min_confidence=0.8, source="recorded"))
    gaze_c = correct_gaze(gaze, offsets)
    targets = cross_targets(timeline, video, screen_wh, screen_off)
    if args.only:
        block, task = args.only.split("/")
        targets = targets[(targets.block == block) & (targets.task == task)]
    drift, drift_info = None, None
    if args.method == "content" and not args.no_drift_correction:
        # 5b. per-task drift: find the cross in the world image, measure gaze - cross, subtract it for the task.
        # The search starts at the cross sent into the world image through a chart frame GUESS_AFTER_S into the
        # chart (the first chart frames still show the cross: world-camera lag).
        positions = find_cross(rec, lookup, homs, targets, K, D)
        positions.to_csv(pdir / f"{pid}_cross_positions.csv", index=False)
        drift = guard_offsets(cross_offsets(gaze_c, targets, positions, K, D))
        ok = drift.dropna(subset=["dx"])
        print(f"drift correction: {len(ok)}/{len(drift)} tasks; offset (world px, +y up) median "
              f"dx {ok.dx_px.median():+.1f}, dy {ok.dy_px.median():+.1f}, |offset| median "
              f"{np.hypot(ok.dx_px, ok.dy_px).median():.1f}, max {np.hypot(ok.dx_px, ok.dy_px).max():.1f}; "
              f"spread median {ok.spread_px.median():.1f} px")  # fmt: skip
        for r in drift[~drift.applied].to_dict("records"):
            print(f"  {r['block']}/{r['task']}: {r['reason']}")
        drift_info = {"file": pdir / f"{pid}_drift_offsets.csv", "cross_frames_found": len(positions),
                      "tasks": len(drift), "measured": len(ok), "settle_s": CROSS_SETTLE_S, "min_samples": MIN_SAMPLES,
                      "max_dev_px": MAX_DEV_PX,
                      "median_offset_world_px": [round(float(ok.dx_px.median()), 1), round(float(ok.dy_px.median()), 1)],
                      "how": "per task: median (validation-corrected gaze - fixation cross) over the cross after "
                             "settle_s, normalized world coordinates; the cross is detected in each world frame (dark "
                             "plus, tracked backwards from its position through a chart frame); subtracted from the "
                             "gaze from the cross onset to the chart's end (pupil_analysis.drift)"}  # fmt: skip
    gs0 = map_points(gaze_c, homs, K, D)  # validation-corrected only
    gs = map_points(apply_offsets(gaze_c, drift), homs, K, D) if drift is not None else gs0.copy()
    gs["sx_nodrift"], gs["sy_nodrift"] = gs0.sx, gs0.sy
    gs = gs.rename(columns={"x": "x_norm", "y": "y_norm"})
    print(f"gaze: {gs.sx.notna().mean():.1%} of {len(gs)} samples mapped")
    charts = timeline[timeline.event == "graph"]
    in_chart = np.zeros(len(gs), bool)
    for c in charts.itertuples():
        in_chart |= (gs.timestamp >= c.start_pupil_s).to_numpy() & (gs.timestamp < c.end_pupil_s).to_numpy()
    chart_mapped = float(gs.sx[in_chart].notna().mean()) if in_chart.any() else float("nan")
    print(f"gaze during charts: {chart_mapped:.1%} of {int(in_chart.sum())} samples mapped")

    # check A: validation markers (geometry only)
    checks = []
    notes = [n for n in load_pldata(rec, "notify") if n.get("subject") == "validation.data"]
    for k, note in enumerate(notes):
        ref = pd.DataFrame({"timestamp": [r["timestamp"] for r in note["ref_list"]],
                            "x": [r["norm_pos"][0] for r in note["ref_list"]],
                            "y": [r["norm_pos"][1] for r in note["ref_list"]]})  # fmt: skip
        ref["frame"] = timestamps_to_frames(ref.timestamp, lookup.timestamp.to_numpy())
        ref = map_points(ref, homs, K, D)
        t0 = ref.timestamp.min() + screen_off - world_lag  # screen frame the world camera is showing
        dur = ref.timestamp.max() - ref.timestamp.min() + 0.1
        if t0 < 0:
            continue
        fr = screen_gray(video, t0, dur, 30, screen_wh)
        idx = np.clip(np.round((ref.timestamp - ref.timestamp.min()) * 30).astype(int), 0, len(fr) - 1)
        cent = {i: dark_blob_centre(fr[i]) or (np.nan, np.nan) for i in np.unique(idx)}
        ref["mx"] = [cent[i][0] * 2 for i in idx]
        ref["my"] = [cent[i][1] * 2 for i in idx]
        # one row per marker position (marker jumps > 100 px)
        pos_id = (np.hypot(ref.mx.diff(), ref.my.diff()) > 100).cumsum()
        for _, g in ref.groupby(pos_id):
            g = g.dropna(subset=["sx", "mx"])
            if len(g) < 5:
                continue
            checks.append({"check": "validation_marker", "validation": k, "pupil_s": g.timestamp.median(),
                           "n": len(g), "tags": g.tags.mode().iloc[0],
                           "target_x": g.mx.median(), "target_y": g.my.median(),
                           "mapped_x": g.sx.median(), "mapped_y": g.sy.median()})  # fmt: skip

    # check B: fixation crosses (gaze + geometry), before the drift correction (after it, the cross error is ~0 by
    # construction)
    for c in targets.to_dict("records"):
        sel = gs[
            (gs.timestamp >= c["cross_start"] + CROSS_SETTLE_S)
            & (gs.timestamp < c["cross_end"])
            & gs.sx_nodrift.notna()
        ]
        if len(sel) < 20:
            continue
        checks.append({"check": "fixation_cross", "validation": np.nan, "pupil_s": c["cross_start"],
                       "n": len(sel), "tags": sel.tags.mode().iloc[0], "block": c["block"], "task": c["task"],
                       "target_x": c["target_x"], "target_y": c["target_y"],
                       "mapped_x": sel.sx_nodrift.median(), "mapped_y": sel.sy_nodrift.median()})  # fmt: skip
    ck = pd.DataFrame(checks)
    if ck.empty:
        ck = pd.DataFrame(columns=["check", "target_x", "target_y", "mapped_x", "mapped_y"])
    ck["err_x"], ck["err_y"] = ck.mapped_x - ck.target_x, ck.mapped_y - ck.target_y
    ck["err_px"] = np.hypot(ck.err_x.astype(float), ck.err_y.astype(float))
    ck.to_csv(pdir / f"{pid}_screen_mapping_check.csv", index=False)
    summary: dict[str, dict] = {}
    for name, g in ck.groupby("check"):
        summary[str(name)] = {"n": len(g), "median_err_px": round(g.err_px.median(), 1),
                              "max_err_px": round(g.err_px.max(), 1),
                              "median_err_x_px": round(g.err_x.median(), 1),
                              "median_err_y_px": round(g.err_y.median(), 1)}  # fmt: skip
        if name == "validation_marker":
            summary[str(name)]["per_validation_median_px"] = g.groupby("validation").err_px.median().round(1).to_dict()
        print(name, summary[str(name)])

    # check D: gaze at each answer click vs the chosen option's box (gaze + geometry, during the charts).
    # Needs <pid>_aois.csv (scripts/aoi_dwell.py measures the boxes without gaze). Independent of the crosses, so it
    # also tests the drift correction: reported before (`_nodrift`) and after.
    aois_path = pdir / f"{pid}_aois.csv"
    if aois_path.exists():
        aois = pd.read_csv(aois_path)
        cl, summary_d = click_check(timeline, gs, aois)
        cl0, summary_d0 = click_check(timeline, gs, aois, "sx_nodrift", "sy_nodrift")
        if len(cl):
            cl["dist_px_nodrift"] = cl0.dist_px.to_numpy() if len(cl0) == len(cl) else np.nan
            cl.to_csv(pdir / f"{pid}_screen_mapping_clicks.csv", index=False)
            summary["answer_click"] = summary_d
            summary["answer_click_nodrift"] = summary_d0
            if drift is not None and drift.applied.any() and not args.no_participant_gate:
                drift, kept = participant_gate(drift, summary_d0["median_dist_px"], summary_d["median_dist_px"])
                if not kept:  # back to the validation-corrected gaze for the whole participant
                    gs["sx"], gs["sy"] = gs.sx_nodrift, gs.sy_nodrift
                    gs["x_norm"], gs["y_norm"] = gs0.x, gs0.y
                    summary["answer_click_cross_corrected"] = summary_d
                    summary["answer_click"] = summary_d0
                print(f"participant gate: cross correction {'kept' if kept else 'NOT kept'} (answer-click median "
                      f"{summary_d0['median_dist_px']} px without, {summary_d['median_dist_px']} px with)")  # fmt: skip
                assert drift_info is not None
                drift_info["participant_gate"] = {"kept": kept, "click_median_px_without": summary_d0["median_dist_px"],
                                                  "click_median_px_with": summary_d["median_dist_px"]}  # fmt: skip
            print(
                "answer_click (validation-corrected only)",
                {k: summary_d0[k] for k in ("n", "on_chosen_option", "median_dist_px")},
            )
            print(
                "answer_click (+ drift correction)       ",
                {k: summary_d[k] for k in ("n", "on_chosen_option", "median_dist_px")},
            )
    else:
        print(f"no {aois_path.name}: skipping the answer-click check (run scripts/aoi_dwell.py first)")

    if drift is not None:
        drift.to_csv(pdir / f"{pid}_drift_offsets.csv", index=False)
        assert drift_info is not None
        drift_info["applied"] = int(drift.applied.sum())
    out_cols = ["timestamp", "frame", "confidence", "x_norm", "y_norm", "sx", "sy", "sx_nodrift", "sy_nodrift",
                "n_tags", "tags"]  # fmt: skip
    gs[out_cols].to_csv(pdir / f"{pid}_gaze_screen.csv", index=False)

    # check C: content registration vs tags, on frames where both exist (p1)
    if reg is not None and tag_homs is not None and len(tag_homs):
        cmp = compare_mappings(homs, tag_homs, screen_wh, K, D)
        cmp.to_csv(pdir / f"{pid}_screen_mapping_content_vs_tags.csv", index=False)
        summary["content_vs_tags"] = {"frames": len(cmp), "median_px": round(cmp.median_px.median(), 1),
                                      "p95_px": round(cmp.median_px.quantile(0.95), 1),
                                      "how": "per frame, median distance over a 5 x 4 screen grid"}  # fmt: skip
        print("content_vs_tags", summary["content_vs_tags"])

    # figure
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.add_patch(plt.Rectangle((0, 0), *screen_wh, fill=False, color="k"))
    for name, mk in (("validation_marker", "o"), ("fixation_cross", "+")):
        g = ck[ck.check == name]
        ax.scatter(g.target_x, g.target_y, marker=mk, color="k", s=60, label=f"{name} target")
        ax.scatter(g.mapped_x, g.mapped_y, marker=mk, color="C3", s=40, label=f"{name} mapped")
        for r in g.itertuples():
            ax.plot([r.target_x, r.mapped_x], [r.target_y, r.mapped_y], color="C3", lw=0.8)
    if tag_info is not None:
        for t, c in tag_info["model_screen"].items():
            ax.fill(*c.T, color="C0", alpha=0.6)
            mx, my = c.mean(0)
            ax.text(float(mx), float(my), str(t), ha="center", va="center", color="w")
    ax.set_xlim(-200, screen_wh[0] + 200)
    ax.set_ylim(screen_wh[1] + 200, -200)
    ax.set_aspect("equal")
    ax.set_title(f"{pid}: world -> screen-recording mapping check ({args.method}, px)")
    ax.legend(fontsize=8, loc="center left")
    fig.tight_layout()
    fig.savefig(pdir / f"{pid}_screen_mapping_check.png", dpi=120)

    if tag_info is not None:
        tag_info = {k: v for k, v in tag_info.items() if k != "model_screen"}
    rec_path = write_record(
        pdir / f"{pid}_screen_mapping.json",
        {
            "inputs": {"recording": rec, "screen_recording": video},
            "method": args.method,
            "screen_content_px": {"width": screen_wh[0], "height": screen_wh[1],
                                  "how": "measured: last row brighter than 16 in 5 sampled frames"},
            "content_registration": content_info,
            "tag_mapping": tag_info,
            "drift_correction": drift_info,
            "gaze": {"source": "recorded", "corrected": "validation offsets, interpolated in time"
                     + ("; then per-task fixation-cross offsets (drift_correction); sx_nodrift/sy_nodrift without"
                        if drift_info else ""),
                     "min_confidence": args.min_confidence, "min_confidence_for_offsets": 0.8,
                     "mapped_fraction": round(float(gs.sx.notna().mean()), 4),
                     "mapped_fraction_during_charts": round(chart_mapped, 4),
                     "timing": "each gaze sample uses the homography of the world frame it falls in"},
            "checks": summary,
            "world_lag_s": world_lag, "screen_offset_s": screen_off,
        },
    )  # fmt: skip
    print(f"wrote {rec_path}")


if __name__ == "__main__":
    main()
