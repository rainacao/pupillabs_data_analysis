"""Map world-camera frames onto the screen recording by matching their content (no tags needed).

The screen recording is synced to Pupil time (`<pid>_sync_check.csv`), so for every world frame the frame the
participant was looking at is known: screen time = world timestamp - world-camera lag + screen offset. Each
world frame is undistorted with the world camera's intrinsics and registered to that screen frame:
SIFT keypoints (after CLAHE, which evens out the world camera's exposure), ratio-test matching, a RANSAC
homography to pick the inlier matches, then the camera pose from those inliers (PnP on the calibrated camera;
screen px are a metric frame of the display plane). The pose (6 DOF) is used, not the free homography (8 DOF):
on p1 the iPad's white chart panel is overexposed in the world camera, matches cluster on the left column and
browser chrome, and a free homography extrapolates badly across the screen (same as with two tags).

This replaces the bezel AprilTags where they cannot be detected (p2-p4: monitor sessions, tags ~25 world px).

Per frame the result keeps:
- `n_inliers`: RANSAC inliers;
- `ncc`: normalized cross-correlation between the screen frame and the world frame warped onto it, over the
  screen area the world frame covers, as an independent check that the homography lines the two images up.
Frames are accepted by `accept` (thresholds measured on p1 against the tag-based mapping; see SPEC.md).
"""

from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np

WORLD_SIZE = (1280, 720)
MATCH_W = 1280  # screen frames are matched at this width (about the world camera's resolution)
RATIO = 0.8  # Lowe's ratio test
RANSAC_PX = 3.0  # RANSAC reprojection threshold, in screen px at MATCH_W
N_FEATURES = 4000


@dataclass
class Registration:
    H: np.ndarray | None  # undistorted world px -> full-resolution screen content px (from the pose)
    n_matches: int
    n_inliers: int
    ncc: float
    rms: float = np.nan  # reprojection error of the inliers through the pose, world px


def undistort_maps(K: np.ndarray, D: np.ndarray, size: tuple[int, int] = WORLD_SIZE):
    """Remap tables that undistort a whole world image onto a pinhole image with the same camera matrix K.

    Undistorted image px then match `pupil_analysis.surface.undistort_px` (which also keeps K).
    """
    return cv2.initUndistortRectifyMap(K, D, None, K, size, cv2.CV_32FC1)


class Matcher:
    """SIFT matcher with a small cache of screen-frame keypoints (the screen changes rarely within a slide)."""

    def __init__(self, K: np.ndarray, cache: int = 8):
        self.K = K
        self.sift = cv2.SIFT.create(nfeatures=N_FEATURES)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self._cache: OrderedDict[int, tuple] = OrderedDict()
        self._cache_n = cache

    def features(self, gray: np.ndarray):
        kp, desc = self.sift.detectAndCompute(self.clahe.apply(gray), None)
        return np.array([k.pt for k in kp], np.float32).reshape(-1, 2), desc

    def screen_features(self, key: int, gray: np.ndarray):
        if key not in self._cache:
            self._cache[key] = self.features(gray)
            if len(self._cache) > self._cache_n:
                self._cache.popitem(last=False)
        return self._cache[key]

    def register(self, world_ud: np.ndarray, screen_key: int, screen: np.ndarray, scale: float) -> Registration:
        """Register an undistorted grey world frame to a grey screen frame shown at `scale` x full resolution."""
        pw, dw = self.features(world_ud)
        ps, ds = self.screen_features(screen_key, screen)
        if dw is None or ds is None or len(pw) < 4 or len(ps) < 4:
            return Registration(None, 0, 0, np.nan)
        pairs = self.bf.knnMatch(dw, ds, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
        if len(good) < 4:
            return Registration(None, len(good), 0, np.nan)
        a = pw[[m.queryIdx for m in good]]
        b = ps[[m.trainIdx for m in good]]
        H, inl = cv2.findHomography(a, b, cv2.RANSAC, RANSAC_PX)
        if H is None or inl.sum() < 4:
            return Registration(None, len(good), 0, np.nan)
        keep = inl.ravel().astype(bool)
        img = a[keep].astype(np.float64)
        obj = np.c_[b[keep] / scale, np.zeros(int(keep.sum()))].astype(np.float64)  # full-resolution screen px
        ok, rvec, tvec = cv2.solvePnP(obj, img, self.K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return Registration(None, len(good), int(keep.sum()), np.nan)
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, self.K, None, rvec, tvec)
        proj = cv2.projectPoints(obj, rvec, tvec, self.K, None)[0].reshape(-1, 2)
        rms = float(np.sqrt(((proj - img) ** 2).sum(1).mean()))
        R = cv2.Rodrigues(rvec)[0]
        H_full = np.linalg.inv(self.K @ np.c_[R[:, :2], tvec.ravel()])  # world px -> full-resolution screen px
        H_full /= H_full[2, 2]
        S = np.diag([scale, scale, 1.0])  # full-resolution screen px -> MATCH_W px
        ncc = warp_ncc(world_ud, screen, S @ H_full)
        return Registration(H_full, len(good), int(keep.sum()), ncc, rms)


def warp_ncc(world_ud: np.ndarray, screen: np.ndarray, H: np.ndarray) -> float:
    """Normalized cross-correlation of the screen frame and the world frame warped onto it (overlap only)."""
    h, w = screen.shape
    warped = cv2.warpPerspective(world_ud, H, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpPerspective(np.full_like(world_ud, 255), H, (w, h), flags=cv2.INTER_NEAREST) > 0
    if mask.sum() < 0.05 * mask.size:
        return np.nan
    a = warped[mask].astype(float)
    b = screen[mask].astype(float)
    a -= a.mean()
    b -= b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def screen_quad_in_world(H: np.ndarray, screen_wh: tuple[int, int]) -> np.ndarray:
    """Screen content corners (TL, TR, BR, BL) in undistorted world px, through the inverse of H."""
    w, h = screen_wh
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(corners, np.linalg.inv(H)).reshape(-1, 2)


def plausible(H: np.ndarray, screen_wh: tuple[int, int]) -> bool:
    """The screen seen through H is a convex quadrilateral with the right orientation (not folded or mirrored)."""
    q = screen_quad_in_world(H, screen_wh)
    if not np.isfinite(q).all():
        return False
    e = np.roll(q, -1, axis=0) - q  # edge vectors
    cross = e[:, 0] * np.roll(e, -1, axis=0)[:, 1] - e[:, 1] * np.roll(e, -1, axis=0)[:, 0]
    return bool(all(c > 0 for c in cross))


# ---- streaming both videos through a worker pool ----

_matcher: Matcher | None = None


def _init_worker(K: np.ndarray) -> None:
    global _matcher
    cv2.setNumThreads(1)
    _matcher = Matcher(K)


def _work(item):
    world_index, world_ud, screen_key, screen, scale = item
    assert _matcher is not None
    r = _matcher.register(world_ud, screen_key, screen, scale)
    return world_index, r


class ScreenStream:
    """Grey screen-recording frames at `fps` from `start_s`, cropped to the content and scaled to MATCH_W wide."""

    def __init__(self, video, content_wh: tuple[int, int], start_s: float, fps: float):
        import subprocess

        cw, ch = content_wh
        self.scale = MATCH_W / cw
        self.w, self.h = MATCH_W, round(ch * self.scale)
        self.start, self.fps = max(start_s, 0.0), fps
        vf = f"fps={fps},crop={cw}:{ch}:0:0,scale={self.w}:{self.h}"
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{self.start:.4f}", "-i", str(video), "-an", "-vf", vf,
               "-pix_fmt", "gray", "-f", "rawvideo", "-"]  # fmt: skip
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        self.k = -1
        self.frame: np.ndarray | None = None

    def at(self, t: float) -> tuple[int, np.ndarray | None]:
        """(frame number, frame) nearest to screen time `t`; times must not decrease between calls."""
        want = max(round((t - self.start) * self.fps), 0)
        assert self.proc.stdout is not None
        while self.k < want:
            buf = self.proc.stdout.read(self.w * self.h)
            if len(buf) < self.w * self.h:
                return self.k, None  # past the end of the recording
            self.frame = np.frombuffer(buf, np.uint8).reshape(self.h, self.w)
            self.k += 1
        return self.k, self.frame

    def close(self) -> None:
        self.proc.kill()


def register_frames(world_video, video_frame: np.ndarray, timestamps: np.ndarray, world_indices: np.ndarray,
                    screen_video, content_wh: tuple[int, int], world_lag: float, screen_off: float,
                    K: np.ndarray, D: np.ndarray, workers: int = 8, screen_fps: float = 30.0,
                    progress: bool = True):  # fmt: skip
    """Register the world frames `world_indices` (Player indices; sorted) to the screen recording.

    `video_frame` and `timestamps` are indexed by Player world index (from `load_frame_lookup`). Returns a list of
    dicts: world_index, screen_s, n_matches, n_inliers, ncc, rms, H (undistorted world px -> screen content px).
    """
    from multiprocessing import get_context

    mx, my = undistort_maps(K, D)
    idx = np.asarray(world_indices)
    idx = idx[video_frame[idx] >= 0]
    want = dict(zip(video_frame[idx].astype(int), idx.astype(int)))
    screen_t = timestamps[idx] - world_lag + screen_off
    stream = ScreenStream(screen_video, content_wh, float(screen_t.min()) - 0.5, screen_fps)
    t_of = dict(zip(idx.astype(int), screen_t))

    def items():
        cap = cv2.VideoCapture(str(world_video))
        try:
            last = max(want)
            for v in range(last + 1):
                if not cap.grab():
                    break
                if v not in want:
                    continue
                wi = want[v]
                ok, img = cap.retrieve()
                if not ok:
                    continue
                key, scr = stream.at(t_of[wi])
                if scr is None:
                    break
                ud = cv2.remap(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), mx, my, cv2.INTER_LINEAR)
                yield wi, ud, key, scr, stream.scale
        finally:
            cap.release()

    # Bounded batches: Pool.imap would read the whole video ahead into memory.
    rows, batch, chunk = [], [], 16
    gen = items()
    with get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(K,)) as pool:
        while True:
            batch = [x for _, x in zip(range(workers * chunk * 2), gen)]
            if not batch:
                break
            for wi, r in pool.map(_work, batch, chunksize=chunk):  # consecutive frames per worker share a screen frame
                rows.append({"world_index": wi, "screen_s": t_of[wi], "n_matches": r.n_matches,
                             "n_inliers": r.n_inliers, "ncc": r.ncc, "rms": r.rms, "H": r.H})  # fmt: skip
            if progress:
                print(f"  registered {len(rows)}/{len(idx)} frames", end="\r", flush=True)
    stream.close()
    if progress:
        print()
    return rows


# ---- pass 2: ECC refinement and tracking through low-texture slides ----

ECC_SCALE = 0.5  # ECC runs on images at this fraction of MATCH_W / the world frame
# Black border around the screen frame in the ECC template, as a fraction of the screen width: the display's
# black bezel. It has to stay inside the real bezel (see SPEC.md for the measurement).
BEZEL_FRAC = 0.005


class ECCTracker:
    """Refine world->screen homographies with ECC (intensity alignment, invariant to gain and offset).

    The template is the screen frame at ECC scale with a thin black border (the bezel), so the display's edges
    constrain the fit even on near-uniform slides (fixation cross, validation markers).
    """

    def __init__(self, content_wh: tuple[int, int], iters: int = 60, eps: float = 1e-5):
        cw, _ = content_wh
        self.a = ECC_SCALE * MATCH_W / cw  # full screen px -> template px (before padding)
        self.pad = max(round(BEZEL_FRAC * MATCH_W * ECC_SCALE), 1)
        self.A = np.array([[self.a, 0, self.pad], [0, self.a, self.pad], [0, 0, 1]], float)
        self.E = np.diag([ECC_SCALE, ECC_SCALE, 1.0])
        self.criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, eps)
        self._key: int | None = None
        self._template: np.ndarray | None = None

    def template(self, key: int, screen: np.ndarray) -> np.ndarray:
        if key != self._key:
            small = cv2.resize(screen, None, fx=ECC_SCALE, fy=ECC_SCALE, interpolation=cv2.INTER_AREA)
            self._template = cv2.copyMakeBorder(
                small, self.pad, self.pad, self.pad, self.pad, cv2.BORDER_CONSTANT, value=0
            )
            self._key = key
        assert self._template is not None
        return self._template

    def refine(
        self, world_ud_small: np.ndarray, key: int, screen: np.ndarray, H: np.ndarray
    ) -> tuple[np.ndarray | None, float]:
        """ECC from the initial world->full-screen homography `H`; returns (refined H, correlation) or (None, nan)."""
        T = self.template(key, screen)
        try:
            W = (self.E @ np.linalg.inv(H) @ np.linalg.inv(self.A)).astype(np.float32)  # template -> world
            W /= W[2, 2]
            mask = np.full(world_ud_small.shape, 255, np.uint8)
            cc, W = cv2.findTransformECC(T, world_ud_small, W, cv2.MOTION_HOMOGRAPHY, self.criteria, mask, 5)
        except (cv2.error, np.linalg.LinAlgError):
            return None, np.nan
        Hn = np.linalg.inv(self.A) @ np.linalg.inv(W.astype(float)) @ self.E
        return Hn / Hn[2, 2], float(cc)


def track_frames(world_video, video_frame: np.ndarray, timestamps: np.ndarray, sift: dict[int, np.ndarray],
                 world_indices: np.ndarray, screen_video, content_wh: tuple[int, int], world_lag: float,
                 screen_off: float, K: np.ndarray, D: np.ndarray, screen_fps: float = 30.0,
                 max_gap: int = 6, progress: bool = True):  # fmt: skip
    """Sequential pass over `world_indices`: ECC-refine each frame from its SIFT pose (`sift`: world index -> H,
    plausible ones only) and from the previous frame's result (if at most `max_gap` frames back), keeping the
    better correlation. Returns dicts: world_index, H, ecc, init ('sift' / 'track' / '')."""
    mx, my = undistort_maps(K, D)
    idx = np.asarray(world_indices)
    idx = idx[video_frame[idx] >= 0]
    want = dict(zip(video_frame[idx].astype(int), idx.astype(int)))
    screen_t = timestamps[idx] - world_lag + screen_off
    t_of = dict(zip(idx.astype(int), screen_t))
    stream = ScreenStream(screen_video, content_wh, float(screen_t.min()) - 0.5, screen_fps)
    tracker = ECCTracker(content_wh)
    cap = cv2.VideoCapture(str(world_video))
    rows: list[dict] = []
    prev_H, prev_i = None, -(10**9)
    try:
        for v in range(max(want) + 1):
            if not cap.grab():
                break
            if v not in want:
                continue
            wi = want[v]
            ok, img = cap.retrieve()
            key, scr = stream.at(t_of[wi])
            if not ok or scr is None:
                continue
            ud = cv2.remap(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), mx, my, cv2.INTER_LINEAR)
            small = cv2.resize(ud, None, fx=ECC_SCALE, fy=ECC_SCALE, interpolation=cv2.INTER_AREA)
            best: tuple[np.ndarray | None, float, str] = (None, np.nan, "")
            inits = []
            if wi in sift:
                inits.append((sift[wi], "sift"))
            if prev_H is not None and wi - prev_i <= max_gap:
                inits.append((prev_H, "track"))
            for H0, name in inits:
                H, cc = tracker.refine(small, key, scr, H0)
                if H is not None and plausible(H, content_wh) and not cc <= best[1]:
                    best = (H, cc, name)
            rows.append({"world_index": wi, "H": best[0], "ecc": best[1], "init": best[2]})
            if best[0] is not None:
                prev_H, prev_i = best[0], wi
            if progress and len(rows) % 500 == 0:
                print(f"  tracked {len(rows)}/{len(idx)} frames", end="\r", flush=True)
    finally:
        cap.release()
        stream.close()
    if progress:
        print()
    return rows


def _track_chunk(args):
    cv2.setNumThreads(1)
    return track_frames(*args, progress=False)


def track_frames_parallel(world_video, video_frame, timestamps, sift, world_indices, screen_video, content_wh,
                          world_lag, screen_off, K, D, workers: int = 8, chunk_frames: int = 120):  # fmt: skip
    """`track_frames` on contiguous chunks of frames in parallel (tracking restarts at each chunk's first frame).

    Chunks are small (2 s at 60 fps) so every worker stays busy; a restart only costs the previous-frame start
    for one frame.
    """
    from multiprocessing import get_context

    idx = np.asarray(world_indices)
    chunks = [idx[k : k + chunk_frames] for k in range(0, len(idx), chunk_frames)]
    args = [(world_video, video_frame, timestamps, {i: sift[i] for i in c if i in sift}, c, screen_video, content_wh,
             world_lag, screen_off, K, D) for c in chunks]  # fmt: skip
    rows = []
    with get_context("spawn").Pool(workers) as pool:
        for n, part in enumerate(pool.imap(_track_chunk, args)):
            rows += part
            if (n + 1) % 25 == 0 or n + 1 == len(chunks):
                print(f"  tracked chunk {n + 1}/{len(chunks)}", flush=True)
    return rows
