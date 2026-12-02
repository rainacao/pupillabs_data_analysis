"""Standalone HTML page to choose a manual gaze shift by eye, with the annotation strokes as reference.

    PYTHONPATH=scripts uv run python scripts/shift_picker.py p2/area/range p5/line/range

Writes `recordings/gaze_variants/shift_picker.html` (screen-recording stills embedded; personal data, keep local).

For each task (participant/block/task):
- Gaze (base): `filtered` = version 2 of `render_gaze_variants.py` (Capture's recorded gaze, < 0.6 dropped, 100 ms
  median) or `single_eye` = version 8 (most confident eye only), read from that version's `_gaze.csv`.
- Ink: each stroke's ink is found in the screen recording as the pixels inside the chart box (`chart_other` AOI)
  that got darker by more than INK_DARKER between INK_BEFORE_S before pen-down and INK_AFTER_S after pen-up;
  blobs smaller than INK_MIN_AREA px are dropped (mostly the cursor crosshair). The pen cursor's ring near the line
  end can remain.
- A shift (DX, DY in world px, as `raw_gaze_video.py --shift`, subtracted from the gaze) moves each sample on the
  screen by -(Jx DX + Jy DY), where Jx, Jy are that sample's screen px per world px, measured by mapping the sample
  shifted by SHIFT_PROBE_PX through its frame's homography. Exact to first order.
- Fit: the shift on a STEP_PX grid within +-FIT_RANGE_PX that minimises the median distance (screen px) from the
  pen-down gaze samples to their stroke's ink, over all strokes of the task; also per stroke.
"""

import argparse
import base64
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from screen_mapping import content_homographies
from sync_video import screen_content_size

from pupil_analysis.surface import load_intrinsics, map_points

ROOT = Path("recordings")
OUT = ROOT / "gaze_variants"
INK_BEFORE_S, INK_AFTER_S = 0.15, 0.25  # frames compared for the ink (hand-set)
INK_DARKER = 60  # grey levels (hand-set: anti-aliased black ink on the grey/blue chart)
INK_MIN_AREA = 400  # px after a 5 px dilation (hand-set: drops the ~20 px cursor crosshair)
WIN_BEFORE_S, WIN_AFTER_S = 0.3, 0.5  # gaze shown around each stroke
SHIFT_PROBE_PX = 10.0
FIT_RANGE_PX, STEP_PX = 250, 2
CROP_PAD = 260  # screen px around the ink
CROP_W = 640  # page px


def video_frame(video: Path, t: float, wh: tuple[int, int], fmt: str = "gray") -> np.ndarray:
    ch = 1 if fmt == "gray" else 3
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1", "-pix_fmt", fmt, "-f",
           "rawvideo", "-"]  # fmt: skip
    buf = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(buf, np.uint8).reshape(wh[1], wh[0], ch).squeeze()


def ink_mask(before: np.ndarray, after: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    m = (before.astype(int) - after.astype(int)) > INK_DARKER
    keep = np.zeros_like(m)
    x0, y0, x1, y1 = box
    keep[y0:y1, x0:x1] = True
    m &= keep
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)))
    return m & np.isin(lab, [i for i in range(1, n) if st[i, 4] >= INK_MIN_AREA])


BASES = {  # base gaze: (folder, file kind, description)
    "filtered": ("2_filtered_smoothed", "filtered_smoothed", "recorded gaze (eye models mixed), < 0.6 dropped, 100 ms median"),
    "single_eye": ("8_single_usable_eye_smoothed", "single_eye", "most confident eye only, < 0.6 dropped, 100 ms median"),
}  # fmt: skip


def task_data(pid: str, block: str, task: str, base: str = "filtered") -> dict:
    pdir = ROOT / pid
    rec = next(p.parent for p in pdir.glob("*/info.player.json"))
    tl = pd.read_csv(pdir / f"{pid}_event_timeline.csv")
    sync = pd.read_csv(pdir / f"{pid}_sync_check.csv").groupby("clock").fitted_offset_s.first()
    off = float(sync["screen_recording"])
    video = pdir / f"{pid}_screen.mov"
    wh = screen_content_size(video)
    probe = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of",
             "csv=p=0", str(video)]  # fmt: skip
    fw, fh = (int(v) for v in subprocess.run(probe, capture_output=True, text=True, check=True).stdout.split(","))
    full = (fw, fh)
    K, D = load_intrinsics(rec)
    homs, _, _ = content_homographies(pdir, rec, tl, K, D, wh, sync["world_video"], off)

    stem = f"{pid}_{block}-{task}"
    folder, kind, base_desc = BASES[base]
    g = pd.read_csv(OUT / folder / f"{stem}_{kind}_gaze.csv")
    p = SHIFT_PROBE_PX
    gx = map_points(g.assign(x=g.x + p / 1280), homs, K, D)
    gy = map_points(g.assign(y=g.y + p / 720), homs, K, D)
    g["jxx"], g["jxy"] = (gx.sx - g.sx) / p, (gx.sy - g.sy) / p
    g["jyx"], g["jyy"] = (gy.sx - g.sx) / p, (gy.sy - g.sy) / p
    g = g.dropna(subset=["sx", "jxx", "jyx"])

    aois = pd.read_csv(pdir / f"{pid}_aois.csv")
    co = aois[(aois.block == block) & (aois.task == task) & (aois.aoi == "chart_other")].iloc[0]
    box = (int(co.x0), int(co.y0), int(co.x1), int(co.y1))
    s = tl[(tl.event == "annotation_stroke") & (tl.block == block) & (tl.task == task)].sort_values("start_pupil_s")
    chart = tl[(tl.event == "graph") & (tl.block == block) & (tl.task == task)].iloc[0]

    strokes, fit_parts = [], []
    for k, r in enumerate(s.itertuples()):
        t0, t1 = float(r.start_pupil_s), float(r.end_pupil_s)
        before = video_frame(video, t0 + off - INK_BEFORE_S, full)[: wh[1]]
        after_rgb = video_frame(video, t1 + off + INK_AFTER_S, full, "rgb24")[: wh[1]]
        m = ink_mask(before, cv2.cvtColor(after_rgb, cv2.COLOR_RGB2GRAY), box)
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            print(f"{stem} stroke {k + 1}: no ink found, skipped")
            continue
        cx0, cy0 = max(int(xs.min()) - CROP_PAD, 0), max(int(ys.min()) - CROP_PAD, 0)
        cx1, cy1 = min(int(xs.max()) + CROP_PAD, wh[0]), min(int(ys.max()) + CROP_PAD, wh[1])
        scale = CROP_W / (cx1 - cx0)
        crop = cv2.resize(
            after_rgb[cy0:cy1, cx0:cx1], (CROP_W, round((cy1 - cy0) * scale)), interpolation=cv2.INTER_AREA
        )
        _ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
        step = max(1, round(3 / scale))  # ink points about 3 page px apart
        sel = (xs % step == 0) & (ys % step == 0)
        w = g[(g.timestamp >= t0 - WIN_BEFORE_S) & (g.timestamp <= t1 + WIN_AFTER_S)]
        phase = np.where(w.timestamp < t0, 0, np.where(w.timestamp <= t1, 1, 2))
        strokes.append({
            "n": k + 1, "t_rel": round(t0 - float(chart.start_pupil_s), 2), "dur": round(t1 - t0, 2),
            "kept": str(r.kept) == "True", "img": base64.b64encode(jpg.tobytes()).decode(),
            "crop": [cx0, cy0, round(scale, 5)],
            "ink": np.c_[xs[sel], ys[sel]].astype(int).tolist(),
            "g": np.c_[w[["sx", "sy", "jxx", "jxy", "jyx", "jyy"]].to_numpy().round(3), phase].tolist(),
        })  # fmt: skip
        dt = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
        fit_parts.append((w[phase == 1], dt))

    grid = np.arange(-FIT_RANGE_PX, FIT_RANGE_PX + 1, STEP_PX).astype(float)

    def dists(parts, dx: float, dys: np.ndarray) -> np.ndarray:
        """Distance (screen px) of every pen-down sample to its stroke's ink, per dy: (len(dys), n samples)."""
        out = []
        for w, dt in parts:
            a = w[["sx", "sy", "jxx", "jxy", "jyx", "jyy"]].to_numpy()
            x = (a[:, 0] - a[:, 2] * dx)[None, :] - a[:, 4][None, :] * dys[:, None]
            y = (a[:, 1] - a[:, 3] * dx)[None, :] - a[:, 5][None, :] * dys[:, None]
            xi = np.clip(np.round(x).astype(int), 0, dt.shape[1] - 1)
            yi = np.clip(np.round(y).astype(int), 0, dt.shape[0] - 1)
            out.append(dt[yi, xi])
        return np.concatenate(out, axis=1)

    def fit(parts) -> list[float]:
        best = (np.inf, 0.0, 0.0)
        for dx in grid:
            med = np.median(dists(parts, dx, grid), axis=1)
            i = int(np.argmin(med))
            if med[i] < best[0]:
                best = (float(med[i]), float(dx), float(grid[i]))
        return [best[1], best[2], round(best[0], 1)]

    def med_dist(parts, dx: float, dy: float) -> float:
        return float(np.median(dists(parts, dx, np.array([dy]))))

    overall = fit(fit_parts)
    for st, part in zip(strokes, fit_parts):
        st["fit"] = fit([part]) if len(part[0]) else None
    refs = {"none": [0.0, 0.0]}
    for folder, kind, name in [("3_validation_shift", "validation_shift", "validation"),
                               ("4_cross_shift", "cross_shift", "cross"), ("5_next_shift", "next_shift", "Next")]:  # fmt: skip
        pj = OUT / folder / f"{stem}_{kind}.provenance.json"
        if pj.exists():
            c = json.loads(pj.read_text())["gaze"]["correction"]
            if c.get("shift_dx_px") is not None:
                refs[name] = [c["shift_dx_px"], c["shift_dy_px"]]
    if base != "filtered":  # the reference shifts were measured on the recorded gaze
        refs = {"none": [0.0, 0.0]}
    print(f"{stem} ({base}): {len(strokes)} strokes, fit {overall[:2]} world px, median distance {overall[2]} screen px "
          f"(none: {med_dist(fit_parts, 0, 0):.1f})")  # fmt: skip
    return {"id": f"{pid}/{block}/{task}/{base}", "label": f"P{int(pid.lstrip('p')):02d} {block} / {task} · {base.replace('_', ' ')}",
            "pid": pid, "block": block, "task": task, "base": base, "base_desc": base_desc, "fit": overall, "refs": refs, "strokes": strokes,
            "j_med": [round(float(np.median(np.hypot(g.jxx, g.jxy))), 2), round(float(np.median(np.hypot(g.jyx, g.jyy))), 2)]}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "tasks",
        nargs="+",
        help="pid/block/task[/base], base filtered (default) or single_eye "
        "(needs that version rendered), e.g. p2/area/range/single_eye",
    )
    ap.add_argument("--out", type=Path, default=OUT / "shift_picker.html")
    args = ap.parse_args()
    data = [task_data(*t.split("/")) for t in args.tasks]
    settings = {"win": [WIN_BEFORE_S, WIN_AFTER_S], "fit_range": FIT_RANGE_PX, "step": STEP_PX}
    page = (Path(__file__).with_name("shift_picker_template.html").read_text()
            .replace("__DATA__", json.dumps({"tasks": data, "settings": settings})))  # fmt: skip
    args.out.write_text(page)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
