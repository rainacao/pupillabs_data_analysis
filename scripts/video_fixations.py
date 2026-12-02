"""The fixations each rendered task video draws, as CSVs, and a table of counts.

    PYTHONPATH=scripts uv run python scripts/video_fixations.py p2 p3 p4 p5 p6
    PYTHONPATH=scripts uv run python scripts/video_fixations.py p4 --kinds raw cleaned

For every video in `recordings/<pid>/videos_<kind>/` (kinds: raw, corrected, next_corrected, eye_smoothed, cleaned,
cleaned_next, aoi) writes `<video>_fixations.csv` next to it: `id` (the number drawn), `start_s`, `end_s` (from
chart onset), `duration_ms`, `x`, `y` (normalized world position as drawn; NaN for aoi), `in_video`, `in_chart`.
Also adds `fixation_counts` to the video's `.provenance.json`, and writes `recordings/video_fixation_counts.csv`.

The fixations are recomputed the way each video was rendered:
- raw / corrected / next_corrected: `raw_gaze_video.raw_fixations` on Capture's recorded gaze (the corrections only
  move them, so start and duration are the same as raw).
- eye_smoothed: `raw_gaze_video.eye_selected_gaze` with the eyes in the provenance.
- cleaned / cleaned_next: `raw_gaze_video.auto_gaze` with the answer / Next choice.
- next_aligned: `raw_gaze_video.next_aligned_gaze`.
- aoi (`videos_aoi/*_sync.mp4`, `scripts/sync_video.py`): Pupil Player's exported fixations (`exports/*/fixations.csv`),
  detected on Player's post-hoc gaze.
"""

import argparse
import json
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from raw_gaze_video import auto_gaze, eye_selected_gaze, next_aligned_gaze, raw_fixations
from screen_mapping import content_homographies
from sync_video import load_fixations, screen_content_size

from pupil_analysis.io import load_frame_lookup
from pupil_analysis.surface import load_intrinsics

ROOT = Path("recordings")
KINDS = ["raw", "corrected", "next_corrected", "eye_smoothed", "cleaned", "cleaned_next", "next_aligned", "aoi"]
SOURCE = {"raw": "recorded gaze", "corrected": "recorded gaze", "next_corrected": "recorded gaze",
          "eye_smoothed": "selected eye", "cleaned": "chosen eye (answer-click fit)",
          "cleaned_next": "chosen eye (Next fit)", "next_aligned": "eye most accurate at the validations",
          "aoi": "Pupil Player export"}  # fmt: skip


@cache
def mapping(pdir: Path, rec: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """(homographies, K, D) for the screen mapping, as the videos use them."""
    tl = pd.read_csv(pdir / f"{pdir.name}_event_timeline.csv")
    sync = pd.read_csv(pdir / f"{pdir.name}_sync_check.csv").groupby("clock").fitted_offset_s.first()
    K, D = load_intrinsics(rec)
    wh = screen_content_size(pdir / f"{pdir.name}_screen.mov")
    homs, _, _ = content_homographies(pdir, rec, tl, K, D, wh, sync["world_video"], sync["screen_recording"])
    return homs, K, D


def task_times(p: dict) -> tuple[float, float, float, float, float]:
    """(chart start, chart end, cross start, video start, video end) from a provenance record (both video kinds)."""
    t, w = p["task"], p["window"]
    if "chart_pupil_s" in t:
        c0, c1 = t["chart_pupil_s"]
    else:
        c0, c1 = t["chart_onset_pupil_s"], t["chart_end_pupil_s"]
    return float(c0), float(c1), float(t["fixation_cross_pupil_s"][0]), float(w["start_pupil_s"]), float(w["end_pupil_s"])


def video_fixations(kind: str, prov: dict, pdir: Path, rec: Path, frame_ts: np.ndarray) -> pd.DataFrame:
    c0, c1, x0, v0, v1 = task_times(prov)
    block, task = prov["task"]["block"], prov["task"]["task"]
    if kind in ("raw", "corrected", "next_corrected"):
        f = raw_fixations(rec, v0 - 1.0, v1)
    elif kind == "eye_smoothed":
        g = prov["gaze"]["correction"]
        _, f, _ = eye_selected_gaze(rec, v0, v1, (x0, c1), g["mode"], float(g["smooth_median_s"]), frame_ts)
    elif kind in ("cleaned", "cleaned_next"):
        _, f, _ = auto_gaze(rec, pdir, block, task, v0, v1, (x0, c1), frame_ts,
                            "next" if kind == "cleaned_next" else "answer")  # fmt: skip
    elif kind == "next_aligned":
        homs, K, D = mapping(pdir, rec)
        _, f, _ = next_aligned_gaze(rec, pdir, block, task, v0, v1, c1, frame_ts, homs, K, D)
    else:
        f = load_fixations(rec).assign(x=np.nan, y=np.nan)
    f = f[(f.end > v0) & (f.start < v1)].copy()
    return pd.DataFrame({
        "id": f.id.astype(int), "start_s": f.start - c0, "end_s": f.end - c0, "duration_ms": f.duration_ms,
        "x": f.x, "y": f.y, "in_video": True, "in_chart": (f.start >= c0) & (f.start < c1),
    })  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pids", nargs="+")
    ap.add_argument("--kinds", nargs="+", default=KINDS, choices=KINDS)
    args = ap.parse_args()
    rows = []
    for pid in args.pids:
        pdir = ROOT / pid
        rec = next(p.parent for p in pdir.glob("*/info.player.json"))
        frame_ts = load_frame_lookup(rec).timestamp.to_numpy()
        for kind in args.kinds:
            suffix = "sync" if kind == "aoi" else kind
            for pj in sorted((pdir / f"videos_{kind}").glob(f"*_{suffix}.provenance.json")):
                prov = json.loads(pj.read_text())
                c0, c1, _, v0, v1 = task_times(prov)
                f = video_fixations(kind, prov, pdir, rec, frame_ts)
                stem = pj.name.removesuffix(".provenance.json")
                f.round(4).to_csv(pj.with_name(f"{stem}_fixations.csv"), index=False)
                chart = f[f.in_chart]
                counts = {"in_video": len(f), "in_chart": len(chart),
                          "chart_s": round(c1 - c0, 3), "video_s": round(v1 - v0, 3),
                          "per_s_chart": round(len(chart) / (c1 - c0), 3),
                          "mean_duration_ms_chart": round(float(chart.duration_ms.mean()), 1) if len(chart) else None,
                          "share_of_chart_fixating": round(float(chart.duration_ms.sum()) / 1000 / (c1 - c0), 3),
                          "source": SOURCE[kind], "file": f"{stem}_fixations.csv",
                          "in_chart_rule": "fixation starts between chart onset and the Next press"}  # fmt: skip
                prov["fixation_counts"] = counts
                pj.write_text(json.dumps(prov, indent=2) + "\n")
                rows.append({"participant": pid, "kind": kind, "block": prov["task"]["block"],
                             "task": prov["task"]["task"]} | {k: v for k, v in counts.items() if k != "file"})  # fmt: skip
                print(f"{pid} {kind:14s} {prov['task']['block']}/{prov['task']['task']}: {len(f)} in video, "
                      f"{len(chart)} during the chart")  # fmt: skip
    out = ROOT / "video_fixation_counts.csv"
    new = pd.DataFrame(rows)
    if out.exists():  # keep rows for participants / kinds not rerun
        old = pd.read_csv(out)
        keep = ~(old.participant.isin(args.pids) & old.kind.isin(args.kinds))
        new = pd.concat([old[keep], new]).sort_values(["participant", "kind", "block", "task"])
    new.to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
