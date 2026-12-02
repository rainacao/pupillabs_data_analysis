"""Render one task's video in five gaze versions side by side in folders, plus a fixation / shift summary.

    PYTHONPATH=scripts uv run python scripts/render_gaze_variants.py p5 --tasks area/range
    PYTHONPATH=scripts uv run python scripts/render_gaze_variants.py p2 p5 --tasks area/range line/value --jobs 3

Writes `recordings/gaze_variants/<n>_<name>/<pid>_<block>-<task>_<kind>.mp4` (+ `.provenance.json`, `_gaze.csv`,
`_fixations.csv`), using `scripts/raw_gaze_video.py`:

1. `1_raw`: Capture's recorded gaze as it is (eye models mixed, every confidence drawn, no smoothing, no shift).
2. `2_filtered_smoothed`: the same gaze, samples < 0.6 confidence dropped, 100 ms running median (`--recorded filtered`).
3. `3_validation_shift`: 2 + the validation offset at chart onset (`--recorded validation`).
4. `4_cross_shift`: 2 + this task's fixation-cross offset (`--recorded cross`).
5. `5_next_shift`: 2 + the offset that puts the last fixation before the Next press on the Next button (`--recorded next`).
6. `6_usable_eyes_smoothed`: per-eye gaze, not the recorded one. Usable eye = >= 75% of its samples over all charts
   at confidence >= 0.8; both usable -> averaged, and where one drops out the other alone (noted per bin and counted);
   samples < 0.6 dropped, 100 ms running median, no shift (`--usable-eyes`).
7. `7_validation_cross_shift`: 2 + the validation offset, then the cross offset measured on the validation-shifted
   gaze (as `videos_aoi`, but always applied); the video starts 1 s before the chart (`--recorded validation_cross`).
8. `8_single_usable_eye_smoothed`: per-eye gaze from ONLY the eye with the larger share of chart samples at
   confidence >= 0.8 (named in the title, the world-panel label and the strip); < 0.6 dropped, 100 ms median, no
   shift; starts 1 s before the chart (`--single-eye`).
10. `10_single_eye_next_shift`: 8 + the Next-button shift measured on its own fixations (`--single-eye --next-shift`).

Fixations: Pupil Player's dispersion algorithm on the unsmoothed gaze (confidence > 0.6): the recorded gaze in 1-5
(3-5 only move them), the usable-eye gaze in 6. `recordings/gaze_variants/fixation_summary.csv`: per participant, task and version, the
fixation count, the first and last fixation's start (s from chart onset), and the shift applied (world px).
"""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path("recordings")
OUT = ROOT / "gaze_variants"
VARIANTS = {  # folder: (raw_gaze_video.py flags, file kind)
    "1_raw": ([], "raw"),
    "2_filtered_smoothed": (["--recorded", "filtered"], "filtered_smoothed"),
    "3_validation_shift": (["--recorded", "validation"], "validation_shift"),
    "4_cross_shift": (["--recorded", "cross"], "cross_shift"),
    "5_next_shift": (["--recorded", "next"], "next_shift"),
    "6_usable_eyes_smoothed": (["--usable-eyes"], "usable_eyes"),
    "7_validation_cross_shift": (["--recorded", "validation_cross", "--pre-chart-s", "1"], "validation_cross_shift"),
    "8_single_usable_eye_smoothed": (["--single-eye", "--pre-chart-s", "1"], "single_eye"),
    "10_single_eye_next_shift": (["--single-eye", "--next-shift", "--pre-chart-s", "1"], "single_eye_next_shift"),
}


def render(pid: str, block: str, task: str, folder: str) -> str:
    flags, _ = VARIANTS[folder]
    log = OUT / folder / "logs" / f"{pid}_{block}-{task}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["uv", "run", "python", "scripts/raw_gaze_video.py", str(ROOT / pid), block, task,
           "--out-dir", f"../gaze_variants/{folder}", "--fixations-csv", *flags]  # fmt: skip
    with log.open("w") as fh:
        ok = subprocess.run(cmd, check=False, stdout=fh, stderr=subprocess.STDOUT).returncode == 0
    return f"{pid} {block}/{task} {folder}: {'ok' if ok else f'FAILED, see {log}'}"


def summary_row(pid: str, block: str, task: str, folder: str) -> dict:
    _, kind = VARIANTS[folder]
    stem = OUT / folder / f"{pid}_{block}-{task}_{kind}"
    prov = json.loads(stem.with_suffix(".provenance.json").read_text())
    f = pd.read_csv(f"{stem}_fixations.csv").sort_values("start_s")
    corr = prov["gaze"]["correction"] or {}
    chart_s = prov["task"]["chart_pupil_s"][1] - prov["task"]["chart_pupil_s"][0]
    in_chart = f[f.in_chart.astype(bool)]
    return {
        "participant": pid, "block": block, "task": task, "version": folder,
        "n_fixations_video": len(f), "n_fixations_chart": len(in_chart),
        "first_fixation_start_s": f.start_s.iloc[0] if len(f) else None,
        "last_fixation_start_s": f.start_s.iloc[-1] if len(f) else None,
        "first_fixation_start_chart_s": in_chart.start_s.iloc[0] if len(in_chart) else None,
        "last_fixation_start_chart_s": in_chart.start_s.iloc[-1] if len(in_chart) else None,
        "video_start_s": round(prov["window"]["start_pupil_s"] - prov["task"]["chart_pupil_s"][0], 3),
        "chart_duration_s": round(chart_s, 3),
        "shift_dx_px": corr.get("shift_dx_px"), "shift_dy_px": corr.get("shift_dy_px"),
        "eyes": corr.get("eyes"),
        "chart_one_eye_share": (round(corr["chart_bins_eye0_alone"] + corr["chart_bins_eye1_alone"], 4)
                                if "chart_bins_eye0_alone" in corr else None),
        "gaze": corr.get("label", "recorded gaze, no change"),
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pids", nargs="+")
    ap.add_argument("--tasks", nargs="+", default=["area/range"], help="block/task, e.g. area/range")
    ap.add_argument("--versions", nargs="+", choices=list(VARIANTS),
                    help="default: all fixed versions, or none when --shift is given")  # fmt: skip
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--shift", type=float, nargs=2, action="append", metavar=("DX", "DY"),
                    help="render 9_manual_shift/<dx>_<dy>/ with this shift (world px, +y = gaze was above the "
                         "target), on version 2's gaze, from 1 s before the chart; repeatable")  # fmt: skip
    ap.add_argument(
        "--shift-base",
        choices=["filtered", "single_eye"],
        default="filtered",
        help="gaze the --shift is applied to: version 2 (recorded, filtered) or version 8 (single eye)",
    )
    args = ap.parse_args()
    versions = args.versions if args.versions is not None else ([] if args.shift else list(VARIANTS))
    for dx, dy in args.shift or []:
        tag = f"{dx:+.0f}_{dy:+.0f}"
        if args.shift_base == "single_eye":
            key = f"9_manual_shift/single_eye_{tag}"
            VARIANTS[key] = (["--single-eye", "--shift", str(dx), str(dy), "--pre-chart-s", "1"],
                             f"single_eye_shift_{tag}")  # fmt: skip
        else:
            key = f"9_manual_shift/{tag}"
            VARIANTS[key] = (["--recorded", "manual", "--shift", str(dx), str(dy), "--pre-chart-s", "1"],
                             f"manual_shift_{tag}")  # fmt: skip
        versions.append(key)
    jobs = [(p, *bt.split("/"), v) for p in args.pids for bt in args.tasks for v in versions]
    with ThreadPoolExecutor(args.jobs) as ex:
        for msg in ex.map(lambda j: render(*j), jobs):
            print(msg, flush=True)
    rows = []
    for j in jobs:
        try:
            rows.append(summary_row(*j))
        except FileNotFoundError as e:
            print(f"no summary for {j}: {e}")
    path = OUT / "fixation_summary.csv"
    new = pd.DataFrame(rows)
    if path.exists():  # keep rows not rerun
        old = pd.read_csv(path)
        keys = ["participant", "block", "task", "version"]
        old = old[~old.set_index(keys).index.isin(new.set_index(keys).index)]
        new = pd.concat([old, new]).sort_values(keys)
    new.round(3).to_csv(path, index=False)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
