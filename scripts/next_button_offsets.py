"""Next-button gaze offsets per task, and an independent check against the answer click.

    uv run python scripts/next_button_offsets.py p2 p3 p4 p5 p6
    uv run python scripts/next_button_offsets.py p4 --tasks line/value

Writes `recordings/next_button_offsets.csv`: one row per participant and task with the offset
(`pupil_analysis.next_button`, as `scripts/raw_gaze_video.py --next-correction` applies it) and the check.

Check (independent of the Next button): reVISit's answer click comes before Next. For each gaze version, the
median mapped gaze over the 0.3 s before the click vs the chosen option's box (`screen_mapping.click_check`,
0 px = inside). Versions: `raw` (recorded gaze), `standard` (validation offset + cross drift where kept, the
AOI videos), `next` (raw minus the Next-button offset). Gaze with confidence >= 0.6, as the screen mapping uses.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from raw_gaze_video import NEXT_MAX_GAP_S, apply_corrections, apply_next_correction, raw_fixations
from screen_mapping import click_check, content_homographies
from sync_video import screen_content_size

from pupil_analysis.io import load_frame_lookup, load_gaze
from pupil_analysis.surface import load_intrinsics, map_points

ROOT = Path("recordings")
TASKS = ["line/value", "stackarea/value-absolute"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pids", nargs="+")
    ap.add_argument("--tasks", nargs="+", default=TASKS, help="block/task (default: %(default)s)")
    args = ap.parse_args()
    rows = []
    for pid in args.pids:
        pdir = ROOT / pid
        rec = next(p.parent for p in pdir.glob("*/info.player.json"))
        tl = pd.read_csv(pdir / f"{pid}_event_timeline.csv")
        sync = pd.read_csv(pdir / f"{pid}_sync_check.csv").groupby("clock").fitted_offset_s.first()
        K, D = load_intrinsics(rec)
        wh = screen_content_size(pdir / f"{pid}_screen.mov")
        homs, _, _ = content_homographies(pdir, rec, tl, K, D, wh, sync["world_video"], sync["screen_recording"])
        frame_ts = load_frame_lookup(rec).timestamp.to_numpy()
        aois = pd.read_csv(pdir / f"{pid}_aois.csv")
        raw_all = load_gaze(rec, min_confidence=0.6, source="recorded")
        for bt in args.tasks:
            block, task = bt.split("/")
            this = tl[(tl.block == block) & (tl.task == task)]
            g = this[this.event == "graph"].iloc[0]
            t0, t1 = float(g.start_pupil_s), float(g.end_pupil_s)
            gaze = raw_all[(raw_all.timestamp >= t0 - 1) & (raw_all.timestamp <= t1 + 1)]
            fix = raw_fixations(rec, t0 - 1, t1 + 1)
            std, _, std_info = apply_corrections(rec, pdir, block, task, gaze, fix, t0)
            nxt, _, o = apply_next_correction(pdir, block, task, gaze, fix, t1, frame_ts, homs, K, D, NEXT_MAX_GAP_S)
            row = {"participant": pid, "block": block, "task": task, "applied": o["applied"], "reason": o["reason"],
                   "dx_px": o["dx_px"], "dy_px": o["dy_px"],
                   "offset_px": float(np.hypot(o["dx_px"], o["dy_px"])) if o["applied"] else np.nan,
                   "fix_start_rel_press_s": o.get("fix_start_rel_s"), "fix_end_rel_press_s": o.get("fix_end_rel_s"),
                   "fix_duration_ms": o.get("fix_duration_ms"),
                   "standard_label": std_info["label"]}  # fmt: skip
            ev = this[this.event == "answer_select"]
            for name, gz in [("raw", gaze), ("standard", std), ("next", nxt if o["applied"] else None)]:
                if gz is None:
                    row[f"click_dist_{name}_px"] = np.nan
                    continue
                cl, _ = click_check(ev, map_points(gz, homs, K, D), aois)
                row[f"click_dist_{name}_px"] = float(cl.dist_px.iloc[-1]) if len(cl) else np.nan
            rows.append(row)
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items() if k != "standard_label"})
    out = pd.DataFrame(rows)
    out.round(3).to_csv(ROOT / "next_button_offsets.csv", index=False)
    print(f"wrote {ROOT / 'next_button_offsets.csv'}")


if __name__ == "__main__":
    main()
