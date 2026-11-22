"""Check `pupil_analysis.fixations` against Pupil Player: run it on Player's gaze mapping with Player's settings and
compare with Player's exported `fixations.csv`.

    uv run python scripts/check_fixation_detector.py recordings/p4 [--min-confidence 0.6 0.85]

A Player fixation counts as matched when ours starts within 1 ms of it. Reports counts, matched share and the
start/duration/position differences of matched pairs.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pupil_analysis.fixations import detect_fixations, gaze_3d
from pupil_analysis.io import load_pldata, player_gaze_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("participant_dirs", nargs="+", type=Path)
    ap.add_argument("--min-confidence", type=float, nargs="+", default=[0.6, 0.85])
    args = ap.parse_args()
    for pdir in args.participant_dirs:
        rec = next(p.parent for p in pdir.glob("*/info.player.json"))
        export = max(rec.glob("exports/*/fixations.csv"))
        player = pd.read_csv(export)
        span = player.start_timestamp.min() - 1, player.start_timestamp.max() + 1
        path = player_gaze_path(rec)
        if path is None:
            print(f"{pdir.name}: no Player gaze mapping")
            continue
        g = gaze_3d(load_pldata(path.parent, path.stem))
        g = g[(g.timestamp >= span[0]) & (g.timestamp <= span[1])]
        for c in args.min_confidence:
            ours = detect_fixations(g, min_confidence=c)
            j = np.searchsorted(ours.start.to_numpy(), player.start_timestamp.to_numpy())
            j = np.clip(j, 0, len(ours) - 1)
            hit = np.abs(ours.start.to_numpy()[j] - player.start_timestamp.to_numpy()) < 1e-3
            m = ours.iloc[j[hit]]
            pm = player[hit]
            print(f"{pdir.name} conf>{c}: Player {len(player)}, ours {len(ours)}, matched {hit.mean():.1%}; "
                  f"matched |duration diff| max {np.abs(m.duration_ms.to_numpy() - pm.duration.to_numpy()).max():.2f} ms, "
                  f"|pos diff| max {np.abs(m.x.to_numpy() - pm.norm_pos_x.to_numpy()).max():.2e}")  # fmt: skip


if __name__ == "__main__":
    main()
