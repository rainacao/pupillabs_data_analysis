"""LHIPA (Low/High Index of Pupillary Activity, Duchowski et al. CHI 2020) per task, for several participants.

    uv run python scripts/task_lhipa.py recordings/p2 recordings/p3 recordings/p4 recordings/p5 recordings/p6

Writes `<pid>_lhipa[_conf60].csv`, one row per task (all 15, stacked area's relative tasks included). Lower LHIPA =
more load. Same signal and windows as the pupil dilation measure: 2D diameter (px), `clean_eye`, the task window from
SKIP_CHART_S after chart onset to submit, the rest window = the whole fixation cross. p3 runs at confidence 0.6.
The equal-length check (`lhipa_first`) uses the shortest task window among the participants given, so run them
together. Columns: `pupil_analysis.lhipa.window_lhipa`; method and caveats: SPEC.md, "LHIPA".
"""

import argparse
from pathlib import Path

import pandas as pd
from task_pupil_dilation import task_windows

from pupil_analysis.lhipa import FIXED_LOF, sample_rate, window_lhipa
from pupil_analysis.pupil import DEFAULT_MIN_CONFIDENCE, confidence_suffix, load_pupil_diameter

CONFIDENCE = {"p3": 0.6}  # as in summary_figures.PUPIL_FILE (SPEC.md, "Confidence floor")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("participant_dirs", type=Path, nargs="+")
    ap.add_argument("--lof", type=int, default=FIXED_LOF, help=f"low-frequency wavelet level (default {FIXED_LOF})")
    args = ap.parse_args()
    windows, pupil = {}, {}
    for pdir in args.participant_dirs:
        pid = pdir.name
        windows[pid] = task_windows(pd.read_csv(pdir / f"{pid}_event_timeline.csv"), drop=set())
        rec = next(p.parent for p in pdir.glob("*/info.player.json"))
        conf = CONFIDENCE.get(pid, DEFAULT_MIN_CONFIDENCE)
        pupil[pid] = (load_pupil_diameter(rec, min_confidence=conf, measure="2d"), conf)
    first_s = min(float((w.task_end - w.task_from).min()) for w in windows.values())
    print(f"equal-length window (shortest task window): {first_s:.2f} s; lof = {args.lof}")
    for pdir in args.participant_dirs:
        pid = pdir.name
        px, conf = pupil[pid]
        fs = sample_rate(px)
        r = window_lhipa(px, windows[pid], fs, lof=args.lof, first_s=first_s).assign(fs_hz=fs, first_s=first_s)
        out = pdir / f"{pid}_lhipa{confidence_suffix(conf)}.csv"
        r.to_csv(out, index=False)
        cols = ["block", "source_task", "task_duration_s", "lhipa", "lhipa_paper", "lhipa_paper_lof", "lhipa_interp",
                "lhipa_first", "lhipa_rest", "lhipa_coverage"]  # fmt: skip
        with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 200):
            print(f"{pid}: {fs:.2f} Hz\n{r[cols].to_string(index=False)}\nwrote {out}")


if __name__ == "__main__":
    main()
