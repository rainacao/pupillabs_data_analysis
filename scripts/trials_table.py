"""Write `P<NN>_trials.csv` (one row per chart trial) into each participant's folder.

    uv run python scripts/trials_table.py recordings/p2 recordings/p3 ...

Reads `<pid>_event_timeline.csv` (scripts/event_timeline.py). Columns: trial order, chart type, task, completion time
(chart shown -> submitted, s), number of marks drawn and erased, the answer and whether it was correct, the eye
events during the chart, and the six NASA-TLX ratings given after that chart. See `pupil_analysis.trials`.

Eye events, counted by their start within chart shown -> submitted:
- `n_blinks`: Pupil Player's blink detector (newest `exports/*/blinks.csv`);
- `n_fixations`: Pupil Player's fixation detector (same export's `fixations.csv`; dispersion 1.01 deg,
  140-300 ms on p2-p6, see its `fixation_report.csv`);
- `n_saccades`: velocity-based (Engbert & Kliegl, `pupil_analysis.saccades`) on each eye's pye3d rotation over the
  chart window, kept when both eyes show it.
- `frac_gaze_conf85`: fraction of Player gaze samples during the chart with confidence >= 0.85, a tracking-quality
  measure. Low values (P06 0.60 overall) mean poor tracking, so fixations and saccades are likely undercounted.
  (Player's fixation detector itself keeps gaze with confidence > 0.6: `scripts/check_fixation_detector.py`.)
A chart outside the export's time range gets NaN blinks and fixations.
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from pupil_analysis.io import load_pldata
from pupil_analysis.pupil import load_blinks
from pupil_analysis.saccades import binocular_saccades, detect_saccades, eye_angles
from pupil_analysis.trials import count_starts, trials_filename, trials_table


def export_range(rec: Path) -> tuple[float, float]:
    """Pupil-time range of the newest Player export (`export_info.csv`, "Absolute Time Range")."""
    info = pd.read_csv(max(rec.glob("exports/*/export_info.csv")), header=None, index_col=0).iloc[:, 0]
    a, b = info["Absolute Time Range"].split(" - ")
    return float(a), float(b)


def gaze_quality(rec: Path, t0: np.ndarray, t1: np.ndarray, floor: float = 0.85) -> np.ndarray:
    """Fraction of Player gaze samples (newest export's `gaze_positions.csv`) per window with confidence >= floor."""
    g = pd.read_csv(max(rec.glob("exports/*/gaze_positions.csv")), usecols=["gaze_timestamp", "confidence"])
    g = g.sort_values("gaze_timestamp")
    ts, ok = g.gaze_timestamp.to_numpy(), (g.confidence >= floor).to_numpy()
    out = []
    for a, b in zip(t0, t1):
        i, j = np.searchsorted(ts, a), np.searchsorted(ts, b)
        out.append(round(float(ok[i:j].mean()), 3) if j > i else np.nan)
    return np.array(out)


def saccade_counts(rec: Path, t0: np.ndarray, t1: np.ndarray) -> np.ndarray:
    """Binocular saccades starting in each window, detected on that window's eye-rotation signal."""
    rows = load_pldata(rec / "offline_data", "offline_pupil")
    out = []
    for a, b in zip(t0, t1):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                per_eye = [detect_saccades(*eye_angles(rows, eye, a, b)) for eye in (0, 1)]
            s = binocular_saccades(*per_eye)
            out.append(int(((s.onset >= a) & (s.onset < b)).sum()))
        except (IndexError, ValueError):  # an eye without enough samples in the window
            out.append(np.nan)
    return np.array(out, float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("participant_dirs", nargs="+", type=Path)
    args = ap.parse_args()
    for pdir in args.participant_dirs:
        pid = pdir.name
        out = pdir / trials_filename(pid)
        timeline = pd.read_csv(pdir / f"{pid}_event_timeline.csv")
        table = trials_table(timeline, out.name.split("_")[0])
        graph = timeline[timeline.event == "graph"].sort_values("start_unix_ms")
        t0, t1 = graph.start_pupil_s.to_numpy(), graph.end_pupil_s.to_numpy()
        rec = next(p.parent for p in pdir.glob("*/info.player.json"))
        covered = export_range(rec)
        fixations = pd.read_csv(max(rec.glob("exports/*/fixations.csv")))
        eye = {"n_blinks": count_starts(load_blinks(rec).start, t0, t1, covered),
               "n_fixations": count_starts(fixations.start_timestamp, t0, t1, covered),
               "n_saccades": saccade_counts(rec, t0, t1),
               "frac_gaze_conf85": gaze_quality(rec, t0, t1)}  # fmt: skip
        at = list(table.columns).index("is_correct") + 1
        for k, (name, v) in enumerate(eye.items()):
            whole = name.startswith("n_") and not np.isnan(v).any()
            table.insert(at + k, name, pd.array(v, dtype="Int64") if whole else v)
        table.to_csv(out, index=False)
        n_tlx = int(table.tlx_effort.notna().sum())
        print(f"{out}: {len(table)} trials, {int(table.is_correct.astype(str).eq('True').sum())} correct, "
              f"{int(table.n_marks.sum())} marks, TLX for {n_tlx}; blinks {table.n_blinks.sum():.0f}, fixations "
              f"{table.n_fixations.sum():.0f}, saccades {table.n_saccades.sum():.0f}")  # fmt: skip


if __name__ == "__main__":
    main()
