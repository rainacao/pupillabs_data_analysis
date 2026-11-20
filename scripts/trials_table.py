"""Write `P<NN>_trials.csv` (one row per chart trial) into each participant's folder.

    uv run python scripts/trials_table.py recordings/p2 recordings/p3 ...

Reads `<pid>_event_timeline.csv` (scripts/event_timeline.py). Columns: trial order, chart type, task, completion time
(chart shown -> submitted, s), number of marks drawn and erased, the answer and whether it was correct, and the six
NASA-TLX ratings given after that chart. See `pupil_analysis.trials`.
"""

import argparse
from pathlib import Path

import pandas as pd

from pupil_analysis.trials import trials_filename, trials_table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("participant_dirs", nargs="+", type=Path)
    args = ap.parse_args()
    for pdir in args.participant_dirs:
        pid = pdir.name
        out = pdir / trials_filename(pid)
        table = trials_table(pd.read_csv(pdir / f"{pid}_event_timeline.csv"), out.name.split("_")[0])
        table.to_csv(out, index=False)
        n_tlx = int(table.tlx_effort.notna().sum())
        print(f"{out}: {len(table)} trials, {int(table.is_correct.astype(str).eq('True').sum())} correct, "
              f"{int(table.n_marks.sum())} marks, TLX for {n_tlx}")  # fmt: skip


if __name__ == "__main__":
    main()
