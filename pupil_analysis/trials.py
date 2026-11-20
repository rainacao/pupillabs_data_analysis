"""One row per chart trial: completion time, marks, answer correctness, eye events and the NASA-TLX ratings."""

import numpy as np
import pandas as pd

TLX = ["tlx_mental_demand", "tlx_physical_demand", "tlx_temporal_demand", "tlx_performance", "tlx_effort",
       "tlx_frustration"]  # fmt: skip


def trials_table(timeline: pd.DataFrame, participant: str) -> pd.DataFrame:
    """Build the trials table from an event timeline (`<pid>_event_timeline.csv`).

    Per chart slide (`graph` event), in the order shown:
    - `completion_time_s`: chart shown -> answer submitted;
    - `n_marks`: annotation strokes drawn (pen down -> pen up); `n_marks_erased`: of those, later erased;
    - `answer`, `correct_answer`, `is_correct`: the submitted choice;
    - the six TLX ratings (0-100) from the TLX slide after the chart (NaN if there was none).
    """
    graph = timeline[timeline.event == "graph"].sort_values("start_unix_ms")
    strokes = timeline[timeline.event == "annotation_stroke"]
    tlx = timeline[timeline.event == "tlx"].drop_duplicates(["block", "task"]).set_index(["block", "task"])
    rows = []
    for trial, g in enumerate(graph.to_dict("records"), 1):
        key = (g["block"], g["task"])
        s = strokes[(strokes.block == g["block"]) & (strokes.task == g["task"])]
        erased = int((~s.kept.astype(str).eq("True")).sum()) if len(s) else 0
        ratings = tlx.loc[key, TLX] if key in tlx.index else pd.Series(index=TLX, dtype=float)
        rows.append(
            {
                "participant": participant,
                "trial": trial,
                "block_index": g["block_index"],
                "chart_type": g["block"],
                "task": g["task"],
                "completion_time_s": round((g["end_unix_ms"] - g["start_unix_ms"]) / 1000, 3),
                "n_marks": len(s),
                "n_marks_erased": erased,
                "answer": g["answer"],
                "correct_answer": g["correct_answer"],
                "is_correct": g["is_correct"],
            }
            | ratings.to_dict()
        )
    return pd.DataFrame(rows)


def count_starts(starts, t0: np.ndarray, t1: np.ndarray, covered: tuple[float, float] | None = None) -> np.ndarray:
    """Number of events starting in each window [t0, t1) (Pupil s). Windows not fully inside `covered` (the time
    range the event detector ran over) get NaN."""
    st = np.sort(np.asarray(starts, float))
    n = (np.searchsorted(st, t1, side="left") - np.searchsorted(st, t0, side="left")).astype(float)
    if covered is not None:
        n[(t0 < covered[0]) | (t1 > covered[1])] = np.nan
    return n


def trials_filename(pid: str) -> str:
    """`p3` -> `P03_trials.csv`."""
    return f"P{int(pid.lstrip('pP')):02d}_trials.csv"
