"""Trials table (pupil_analysis.trials) on a small synthetic timeline."""

import numpy as np
import pandas as pd

from pupil_analysis.trials import TLX, count_starts, trials_filename, trials_table


def timeline() -> pd.DataFrame:
    rows = [
        {"event": "graph", "block": "line", "task": "value", "block_index": 1, "start_unix_ms": 1000.0,
         "end_unix_ms": 13500.0, "answer": "$5", "correct_answer": "$5", "is_correct": True},
        {"event": "annotation_stroke", "block": "line", "task": "value", "kept": True},
        {"event": "annotation_stroke", "block": "line", "task": "value", "kept": False},
        {"event": "tlx", "block": "line", "task": "value"} | {c: 10.0 * (i + 1) for i, c in enumerate(TLX)},
        {"event": "graph", "block": "area", "task": "range", "block_index": 2, "start_unix_ms": 20000.0,
         "end_unix_ms": 27000.0, "answer": "1 - 2", "correct_answer": "3 - 4", "is_correct": False},
    ]  # fmt: skip
    return pd.DataFrame(rows)


def test_trials_table():
    t = trials_table(timeline(), "P03")
    assert t.task.tolist() == ["value", "range"] and t.trial.tolist() == [1, 2]
    assert t.completion_time_s.tolist() == [12.5, 7.0]
    assert t.n_marks.tolist() == [2, 0] and t.n_marks_erased.tolist() == [1, 0]
    assert t.is_correct.tolist() == [True, False]
    assert t.tlx_mental_demand.iloc[0] == 10.0 and t.tlx_frustration.iloc[0] == 60.0
    assert np.isnan(t.tlx_effort.iloc[1])  # no TLX slide after the second chart


def test_trials_filename():
    assert trials_filename("p3") == "P03_trials.csv" and trials_filename("p12") == "P12_trials.csv"


def test_count_starts_by_window_and_coverage():
    t0, t1 = np.array([0.0, 10.0, 20.0]), np.array([10.0, 20.0, 30.0])
    n = count_starts([1.0, 9.99, 10.0, 25.0, 31.0], t0, t1, covered=(0.0, 25.0))
    assert n[0] == 2 and n[1] == 1 and np.isnan(n[2])  # [0,10) has 2; [10,20) has 1; [20,30) not covered
