"""Annotation periods and their before/during/after windows (pupil_analysis.annotation)."""

import numpy as np
import pandas as pd

from pupil_analysis.annotation import bout_windows, merge_bouts, window_mean


def strokes(*pairs):
    return pd.DataFrame(pairs, columns=["start_pupil_s", "end_pupil_s"])


def test_merge_bouts():
    b = merge_bouts(strokes((10.0, 11.0), (11.5, 12.0), (14.0, 15.0)), gap_s=1.0)
    assert b.start.tolist() == [10.0, 14.0] and b.end.tolist() == [12.0, 15.0] and b.n_strokes.tolist() == [2, 1]
    assert len(merge_bouts(strokes((10.0, 11.0), (11.5, 12.0)), gap_s=0.5)) == 2  # gap 0.5 is not < 0.5


def test_bout_windows_stop_at_neighbours_and_chart():
    b = bout_windows(merge_bouts(strokes((4.0, 5.0), (6.0, 7.0)), 0.5), task_from=3.0, task_end=8.0, pre_s=3, post_s=3)
    assert b.before_from.tolist() == [3.0, 5.0]  # chart's analysed start; previous bout's end
    assert b.after_to.tolist() == [6.0, 8.0]  # next bout's start; chart end
    early = bout_windows(merge_bouts(strokes((1.0, 4.0)), 0.5), task_from=3.0, task_end=8.0, pre_s=3, post_s=3)
    assert early.during_from.iloc[0] == 3.0 and early.before_from.iloc[0] >= early.start.iloc[0]  # no before window


def test_window_mean_needs_coverage():
    t = np.arange(0, 1, 0.05) + 0.025
    v = np.where(t < 0.5, 1.0, np.nan)
    assert window_mean(t, v, 0, 1, min_s=0.5, bin_s=0.05) == 1.0
    assert np.isnan(window_mean(t, v, 0, 1, min_s=0.6, bin_s=0.05))
