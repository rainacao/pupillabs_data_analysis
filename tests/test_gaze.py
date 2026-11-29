import numpy as np
import pandas as pd
import pytest

from pupil_analysis.gaze import correct_gaze


def test_correct_gaze_interpolates_between_validations_and_clamps_outside():
    offsets = pd.DataFrame({"t": [10.0, 20.0], "dx": [0.0, 0.1], "dy": [-0.02, -0.04], "n": [160, 160]})
    gaze = pd.DataFrame({"timestamp": [0.0, 15.0, 30.0], "x": [0.5, 0.5, 0.5], "y": [0.5, 0.5, 0.5]})
    out = correct_gaze(gaze, offsets)
    assert out.x.tolist() == pytest.approx([0.5, 0.45, 0.4])
    assert out.y.tolist() == pytest.approx([0.52, 0.53, 0.54])
    assert gaze.x.tolist() == [0.5, 0.5, 0.5]  # input untouched


def test_correct_gaze_without_validations_is_a_no_op():
    gaze = pd.DataFrame({"timestamp": [1.0], "x": [0.3], "y": [0.7]})
    assert correct_gaze(gaze, pd.DataFrame(columns=["t", "dx", "dy", "n"])).equals(gaze)


def test_smooth_gaze_drops_low_confidence_and_removes_a_spike():
    from pupil_analysis.gaze import smooth_gaze

    t = np.arange(0, 1, 1 / 240)
    x = np.full(len(t), 0.5)
    x[120] = 0.9  # one-sample spike
    conf = np.ones(len(t))
    conf[60:70] = 0.2  # dropped: their bins stay empty
    df = pd.DataFrame({"timestamp": t, "x": x, "y": 0.5, "confidence": conf})
    g = smooth_gaze(df, 0.0, 1.0, 0.6, 120, 0.1)
    assert np.allclose(g.x, 0.5)  # spike removed by the running median
    assert len(g) == 120 - 5  # 10 dropped samples at 240 Hz = 5 empty 120 Hz bins
    assert (g.confidence >= 0.6).all()
