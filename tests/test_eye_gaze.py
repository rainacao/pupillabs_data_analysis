import numpy as np
import pandas as pd

from pupil_analysis.eye_gaze import combine, project_norm, select_eyes

K = np.array([[800.0, 0, 640], [0, 800.0, 360], [0, 0, 1]])
D = np.zeros(5)


def samples(eye, t, x, conf):
    return pd.DataFrame({"timestamp": t, "eye": eye, "confidence": conf, "x": x, "y": 0.5,
                         "gx": 0.0, "gy": 0.0, "gz": 500.0})  # fmt: skip


def test_project_norm_centre():
    assert np.allclose(project_norm(np.array([[0.0, 0.0, 500.0]]), K, D), [[0.5, 0.5]])


def test_select_eyes_drops_poor_eye():
    t = np.arange(0, 1, 0.01)
    eg = pd.concat([samples(0, t, 0.4, np.where(t < 0.5, 0.3, 0.95)), samples(1, t, 0.5, 0.99)])
    out = select_eyes(eg, pd.DataFrame([{"start": 0.0, "end": 1.0}]), 0.8, 0.9)
    assert out.eyes.iloc[0] == "1" and np.isclose(out.good_frac_0.iloc[0], 0.5)
    both_bad = select_eyes(eg.assign(confidence=0.5), pd.DataFrame([{"start": 0.0, "end": 1.0}]), 0.8, 0.9)
    assert len(both_bad.eyes.iloc[0]) == 1  # the better one is still kept


def test_combine_drops_low_conf_and_smooths_spikes():
    t = np.arange(0, 1, 1 / 120) + 1 / 240
    x = np.full(len(t), 0.5)
    x[60] = 0.9  # a one-sample spike
    eg = pd.concat([samples(1, t, x, 1.0), samples(0, t, 0.1, 0.2)])
    raw = combine(eg, "01", 0.0, 1.0, 0.6, 120, 0)
    assert np.isclose(raw.x.max(), 0.9) and (raw.n_eyes == 1).all()  # eye 0 below 0.6 never used
    sm = combine(eg, "1", 0.0, 1.0, 0.6, 120, 0.1)
    assert np.allclose(sm.x, 0.5)


def test_usable_eyes_and_eyes_present():
    from pupil_analysis.eye_gaze import combine, usable_eyes

    t = np.arange(0, 1, 1 / 120)
    e0 = pd.DataFrame({"timestamp": t, "eye": 0, "confidence": 0.9, "x": 0.4, "y": 0.5, "gx": 0, "gy": 0, "gz": 1})
    e1 = e0.assign(eye=1, x=0.6, confidence=np.where(t < 0.2, 0.3, 0.9))  # eye 1: 80% >= 0.8
    eg = pd.concat([e0, e1])
    iv = pd.DataFrame({"start": [0.0], "end": [1.0]})
    assert usable_eyes(eg, iv)[0] == "01"
    assert usable_eyes(eg, iv, min_good_frac=0.85)[0] == "0"
    g = combine(eg, "01", 0.0, 1.0, 0.6, 120, 0).dropna(subset=["x"])
    early, late = g[g.timestamp < 0.19], g[g.timestamp > 0.21]
    assert (early.eyes_present == "0").all() and np.allclose(early.x, 0.4)  # eye 1 out: eye 0 alone
    assert (late.eyes_present == "01").all() and np.allclose(late.x, 0.5)  # both averaged
