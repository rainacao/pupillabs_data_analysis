import math

import numpy as np
import pandas as pd
import pywt

from pupil_analysis.lhipa import lhipa, lhipa_count, modmax, task_signal, window_lhipa


def modmax_listing(d):
    """IPA paper, Listing 2, verbatim apart from xrange -> range."""
    m = [0.0] * len(d)
    for i in range(len(d)):
        m[i] = math.fabs(d[i])
    t = [0.0] * len(d)
    for i in range(len(d)):
        ll = m[i - 1] if i >= 1 else m[i]
        oo = m[i]
        rr = m[i + 1] if i < len(d) - 2 else m[i]
        if (ll <= oo and oo >= rr) and (ll < oo or oo > rr):
            t[i] = math.sqrt(d[i] ** 2)
        else:
            t[i] = 0.0
    return t


def lhipa_listing(d, tt):
    """LHIPA paper, Listing 1, verbatim apart from Python 3 (int index, range) and `tt` passed in."""
    w = pywt.Wavelet("sym16")  # ty: ignore[missing-attribute]
    maxlevel = pywt.dwt_max_level(len(d), filter_len=w.dec_len)
    hif, lof = 1, int(maxlevel / 2)
    cD_H = pywt.downcoef("d", d, "sym16", "per", level=hif)
    cD_L = pywt.downcoef("d", d, "sym16", "per", level=lof)
    cD_H[:] = [x / math.sqrt(2**hif) for x in cD_H]
    cD_L[:] = [x / math.sqrt(2**lof) for x in cD_L]
    cD_LH = cD_L
    for i in range(len(cD_L)):
        cD_LH[i] = cD_L[i] / cD_H[int(((2**lof) / (2**hif)) * i)]
    cD_LHm = modmax_listing(cD_LH)
    lambda_univ = np.std(cD_LHm) * math.sqrt(2.0 * np.log2(len(cD_LHm)))
    cD_LHt = pywt.threshold(cD_LHm, lambda_univ, mode="less")
    ctr = 0
    for i in range(len(cD_LHt)):
        if math.fabs(cD_LHt[i]) > 0:
            ctr += 1
    return float(ctr) / tt


def test_modmax_matches_listing():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 5, 50):
        d = rng.normal(size=n)
        d[n // 2] = d[n // 2 - 1] if n > 2 else d[0]  # include a plateau
        assert np.allclose(modmax(d), modmax_listing(list(d)))


def test_lhipa_matches_listing():
    rng = np.random.default_rng(1)
    for n in (1000, 1500, 9000):
        d = np.cumsum(rng.normal(size=n)) + 0.3 * rng.normal(size=n)
        assert lhipa(d, n / 120) == lhipa_listing(d.copy(), n / 120)


def test_lof_grows_with_length_and_short_is_nan():
    assert math.isnan(lhipa_count(np.random.default_rng(2).normal(size=100))["count"])
    assert lhipa_count(np.random.default_rng(2).normal(size=1000))["lof"] == 2
    assert lhipa_count(np.random.default_rng(2).normal(size=8000))["lof"] == 4


def two_eyes(fs=120.0, dur=10.0, offset=30.0):
    t = np.arange(0, dur, 1 / fs)
    sig = np.sin(2 * np.pi * 0.5 * t)
    e0 = pd.DataFrame({"timestamp": t, "eye": 0, "diameter_px": 40 + sig})
    e1 = pd.DataFrame({"timestamp": t, "eye": 1, "diameter_px": 40 + offset + sig})
    return pd.concat([e0, e1]).sort_values("timestamp").reset_index(drop=True)


def test_task_signal_no_step_when_an_eye_drops_out():
    pupil = two_eyes()
    pupil = pupil[~((pupil.eye == 1) & (pupil.timestamp > 5))]  # eye1 (30 px larger) gone after 5 s
    x, cov = task_signal(pupil, 0, 10, 120.0)
    assert cov == 1.0 and len(x) == 1200
    assert np.abs(np.diff(x)).max() < 0.1  # the 0.5 Hz sine moves < 0.03 px per bin; no 15 px step


def test_task_signal_gaps():
    pupil = two_eyes()
    pupil = pupil[~pupil.timestamp.between(4, 5)]
    x, cov = task_signal(pupil, 0, 10, 120.0)
    xi, _ = task_signal(pupil, 0, 10, 120.0, gaps="interpolate")
    assert len(x) < 1200 and len(xi) == 1200 and abs(cov - len(x) / 1200) < 1e-12
    assert not np.isnan(xi).any()


def test_window_lhipa_columns():
    pupil = two_eyes(dur=20.0)
    pupil["diameter_px"] += np.random.default_rng(3).normal(scale=0.2, size=len(pupil))
    w = pd.DataFrame([{"baseline_start": 0.0, "baseline_end": 5.0, "task_start": 5.0, "task_from": 7.5,
                       "task_end": 20.0, "task": "x"}])  # fmt: skip
    r = window_lhipa(pupil, w, 120.0, first_s=8.0).iloc[0]
    assert r.task == "x" and r.lhipa > 0 and r.lhipa_rest > 0 and r.lhipa_first > 0 and r.lhipa_paper > 0
    assert r.lhipa_coverage == 1.0 and np.isclose(r.lhipa, r.lhipa_count / 12.5)  # 1500 samples / 120 Hz
    assert np.isclose(r.lhipa_window, r.lhipa_count / 12.5)
    assert r.lhipa_paper_lof == 2  # 12.5 s x 120 Hz = 1500 samples


def test_white_noise_reference():
    """The noise level the data are compared with in the notebook (SPEC.md, "LHIPA")."""
    rng = np.random.default_rng(0)
    v = [lhipa(rng.normal(size=1500), 1500 / 123.93, lof=2) for _ in range(200)]
    assert 9.5 < np.mean(v) < 10.7


def test_fixed_lof():
    d = np.random.default_rng(4).normal(size=8000)
    assert lhipa_count(d)["lof"] == 4 and lhipa_count(d, lof=2)["lof"] == 2
    assert lhipa_count(d, lof=2)["count"] > 0
    assert math.isnan(lhipa_count(d[:200], lof=4)["count"])  # lof above the maximum level
