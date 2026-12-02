"""Low/High Index of Pupillary Activity (LHIPA; Duchowski, Krejtz, Gehrer, Bafna & Bækgaard, CHI 2020).

`lhipa` follows the paper's Listing 1 line for line. `modmax` follows Listing 2 of the IPA paper (Duchowski et al.,
CHI 2018), which Listing 1 calls. Lower LHIPA = more cognitive load: high-frequency pupil oscillation is expected
to grow with load, and LHIPA counts the small low/high-frequency ratio maxima per second.

`task_signal` builds the pupil signal for one window from this project's per-eye samples. Its steps and why are in
SPEC.md, "LHIPA".
"""

import math

import numpy as np
import pandas as pd
import pywt

WAVELET = "sym16"  # as in the paper and in the IPA


def modmax(d: np.ndarray) -> np.ndarray:
    """Modulus maxima of `d`: |d[i]| where it is a local maximum of |d|, else 0 (IPA paper, Listing 2).

    A point is a maximum if it is >= both neighbours and strictly > at least one. At the first index the left
    neighbour is the point itself. As in the listing, the right neighbour is the point itself for the last *two*
    indices (`i < len(d) - 2`).
    """
    m = np.abs(np.asarray(d, float))
    n = len(m)
    ll = np.concatenate([m[:1], m[:-1]])
    rr = m.copy()
    rr[: max(n - 2, 0)] = m[1 : max(n - 1, 1)]
    peak = (ll <= m) & (m >= rr) & ((ll < m) | (m > rr))
    return np.where(peak, m, 0.0)


def lhipa_count(d: np.ndarray, wavelet: str = WAVELET, lof: int | None = None) -> dict:
    """The thresholded low/high-ratio modulus maxima of the evenly sampled signal `d` (paper, Listing 1).

    Returns `count` (maxima left after thresholding), `hif` and `lof` (the high and low wavelet levels), `n`
    (samples) and `threshold`. With `lof=None`, as in the paper, `lof` is half the maximum decomposition level, so
    it grows with the signal's length: for sym16, lof = 2 from 496 samples, 3 from 1984, 4 from 7936. A given `lof`
    holds the frequency band fixed instead (it needs `lof` <= the maximum level).
    `count` is NaN when `lof` <= `hif` (too short), or when a high-frequency coefficient is exactly 0 (the ratio is
    undefined).
    """
    d = np.asarray(d, float)
    w = pywt.Wavelet(wavelet)  # ty: ignore[missing-attribute]  (compiled extension, re-exported at runtime)
    maxlevel = pywt.dwt_max_level(len(d), filter_len=w.dec_len)
    hif = 1
    if lof is None:
        lof = int(maxlevel / 2)
    out = {"count": np.nan, "hif": hif, "lof": lof, "n": len(d), "threshold": np.nan}
    if lof <= hif or lof > maxlevel:
        return out
    cD_H = pywt.downcoef("d", d, wavelet, "periodization", level=hif) / math.sqrt(2**hif)
    cD_L = pywt.downcoef("d", d, wavelet, "periodization", level=lof) / math.sqrt(2**lof)
    idx = (2 ** (lof - hif) * np.arange(len(cD_L))).astype(int)  # Listing 1: cD_H[((2**lof)/(2**hif))*i]
    den = cD_H[idx]
    if (den == 0).any():
        return out
    cD_LHm = modmax(cD_L / den)
    lambda_univ = np.std(cD_LHm) * math.sqrt(2.0 * np.log2(len(cD_LHm)))
    cD_LHt = pywt.threshold(cD_LHm, lambda_univ, mode="less")  # values above the threshold -> 0
    return out | {"count": int((np.abs(cD_LHt) > 0).sum()), "threshold": float(lambda_univ)}


def lhipa(d: np.ndarray, duration_s: float, wavelet: str = WAVELET, lof: int | None = None) -> float:
    """LHIPA = thresholded low/high-ratio maxima per second of signal (paper, Listing 1; `lof` as in `lhipa_count`)."""
    return lhipa_count(d, wavelet, lof)["count"] / duration_s


def sample_rate(pupil: pd.DataFrame) -> float:
    """The eye cameras' rate, Hz: 1 / the median interval between one eye's consecutive samples."""
    dt = pupil.groupby("eye").timestamp.diff().dropna()
    return float(1 / dt.median())


def task_signal(pupil: pd.DataFrame, t0: float, t1: float, fs: float, col: str = "diameter_px",
                gaps: str = "drop", max_gap_samples: float = 2.5) -> tuple[np.ndarray, float]:  # fmt: skip
    """The two eyes' pupil signal over [t0, t1), evenly sampled at `fs`, and the fraction of grid points with data.

    1. Each eye is linearly interpolated onto the grid t0, t0 + 1/fs, ... Pupil Core's timestamps jitter around
       the camera rate, so binning at that rate would leave empty bins. A grid point counts as missing for an eye
       when the eye's samples on either side of it are more than `max_gap_samples` / fs apart (a blink or a
       removed artifact rather than one dropped frame).
    2. Each eye's mean over the window is subtracted. Wavelet detail coefficients ignore a constant, so this
       changes nothing while one eye is present. It keeps the eyes' different px sizes from making a step
       when one eye drops out.
    3. The eyes are averaged at each grid point, or one eye alone where only one has data.
    4. Points with neither eye: `gaps="drop"` leaves them out and joins the rest end to end, as the paper's code
       does after removing blinks (it runs on the list of remaining samples). `gaps="interpolate"` fills them
       linearly (leading/trailing gaps with the nearest value).
    """
    grid = t0 + np.arange(int(np.floor((t1 - t0) * fs))) / fs
    eyes = {}
    for eye, g in pupil[(pupil.timestamp >= t0 - 1) & (pupil.timestamp < t1 + 1)].groupby("eye"):
        t, d = g.timestamp.to_numpy(), g[col].to_numpy()
        if len(t) < 2:
            continue
        i = np.searchsorted(t, grid).clip(1, len(t) - 1)  # t[i-1] < grid <= t[i]
        ok = (t[i] - t[i - 1] <= max_gap_samples / fs) & (grid >= t[0]) & (grid <= t[-1])
        eyes[eye] = np.where(ok, np.interp(grid, t, d), np.nan)
    trace = pd.DataFrame(eyes, index=grid).reindex(columns=[0, 1])
    x = trace.sub(trace.mean()).mean(axis=1)
    coverage = float(x.notna().mean()) if len(x) else 0.0
    if gaps == "drop":
        return np.array(x.dropna(), float), coverage
    if gaps == "interpolate":
        return np.array(x.interpolate(limit_direction="both"), float), coverage
    raise ValueError(f"unknown gaps {gaps!r}")


FIXED_LOF = 2  # the level the paper's rule gives every window of 4-16 s at Pupil Core's ~124 Hz (SPEC.md, "LHIPA")


def window_lhipa(pupil: pd.DataFrame, windows: pd.DataFrame, fs: float, col: str = "diameter_px",
                 lof: int = FIXED_LOF, first_s: float | None = None) -> pd.DataFrame:  # fmt: skip
    """LHIPA per task window (`task_from` to `task_end`, Pupil s) and over the rest before it (fixation cross).

    Columns added to `windows` (carried through); gaps dropped unless stated:
    - `lhipa`: whole task window, levels fixed at hif = 1, `lof`, divided by the seconds of signal present
      (samples / fs) (primary). Also `lhipa_count`, `lhipa_coverage` (fraction of the window with data from at
      least one eye).
    - `lhipa_paper`: as the paper's listing: `lof` from the signal's length (`lhipa_paper_lof`), divided by the
      window's duration (last minus first timestamp, gaps included).
    - `lhipa_window`: as `lhipa`, divided by the window's duration like the paper (so missing data lowers it).
    - `lhipa_interp`: as `lhipa`, gaps interpolated (so signal seconds = window duration).
    - `lhipa_first`: as `lhipa`, over only the first `first_s` s of the task window, so every task has the same
      length (the paper's own check used the first 12 s of every trial). NaN if `first_s` is None.
    - `lhipa_rest`: as `lhipa`, over the rest window (`baseline_from` to `baseline_end`); `lhipa_rest_coverage`.
    """

    def per_signal_s(x: np.ndarray) -> float:
        return lhipa(x, len(x) / fs, lof=lof) if len(x) else np.nan

    rows = []
    for w in windows.to_dict("records"):
        t0, t1 = w.get("task_from", w["task_start"]), w["task_end"]
        b0, b1 = w.get("baseline_from", w["baseline_start"]), w["baseline_end"]
        x, cov = task_signal(pupil, t0, t1, fs, col)
        r, rp = lhipa_count(x, lof=lof), lhipa_count(x)
        out = {"lhipa": r["count"] / (len(x) / fs), "lhipa_count": r["count"], "lhipa_coverage": cov,
               "lhipa_paper": rp["count"] / (t1 - t0), "lhipa_paper_lof": rp["lof"],
               "lhipa_window": r["count"] / (t1 - t0)}  # fmt: skip
        out["lhipa_interp"] = per_signal_s(task_signal(pupil, t0, t1, fs, col, gaps="interpolate")[0])
        if first_s is None:
            out["lhipa_first"] = np.nan
        else:
            out["lhipa_first"] = per_signal_s(task_signal(pupil, t0, min(t0 + first_s, t1), fs, col)[0])
        xr, out["lhipa_rest_coverage"] = task_signal(pupil, b0, b1, fs, col)
        out["lhipa_rest"] = per_signal_s(xr)
        rows.append(dict(w) | out)
    return pd.DataFrame(rows)
