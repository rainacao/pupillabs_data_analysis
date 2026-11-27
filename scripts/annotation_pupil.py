"""Pupil change before, during and after annotation periods, per participant.

    uv run python scripts/annotation_pupil.py p2 p4 p5
    uv run python scripts/annotation_pupil.py p2 p4 p5 --gap-s 0.5     # sensitivity: merge gap

Writes `recordings/figures/annotation_pupil.{png,pdf}` and `annotation_pupil.csv` (one row per annotation period).
Participants without strokes (p3, p6) are skipped.

Pupil signal: the same as `scripts/task_pupil_dilation.py`.
- 2D diameter, confidence >= 0.8, `clean_eye` filter, 50 ms bins (median per eye).
- Each eye's % change from its own baseline, the whole fixation cross before the task; then the mean of the eyes.
- The first 2.5 s of each chart (light adaptation) are left out (`SKIP_CHART_S`).
- All 15 tasks are used, including the two stacked-area "relative" tasks the dilation grid leaves out.

Annotation periods and windows: `pupil_analysis.annotation`. Strokes less than `--gap-s` apart (default 1 s, about the
pupil's response peak latency to a brief event, so closer strokes cannot be separated in the pupil) form one
period. Before = up to 3 s before it, after = up to 3 s after it, both cut at neighbouring periods, the light
adaptation and the chart's end. A window's mean needs at least 0.5 s of data (during: 0.15 s).

Figure:
- top row: the pupil trace locked to the period. Before and after are in seconds. During is stretched to a fixed
  width (0-100% of the period), because periods last from 0.1 s to several seconds. Thin lines are single periods;
  the thick line is their mean with a 95% CI, drawn where at least 3 periods have data.
- bottom row: each period's mean change in the three windows (grey, joined), and the mean with a 95% CI.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from task_pupil_dilation import BIN_S, MIN_CONFIDENCE, SKIP_CHART_S, task_windows

from pupil_analysis.annotation import bout_windows, merge_bouts, window_mean
from pupil_analysis.pupil import binned_trace, load_pupil_diameter, window_dilation
from pupil_analysis.trials import trials_filename

ROOT = Path("recordings")
OUT = ROOT / "figures"
PRE_S, POST_S = 3.0, 3.0
MIN_WINDOW_S, MIN_DURING_S = 0.5, 0.15
N_DURING = 10  # bins over the stretched period
DURING_W = 1.5  # drawn width of the stretched period, in the x-axis's seconds
MIN_N_TRACE = 3

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
LINE = "#2a78d6"  # palette slot 1 (one series per panel)
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})  # fmt: skip


def participant_bouts(pid: str, gap_s: float) -> tuple[pd.DataFrame, list[dict]]:
    """Per annotation period: window means (`before`, `during`, `after`, % change) and its trace segments."""
    pdir = ROOT / pid
    rec = next(p.parent for p in pdir.glob("*/info.player.json"))
    timeline = pd.read_csv(pdir / f"{pid}_event_timeline.csv")
    strokes = timeline[timeline.event == "annotation_stroke"]
    if strokes.empty:
        return pd.DataFrame(), []
    px = load_pupil_diameter(rec, min_confidence=MIN_CONFIDENCE, measure="2d")
    windows = window_dilation(px, task_windows(timeline, drop=set()), "diameter_px")
    rows, traces = [], []
    for w in windows.to_dict("records"):
        s = strokes[(strokes.block == w["block"]) & (strokes.task == w["source_task"])]
        if s.empty:
            continue
        tr = binned_trace(px, w["task_start"], w["task_end"], BIN_S, "diameter_px").reindex(columns=[0, 1])
        base = pd.Series({0: w["baseline_eye0_px"], 1: w["baseline_eye1_px"]})
        v = (100 * (tr / base - 1)).mean(axis=1).to_numpy(copy=True)
        t = w["task_start"] + tr.index.to_numpy() + BIN_S / 2
        v[t < w["task_from"]] = np.nan
        bouts = bout_windows(merge_bouts(s, gap_s), w["task_from"], w["task_end"], PRE_S, POST_S)
        for k, b in enumerate(bouts.to_dict("records"), 1):
            rows.append({
                "participant": trials_filename(pid).split("_")[0], "block": w["block"], "task": w["source_task"],
                "period": k, "n_strokes": b["n_strokes"], "start_s": b["start"] - w["task_start"],
                "duration_s": b["end"] - b["start"],
                "before_s": max(0.0, b["start"] - b["before_from"]), "after_s": max(0.0, b["after_to"] - b["end"]),
                "before": window_mean(t, v, b["before_from"], b["start"], MIN_WINDOW_S, BIN_S),
                "during": window_mean(t, v, b["during_from"], b["end"], MIN_DURING_S, BIN_S),
                "after": window_mean(t, v, b["end"], b["after_to"], MIN_WINDOW_S, BIN_S),
            })  # fmt: skip
            pre = np.full(round(PRE_S / BIN_S), np.nan)
            sel = (t >= b["before_from"]) & (t < b["start"])
            pre[((t[sel] - b["start"] + PRE_S) // BIN_S).astype(int).clip(0, len(pre) - 1)] = v[sel]
            post = np.full(round(POST_S / BIN_S), np.nan)
            sel = (t >= b["end"]) & (t < b["after_to"])
            post[((t[sel] - b["end"]) // BIN_S).astype(int).clip(0, len(post) - 1)] = v[sel]
            dur = np.full(N_DURING, np.nan)
            sel = (t >= b["during_from"]) & (t < b["end"]) & np.isfinite(v)
            if sel.any():
                k_bin = ((t[sel] - b["start"]) / (b["end"] - b["start"]) * N_DURING).astype(int).clip(0, N_DURING - 1)
                dur = pd.Series(v[sel]).groupby(k_bin).mean().reindex(range(N_DURING)).to_numpy()
            traces.append({"pre": pre, "during": dur, "post": post})
    return pd.DataFrame(rows), traces


def x_axis() -> np.ndarray:
    pre = -PRE_S + (np.arange(round(PRE_S / BIN_S)) + 0.5) * BIN_S
    dur = (np.arange(N_DURING) + 0.5) / N_DURING * DURING_W
    post = DURING_W + (np.arange(round(POST_S / BIN_S)) + 0.5) * BIN_S
    return np.r_[pre, dur, post]


def mean_ci(a: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.isfinite(a).sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.nanmean(a, axis=axis)
        se = np.nanstd(a, axis=axis, ddof=1) / np.sqrt(n)
        h = stats.t.ppf(0.975, np.maximum(n - 1, 1)) * se
    return m, h, n


def paired(df: pd.DataFrame, a: str, b: str) -> str:
    d = (df[a] - df[b]).dropna()
    if len(d) < 2:
        return f"{a} - {b}: n = {len(d)}"
    m, h, _ = mean_ci(d.to_numpy())
    return f"{a} − {b}: {float(m):+.1f} pp [{float(m - h):+.1f}, {float(m + h):+.1f}], n = {len(d)}"


def figure(per: dict[str, tuple[pd.DataFrame, list[dict]]], gap_s: float) -> None:
    names = list(per)
    fig, axes = plt.subplots(2, len(names), figsize=(3.6 * len(names) + 0.6, 6.6), sharey="row", squeeze=False,
                             gridspec_kw={"height_ratios": [1.25, 1], "hspace": 0.55, "wspace": 0.12})  # fmt: skip
    x = x_axis()
    for j, name in enumerate(names):
        df, traces = per[name]
        ax = axes[0, j]
        a = np.array([np.r_[tr["pre"], tr["during"], tr["post"]] for tr in traces])
        ax.axvspan(0, DURING_W, color=GRID, alpha=0.6, lw=0, zorder=0)
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        for row in a:
            ax.plot(x, row, color=MUTED, lw=0.5, alpha=0.35, zorder=2)
        m, h, n = mean_ci(a)
        ok = n >= MIN_N_TRACE
        mm, hh = np.where(ok, m, np.nan), np.where(ok, h, np.nan)
        ax.fill_between(x, mm - hh, mm + hh, color=LINE, alpha=0.18, lw=0, zorder=3)
        ax.plot(x, mm, color=LINE, lw=2, zorder=4)
        ax.set_xticks([-3, -2, -1, 0, DURING_W, DURING_W + 1, DURING_W + 2, DURING_W + 3],
                      ["−3 s", "−2", "−1", "start", "end", "+1", "+2", "+3 s"])  # fmt: skip
        ax.set_xlim(-PRE_S, DURING_W + POST_S)
        ax.set_title(f"{name}: {len(df)} annotation periods, {int(df.n_strokes.sum())} strokes", loc="left",
                     fontsize=10, color=INK)  # fmt: skip
        ax.text(DURING_W / 2, 0.98, "during\n(stretched)", transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=8, color=INK2)  # fmt: skip
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

        ax = axes[1, j]
        ax.axhline(0, color=AXIS, lw=0.8)
        cols = ["before", "during", "after"]
        for r in df[cols].to_numpy():
            ax.plot([0, 1, 2], r, color=MUTED, lw=0.5, alpha=0.5, marker="o", ms=3, mfc=SURFACE, mew=0.8)
        for k, c in enumerate(cols):
            m, h, n = mean_ci(df[c].to_numpy())
            ax.errorbar(k + 0.18, m, yerr=h, fmt="o", color=LINE, ms=6, capsize=0, lw=2)
            ax.text(k + 0.28, float(m), f"{float(m):+.1f}%\nn={int(n)}", va="center", fontsize=7.5, color=INK2)
        ax.set_xticks([0, 1, 2], ["before\n(≤ 3 s)", "during", "after\n(≤ 3 s)"])
        ax.set_xlim(-0.4, 2.8)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(paired(df, "during", "before") + "\n" + paired(df, "after", "before"), loc="left",
                     fontsize=7.5, color=INK2)  # fmt: skip
    axes[0, 0].set_ylabel("pupil size, % change\nfrom fixation-cross baseline")
    axes[1, 0].set_ylabel("mean % change in window")
    fig.suptitle("Pupil size before, during and after annotation", x=0.01, ha="left", fontsize=12, color=INK,
                 y=0.995)  # fmt: skip
    note = (f"Annotation period = pen strokes less than {gap_s:g} s apart. Windows stop at neighbouring periods, "
            f"skip the first {SKIP_CHART_S:g} s of the chart (light adaptation) and end with the chart. Thick line / blue dots: "
            "mean with 95% CI (line drawn where ≥ 3 periods have data); grey: single periods. pp = percentage "
            "points. P03 and P06 made no annotations.")  # fmt: skip
    fig.text(0.01, 0.005, note, fontsize=7.5, color=INK2, wrap=True, va="bottom")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.12)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"annotation_pupil.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pids", nargs="+")
    ap.add_argument("--gap-s", type=float, default=1.0, help="merge strokes closer than this (s)")
    ap.add_argument("--no-figure", action="store_true", help="only print the summary (for sensitivity runs)")
    args = ap.parse_args()
    per = {}
    for pid in args.pids:
        df, traces = participant_bouts(pid, args.gap_s)
        if df.empty:
            print(f"{pid}: no annotation strokes, skipped")
            continue
        name = df.participant.iloc[0]
        per[name] = (df, traces)
        print(f"{name}: {len(df)} periods | {paired(df, 'during', 'before')} | {paired(df, 'after', 'before')}")
    if args.no_figure:
        return
    pd.concat([d for d, _ in per.values()]).round(3).to_csv(OUT / "annotation_pupil.csv", index=False)
    figure(per, args.gap_s)
    print(f"wrote {OUT / 'annotation_pupil.png'}, .pdf and .csv")


if __name__ == "__main__":
    main()
