"""Summary figures across participants, from the trials tables and the pupil results.

    uv run python scripts/summary_figures.py p2 p3 p4 p5 p6

Reads `recordings/<pid>/P<NN>_trials.csv` (scripts/trials_table.py) and `<pid>_pupil_dilation[_conf60].csv`
(scripts/task_pupil_dilation.py; p3 uses its conf60 run, SPEC.md). Writes to `recordings/figures/`, each figure as
.png and .pdf with its numbers in a .csv:

1. `task_summary`: per chart type and task, mean completion time and accuracy, with the accuracy's 95% Wilson
   interval and every participant's time.
2. `tlx`: the six NASA-TLX scales, every participant's rating per task, with the median, plus all trials pooled.
3. `eye_events`: blinks, fixations and saccades per second of chart time, and the largest pupil dilation (after
   the first 2.5 s, left out as light adaptation) with when it happened relative to the answer click.
"""

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from task_pupil_dilation import SKIP_CHART_S

from pupil_analysis.trials import TLX, trials_filename

ROOT = Path("recordings")
OUT = ROOT / "figures"
PUPIL_FILE = {"p3": "p3_pupil_dilation_conf60.csv"}  # p3's pupil analysis runs at confidence 0.6 (SPEC.md)
LOW_GAZE = {"P03", "P06"}  # eye-event counts undercounted (gaze quality, SPEC.md "Trials table")

# Reference palette (dataviz skill, references/palette.md), light mode. Task-category slots 1-5 validated
# (scripts/validate_palette.js): all hard gates pass; 3 slots < 3:1 vs surface -> every dot sits in a labelled row.
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
VIS_TASKS = {  # vis task -> colour, in the palette's fixed order
    "retrieve value": "#2a78d6",
    "find extremum": "#eb6834",
    "determine range": "#1baf7a",
    "find correlations/trends": "#eda100",
    "make comparisons": "#e87ba4",
}
VIS_TASK = {"value": "retrieve value", "value-absolute": "retrieve value", "value-relative": "retrieve value",
            "extremum": "find extremum", "range": "determine range", "trends": "find correlations/trends",
            "comparisons": "make comparisons", "comparisons-relative": "make comparisons"}  # fmt: skip
CHART_NAMES = {"line": "Line chart", "area": "Area chart", "stackarea": "Stacked area chart"}
TASK_ORDER = ["value", "value-absolute", "value-relative", "extremum", "range", "trends", "comparisons",
              "comparisons-relative"]  # fmt: skip
TLX_NAMES = {"tlx_mental_demand": "Mental demand", "tlx_physical_demand": "Physical demand",
             "tlx_temporal_demand": "Temporal demand", "tlx_performance": "Performance*", "tlx_effort": "Effort",
             "tlx_frustration": "Frustration"}  # fmt: skip

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})  # fmt: skip


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n (as proportions)."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def load(pids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    trials = pd.concat([pd.read_csv(ROOT / p / trials_filename(p)) for p in pids], ignore_index=True)
    trials["correct"] = trials.is_correct.astype(str).eq("True")
    pupil = []
    for p in pids:
        d = pd.read_csv(ROOT / p / PUPIL_FILE.get(p, f"{p}_pupil_dilation.csv"))
        pupil.append(d.assign(participant=trials_filename(p).split("_")[0]))
    pup = pd.concat(pupil, ignore_index=True).drop(columns="task")
    pup = pup.rename(columns={"block": "chart_type", "source_task": "task"})
    return trials, pup


def task_rows(trials: pd.DataFrame) -> pd.DataFrame:
    """The (chart type, task) rows in display order: line, area, stacked area; tasks in TASK_ORDER."""
    rows = trials[["chart_type", "task"]].drop_duplicates()
    rows = rows.assign(c=rows.chart_type.map({k: i for i, k in enumerate(CHART_NAMES)}),
                       t=rows.task.map({k: i for i, k in enumerate(TASK_ORDER)}))  # fmt: skip
    return rows.sort_values(["c", "t"])[["chart_type", "task"]].reset_index(drop=True)


def row_layout(rows: pd.DataFrame, gap: float = 0.6) -> np.ndarray:
    """y position of each row (top to bottom), with a gap between chart types."""
    y, out, prev = 0.0, [], None
    for c in rows.chart_type:
        if prev is not None and c != prev:
            y += gap
        out.append(y)
        y += 1
        prev = c
    return np.array(out)


def style_axis(ax, xlim, xlabel, ticks) -> None:
    ax.set_xlim(*xlim)
    if ticks is not None:
        ax.set_xticks(ticks)
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.tick_params(axis="x", length=0, labelsize=8)
    ax.tick_params(axis="y", left=False, labelleft=False)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def group_rules(axes, ys, rows) -> None:
    """Hairline between chart-type groups across every panel."""
    for k in range(1, len(rows)):
        if rows.chart_type.iloc[k] != rows.chart_type.iloc[k - 1]:
            y = (ys[k] + ys[k - 1]) / 2
            for ax in axes:
                ax.axhline(y, color=AXIS, lw=0.8)


def label_column(ax, rows, ys, with_vis_task: bool = True) -> None:
    """Text columns: chart type (first row of each group), task, and the vis task with its colour key."""
    ax.axis("off")
    for k, (c, t) in enumerate(rows.itertuples(index=False)):
        y = ys[k]
        if k == 0 or rows.chart_type.iloc[k - 1] != c:
            ax.text(0.0, y, CHART_NAMES[c], va="center", fontsize=9, fontweight="bold", color=INK)
        ax.text(0.40, y, t, va="center", fontsize=9, color=INK2)
        if with_vis_task:
            ax.plot(0.715, y, "o", ms=6, color=VIS_TASKS[VIS_TASK[t]], clip_on=False)
            ax.text(0.74, y, VIS_TASK[t], va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 1)


def setup(n_rows: int, panels: list[float], label_w: float, height_per_row: float = 0.3):
    fig = plt.figure(figsize=(label_w + sum(panels), 1.3 + height_per_row * n_rows))
    gs = fig.add_gridspec(1, 1 + len(panels), width_ratios=[label_w, *panels], wspace=0.08)
    axes = [fig.add_subplot(gs[0, i]) for i in range(1 + len(panels))]
    return fig, axes


def key(label: str, kind: str) -> Line2D:
    """Legend entry: participant dot, hollow dot, or the black median/mean tick."""
    if kind == "tick":
        return Line2D([], [], color=INK, lw=2, label=label)
    hollow = kind == "hollow"
    return Line2D([], [], marker="o", ls="", ms=5, color=MUTED, mfc=SURFACE if hollow else MUTED, label=label)


def finish(fig, axes, ys, name: str, title: str, note: str, legend: list[Line2D]) -> None:
    for ax in axes:
        ax.set_ylim(ys.max() + 0.7, -1.2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(0.99, 0.995), ncol=len(legend), frameon=False,
               fontsize=8, handletextpad=0.4, columnspacing=1.2)  # fmt: skip
    width_chars = int(fig.get_figwidth() * 17)  # ~7.5 pt text
    lines = textwrap.wrap(note, width_chars)
    fig.text(0.01, 0.005, "\n".join(lines), fontsize=7.5, color=INK2, ha="left", va="bottom", linespacing=1.4)
    h = fig.get_figheight()
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.5 / h, bottom=(0.55 + 0.16 * len(lines)) / h)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def jitter(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-0.18, 0.18, n)


def strip(ax, y, values, seed, hollow=None, color=MUTED) -> None:
    """One row of per-participant dots (2px surface ring), hollow where `hollow` is True."""
    v = np.asarray(values, float)
    h = np.zeros(len(v), bool) if hollow is None else np.asarray(hollow)
    jy = y + jitter(len(v), seed)
    ax.scatter(v[~h], jy[~h], s=22, color=color, edgecolor=SURFACE, lw=1, zorder=3)
    ax.scatter(v[h], jy[h], s=22, facecolor=SURFACE, edgecolor=color, lw=1.1, zorder=3)


def fig_task_summary(trials: pd.DataFrame) -> pd.DataFrame:
    rows = task_rows(trials)
    ys = row_layout(rows)
    recs = []
    for c, t in rows.itertuples(index=False):
        d = trials[(trials.chart_type == c) & (trials.task == t)]
        lo, hi = wilson(int(d.correct.sum()), len(d))
        recs.append({"chart_type": c, "task": t, "vis_task": VIS_TASK[t], "n": len(d),
                     "mean_time_s": d.completion_time_s.mean(), "median_time_s": d.completion_time_s.median(),
                     "accuracy_pct": 100 * d.correct.mean(), "acc_ci_low_pct": 100 * lo,
                     "acc_ci_high_pct": 100 * hi})  # fmt: skip
    s = pd.DataFrame(recs)

    fig, (lab, num, acc, tim) = setup(len(rows), [1.4, 3.0, 3.0], label_w=5.2)
    label_column(lab, rows, ys)
    num.axis("off")
    num.set_xlim(0, 1)
    for k, r in enumerate(s.to_dict("records")):
        num.text(0.35, ys[k], f"{r['mean_time_s']:.0f}", ha="right", va="center", fontsize=9)
        num.text(0.85, ys[k], f"{r['accuracy_pct']:.0f}", ha="right", va="center", fontsize=9)
        col = VIS_TASKS[r["vis_task"]]
        acc.plot([r["acc_ci_low_pct"], r["acc_ci_high_pct"]], [ys[k]] * 2, color=col, lw=1.2, solid_capstyle="round")
        acc.plot(r["accuracy_pct"], ys[k], "o", ms=7, color=col, mec=SURFACE, mew=1.5, zorder=3)
        d = trials[(trials.chart_type == r["chart_type"]) & (trials.task == r["task"])]
        strip(tim, ys[k], d.completion_time_s, seed=k)
        tim.plot([r["mean_time_s"]] * 2, [ys[k] - 0.3, ys[k] + 0.3], color=INK, lw=2, solid_capstyle="round", zorder=4)
    for ax, x, txt in ((lab, 0.0, "Visualization"), (lab, 0.40, "Task"), (lab, 0.74, "Vis task"),
                       (num, 0.35, "Time (s)"), (num, 0.85, "Acc (%)")):  # fmt: skip
        ax.text(x, -0.9, txt, fontsize=9.5, fontweight="bold", ha="right" if ax is num else "left", va="center")
    acc.text(0, -0.9, "Accuracy (95% Wilson interval)", fontsize=9.5, fontweight="bold", va="center")
    tim.text(0, -0.9, "Completion time per participant", fontsize=9.5, fontweight="bold", va="center")
    style_axis(acc, (-2, 102), "% correct", [0, 25, 50, 75, 100])
    tmax = trials.completion_time_s.max()
    style_axis(tim, (0, tmax * 1.05), "s, chart shown → answer submitted", np.arange(0, tmax + 1, 20))
    group_rules([lab, num, acc, tim], ys, rows)
    n = trials.participant.nunique()
    finish(
        fig,
        [lab, num, acc, tim],
        ys,
        "task_summary",
        f"Accuracy and completion time by task ({n} participants)",
        f"Time = mean over participants. With {n} answers per task the accuracy intervals are wide. Stacked "
        "area value-relative and comparisons-relative are in the study but not in the pupil analysis.",
        [key("participant", "dot"), key("mean", "tick")],
    )
    s.round(2).to_csv(OUT / "task_summary.csv", index=False)
    return s


def fig_tlx(trials: pd.DataFrame) -> pd.DataFrame:
    rows = task_rows(trials)
    ys = row_layout(rows) + 1.6  # room for the pooled row on top
    fig, axes = setup(len(rows) + 2, [1.75] * len(TLX), label_w=3.3)
    lab, panels = axes[0], axes[1:]
    label_column(lab, rows, ys, with_vis_task=False)
    lab.text(0.0, 0, "All trials", va="center", fontsize=9, fontweight="bold")
    lab.text(0.40, 0, "(box: quartiles)", va="center", fontsize=8, color=INK2)
    recs = []
    for j, (col, ax) in enumerate(zip(TLX, panels)):
        allv = trials[col].dropna()
        q1, med, q3 = np.percentile(allv, [25, 50, 75])
        ax.add_patch(plt.Rectangle((q1, -0.28), q3 - q1, 0.56, color="#86b6ef", lw=0, zorder=2))
        ax.plot([allv.min(), allv.max()], [0, 0], color="#2a78d6", lw=1, zorder=1)
        ax.plot([med, med], [-0.32, 0.32], color=INK, lw=2, solid_capstyle="round", zorder=3)
        recs.append({"scale": col, "chart_type": "all", "task": "all", "n": len(allv), "median": med, "q1": q1,
                     "q3": q3, "min": allv.min(), "max": allv.max()})  # fmt: skip
        for k, (c, t) in enumerate(rows.itertuples(index=False)):
            v = trials[(trials.chart_type == c) & (trials.task == t)][col].dropna()
            strip(ax, ys[k], v, seed=100 * j + k)
            m = v.median()
            ax.plot([m, m], [ys[k] - 0.3, ys[k] + 0.3], color=INK, lw=2, solid_capstyle="round", zorder=4)
            recs.append({"scale": col, "chart_type": c, "task": t, "n": len(v), "median": m,
                         "q1": v.quantile(0.25), "q3": v.quantile(0.75), "min": v.min(), "max": v.max()})  # fmt: skip
        style_axis(ax, (-4, 104), "rating (0–100)", [0, 50, 100])
        ax.text(50, -1.0, TLX_NAMES[col], ha="center", fontsize=9.5, fontweight="bold")
        ax.axhline(0.8, color=AXIS, lw=0.8)
    group_rules(panels + [lab], ys, rows)
    n = trials.participant.nunique()
    finish(
        fig,
        [lab, *panels],
        ys,
        "tlx",
        f"NASA-TLX ratings after each chart ({n} participants)",
        "*Performance: participants used the scale in opposite directions. P04 (median 5, 100% correct) and "
        "P06 (median 5; 27.5 on its wrong answers) rated 0 = perfect, as in the standard NASA-TLX; P02 (85) and P05 "
        "(90) rated high; P03 left the slider at 50 on 80% of charts. Do not pool or compare Performance across "
        "participants. All scales are strongly participant-specific.",
        [key("participant", "dot"), key("median", "tick")],
    )
    out = pd.DataFrame(recs)
    out.round(2).to_csv(OUT / "tlx.csv", index=False)
    return out


def fig_eye_events(trials: pd.DataFrame, pupil: pd.DataFrame) -> pd.DataFrame:
    rows = task_rows(trials)
    ys = row_layout(rows)
    t = trials.copy()
    for k in ("blinks", "fixations", "saccades"):
        t[f"{k}_per_s"] = t[f"n_{k}"] / t.completion_time_s
    p = pupil[["participant", "chart_type", "task", "peak_dilation_pct", "peak_time_s", "answer_time_s"]]
    t = t.merge(p, on=["participant", "chart_type", "task"], how="left")
    t["peak_minus_answer_s"] = t.peak_time_s - t.answer_time_s
    t["low_gaze_quality"] = t.participant.isin(LOW_GAZE)

    panels = [("blinks_per_s", "Blinks / s", None), ("fixations_per_s", "Fixations / s", None),
              ("saccades_per_s", "Saccades / s", None), ("peak_dilation_pct", "Largest pupil size (%)", None),
              ("peak_minus_answer_s", "When it happened", None)]  # fmt: skip
    fig, axes = setup(len(rows), [1.9] * len(panels), label_w=3.3)
    lab, pan = axes[0], axes[1:]
    label_column(lab, rows, ys, with_vis_task=False)
    for j, ((col, title, _), ax) in enumerate(zip(panels, pan)):
        for k, (c, task) in enumerate(rows.itertuples(index=False)):
            d = t[(t.chart_type == c) & (t.task == task)].dropna(subset=[col])
            hollow = d.low_gaze_quality if col.endswith("_per_s") and col != "blinks_per_s" else None
            strip(ax, ys[k], d[col], seed=10 * j + k, hollow=hollow)
            if len(d):
                m = d[col].median()
                ax.plot([m, m], [ys[k] - 0.3, ys[k] + 0.3], color=INK, lw=2, solid_capstyle="round", zorder=4)
            elif col in ("peak_dilation_pct", "peak_minus_answer_s"):
                ax.text(0.5, ys[k], "not in pupil analysis", transform=ax.get_yaxis_transform(), ha="center",
                        va="center", fontsize=7, color=MUTED)  # fmt: skip
        v = t[col].dropna()
        lo, hi = float(v.min()), float(v.max())
        pad = 0.06 * (hi - lo)
        if col == "peak_minus_answer_s":
            ax.plot([0, 0], [ys.min() - 0.5, ys.max() + 0.5], color=INK2, lw=1, zorder=1)
            style_axis(ax, (lo - pad, hi + pad), "s from the answer click (− = before)", None)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        elif col == "peak_dilation_pct":
            ax.plot([0, 0], [ys.min() - 0.5, ys.max() + 0.5], color=INK2, lw=1, zorder=1)
            style_axis(ax, (lo - pad, hi + pad), "% vs fixation-cross baseline", None)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        else:
            style_axis(ax, (0, hi + pad), "per s of chart time", None)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.text(0.5, -0.9, title, ha="center", fontsize=9.5, fontweight="bold", transform=ax.get_yaxis_transform())
    group_rules([lab, *pan], ys, rows)
    n = trials.participant.nunique()
    finish(
        fig,
        [lab, *pan],
        ys,
        "eye_events",
        f"Eye events and pupil response by task ({n} participants)",
        "Counts are divided by each trial's completion time (raw counts in P<NN>_trials.csv). Hollow dots: "
        "fixations/saccades undercounted from tracking quality. Largest pupil size = maximum of the smoothed "
        f"trace after the first {SKIP_CHART_S:g} s (light adaptation left out); the chart stays brighter than the cross, so it is "
        "often below baseline.",
        [key("participant", "dot"), key("P03 / P06 (low gaze quality)", "hollow"), key("median", "tick")],
    )
    keep = ["participant", "chart_type", "task", "completion_time_s", "n_blinks", "n_fixations", "n_saccades",
            "blinks_per_s", "fixations_per_s", "saccades_per_s", "frac_gaze_conf85", "low_gaze_quality",
            "peak_dilation_pct", "peak_time_s", "answer_time_s", "peak_minus_answer_s"]  # fmt: skip
    t[keep].round(3).to_csv(OUT / "eye_events.csv", index=False)
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pids", nargs="+")
    args = ap.parse_args()
    trials, pupil = load(args.pids)
    s = fig_task_summary(trials)
    fig_tlx(trials)
    fig_eye_events(trials, pupil)
    print(s[["chart_type", "task", "mean_time_s", "accuracy_pct", "acc_ci_low_pct", "acc_ci_high_pct"]].round(1)
          .to_string(index=False))  # fmt: skip
    print(f"wrote {OUT}/task_summary, tlx, eye_events (.png .pdf .csv)")


if __name__ == "__main__":
    main()
