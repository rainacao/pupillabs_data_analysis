"""Builds `lhipa_results.ipynb`, the LHIPA results for P02-P06.

    uv run python scripts/task_lhipa.py recordings/p2 recordings/p3 recordings/p4 recordings/p5 recordings/p6
    uv run --with nbformat python scripts/make_lhipa_notebook.py
    uv run --with nbconvert --with nbformat jupyter nbconvert --to notebook --execute --inplace notebooks/lhipa_results.ipynb
"""

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# LHIPA results (P02–P06)

**LHIPA** (Low/High Index of Pupillary Activity; Duchowski, Krejtz, Gehrer, Bafna & Bækgaard, CHI 2020) is a
wavelet measure of cognitive load:
- The pupil signal is split into a high-frequency wavelet band (level 1) and a low-frequency band.
- LHIPA counts the sharp peaks (modulus maxima) of the low/high ratio that stay under a universal threshold, per
  second.
- **Lower LHIPA = more load.** The paper found lower LHIPA for harder mental arithmetic, 2-back vs 1-back, and harder
  eye-typing sentences.
- It needs no baseline.

**Implementation:** `pupil_analysis/lhipa.py` reproduces the paper's Listing 1 exactly, and the IPA paper's modmax
(Listing 2); `tests/test_lhipa.py` checks both against the listings. It runs on the same signal and windows as the
pupil dilation measure:
- the 2D diameter (px), with confidence ≥ 0.8 (p3: 0.6) and `clean_eye`;
- the two eyes averaged, or one eye alone where only one has data;
- the task window from 2.5 s after chart onset to submit.

The pupil is resampled to Pupil Core's ~124 Hz grid and missing stretches are left out, as the paper's code does after
removing blinks.

**Two changes from the listing**, because the listing's raw output tracks two artifacts (section 2):
1. **Fixed wavelet level.** The listing sets the low-frequency level from the signal's length. Here that is level 2 for
   windows under ~16 s and level 3 above, and level 3 halves the count. We hold it at **level 2** for every task, the
   level all windows of 4–16 s get anyway.
2. **Divided by the seconds of signal present**, not the window's length. Otherwise missing data alone lowers LHIPA.

The paper's own form is kept as `lhipa_paper` for comparison. Full method: SPEC.md, "LHIPA"."""),
    code("""PIDS = ["p2", "p3", "p4", "p5", "p6"]

import os
import sys
from pathlib import Path

while not Path("pyproject.toml").exists():
    os.chdir("..")
sys.path.insert(0, "scripts")

import numpy as np
import pandas as pd
import summary_figures as sf  # palette + loaders (sets the Agg backend on import)
import task_pupil_dilation as tpd
from IPython.display import Markdown, display
from scipy import stats

from pupil_analysis.lhipa import FIXED_LOF, lhipa
from pupil_analysis.pupil import load_pupil_diameter, window_dilation

%matplotlib inline
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 110, "hatch.color": sf.SURFACE})
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

SURFACE, INK, INK2, MUTED, GRID, AXIS = sf.SURFACE, sf.INK, sf.INK2, sf.MUTED, sf.GRID, sf.AXIS
CHART_COLOR = {"line": "#2a78d6", "area": "#eb6834", "stackarea": "#1baf7a"}  # palette slots 1-3, fixed order
STATUS = {True: "#0ca30c", False: "#ec835a"}  # status good / serious, always shown with ✓ / ✗


def style(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)"""),
    md("""## 1. Load LHIPA, the pupil dilation measure, and the trials

LHIPA comes from `scripts/task_lhipa.py` (`<pid>_lhipa*.csv`, all 15 tasks). The pupil dilation measure (peak − rest
average, z within participant) is recomputed for all 15 tasks as in `pupil_dilation_results.ipynb`.
`lhipa_z` is z-scored within each participant, like the dilation measure."""),
    code("""trials, _ = sf.load(PIDS)
lh, dil = [], []
for pid in PIDS:
    pdir = Path("recordings") / pid
    part = f"P{int(pid[1:]):02d}"
    conf = 0.6 if pid == "p3" else tpd.MIN_CONFIDENCE
    lh.append(pd.read_csv(pdir / f"{pid}_lhipa{'_conf60' if pid == 'p3' else ''}.csv").assign(participant=part))
    rec = next(p.parent for p in pdir.glob("*/info.player.json"))
    windows = tpd.task_windows(pd.read_csv(pdir / f"{pid}_event_timeline.csv"), drop=set())
    px = load_pupil_diameter(rec, min_confidence=conf, measure="2d", cleaning="kret")
    r = window_dilation(px, windows, col="diameter_px", bin_s=tpd.BIN_S, peak_smooth_s=tpd.PEAK_SMOOTH_S)
    dil.append(r[["block", "source_task", "peak_dilation_px"]].assign(participant=part))
key = ["participant", "chart_type", "task"]
ren = {"block": "chart_type", "source_task": "task"}
lh = pd.concat(lh, ignore_index=True).drop(columns="task").rename(columns=ren)
dil = pd.concat(dil, ignore_index=True).rename(columns=ren)
df = trials.merge(lh, on=key).merge(dil, on=key)
z = lambda s: (s - s.mean()) / s.std()
df["lhipa_z"] = df.groupby("participant").lhipa.transform(z)
df["dilation_z"] = df.groupby("participant").peak_dilation_px.transform(z)
df["chart"] = df.chart_type.map(lambda c: sf.CHART_NAMES[c].removesuffix(" chart"))
participants = sorted(df.participant.unique())
assert len(df) == 75 and df.lhipa.notna().all()
FS, FIRST_S = df.fs_hz.iloc[0], df.first_s.iloc[0]
print(f"{len(df)} tasks; eye cameras {FS:.2f} Hz; low-frequency level {FIXED_LOF}; "
      f"equal-length check = first {FIRST_S:.2f} s of each task window (the shortest window)")"""),
    md("""## 2. What the raw listing measures here

Left: the paper's form against how long the task window was. Colour = the low-frequency level the listing picks from
the window's length. Above ~16 s it switches to level 3, which roughly halves the count. As published, LHIPA
therefore mostly says how long the task took, and long tasks read as high load.

Right: with the level fixed but divided by the window's length (the paper's divisor), LHIPA follows the fraction of
the window with pupil data. (P03 line · value, 4.6 s, is too short for the listing: NaN.) Dividing by the seconds of signal present removes that (primary measure, section 3)."""),
    code("""LOF_COLOR = {1: MUTED, 2: "#2a78d6", 3: "#eb6834"}
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
ax = axes[0]
for lof, d in df[df.lhipa_paper.notna()].groupby("lhipa_paper_lof"):
    ax.scatter(d.task_duration_s - tpd.SKIP_CHART_S, d.lhipa_paper, s=30, color=LOF_COLOR[lof], edgecolor=SURFACE,
               lw=1, zorder=3, label=f"level {lof}")
ax.set_xscale("log")
ax.set_xticks([5, 10, 20, 40, 80], ["5", "10", "20", "40", "80"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlabel("task window (s, log scale)", fontsize=8.5, color=INK2)
ax.set_ylabel("LHIPA as in the listing (/s)", fontsize=8.5, color=INK2)
ax.set_title("Listing: level from length", fontsize=9.5, loc="left", color=INK)
ax.legend(fontsize=7.5, frameon=False, title="low-frequency level", title_fontsize=7.5)
style(ax, "both")
ax = axes[1]
for c, d in df.groupby("chart_type"):
    ax.scatter(100 * d.lhipa_coverage, d.lhipa_window, s=30, color=CHART_COLOR[c], edgecolor=SURFACE, lw=1, zorder=3,
               label=sf.CHART_NAMES[c])
ax.set_xlabel("window with pupil data (%)", fontsize=8.5, color=INK2)
ax.set_ylabel("LHIPA, level 2, ÷ window length (/s)", fontsize=8.5, color=INK2)
ax.set_title("Fixed level, paper's divisor", fontsize=9.5, loc="left", color=INK)
ax.legend(fontsize=7.5, frameon=False)
style(ax, "both")
fig.tight_layout()"""),
    md("""## 3. How far the data sit from noise

The same code run on 200 simulated white-noise signals of a typical task length (12 s at the camera rate). Grey band =
noise mean ± 1 SD. Dots = each participant's 15 tasks (primary measure). Values near the noise level mean the count is
mostly set by the sampling rate and level, and the task differences are small next to chance."""),
    code("""rng = np.random.default_rng(0)
n = int(12 * FS)
noise = np.array([lhipa(rng.normal(size=n), n / FS, lof=FIXED_LOF) for _ in range(200)])
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.axhspan(noise.mean() - noise.std(), noise.mean() + noise.std(), color=MUTED, alpha=0.18, lw=0)
ax.axhline(noise.mean(), color=MUTED, lw=1)
ax.text(len(participants) - 0.45, noise.mean(), "white noise", fontsize=7.5, color=INK2, va="center")
for i, p in enumerate(participants):
    d = df[df.participant == p]
    x = i + np.linspace(-0.25, 0.25, len(d))
    ax.scatter(x, d.lhipa, s=26, color=[CHART_COLOR[c] for c in d.chart_type], edgecolor=SURFACE, lw=1, zorder=3)
ax.set_xticks(range(len(participants)), participants)
ax.set_xlim(-0.6, len(participants) - 0.1)
ax.set_ylabel("LHIPA (/s of signal)", fontsize=8.5, color=INK2)
ax.legend(handles=[plt.Line2D([], [], ls="", marker="o", color=CHART_COLOR[c], label=sf.CHART_NAMES[c])
                   for c in CHART_COLOR], fontsize=7.5, frameon=False, ncol=3, loc="lower center",
          bbox_to_anchor=(0.5, 1.0))
style(ax)
fig.tight_layout()
ref = pd.DataFrame({"mean": [noise.mean(), *df.groupby("participant").lhipa.mean()],
                    "SD": [noise.std(), *df.groupby("participant").lhipa.std()]},
                   index=["white noise (12 s)", *participants]).round(2)
ref"""),
    md("""### Every participant × task

LHIPA (/s of signal) and its z within participant. Lower = more load."""),
    code("""order = [(sf.CHART_NAMES[c].removesuffix(" chart"), t) for c, t in sf.task_rows(trials).itertuples(index=False)]
display(Markdown("**LHIPA, z within participant**"))
display(df.pivot_table(index=["chart", "task"], columns="participant", values="lhipa_z").reindex(order).round(2))
display(Markdown("**LHIPA, /s of signal**"))
df.pivot_table(index=["chart", "task"], columns="participant", values="lhipa").reindex(order).round(2)"""),
    md("""## 4. Hypothesis: harder chart for the same task → lower LHIPA?

The same steps as the dilation notebook. The expected direction is now **negative** (harder chart → lower LHIPA).
Two-sided Wilcoxon on 5 pairs cannot go below p = 0.0625."""),
    code("""STEPS = [("value: area vs line", ("area", "value"), ("line", "value")),
         ("value: stacked area vs area", ("stackarea", "value-absolute"), ("area", "value")),
         ("value: stacked area vs line", ("stackarea", "value-absolute"), ("line", "value")),
         ("range: area vs line", ("area", "range"), ("line", "range"))]


def steps_table(col, expect_sign):
    by = df.set_index(key)[col]
    rows = []
    for name, hard, easy in STEPS:
        diff = pd.Series({p: by[(p, *hard)] - by[(p, *easy)] for p in participants})
        w = stats.wilcoxon(diff) if (diff != 0).any() else None
        rows.append({"step (harder vs easier)": name,
                     "in expected direction": f"{int((np.sign(diff) == expect_sign).sum())}/{len(diff)}",
                     "mean z difference": diff.mean(), "Wilcoxon p": w.pvalue if w else np.nan,
                     **diff.round(2).to_dict()})
    return pd.DataFrame(rows).set_index("step (harder vs easier)")


steps = steps_table("lhipa_z", -1)
display(Markdown("**LHIPA z** (expected: negative)"))
display(steps.round(3))
display(Markdown("**Pupil dilation z, for comparison** (expected: positive)"))
steps_table("dilation_z", 1).round(3)"""),
    md("""## 5. Correct vs wrong answers

Mean LHIPA z of each participant's wrong vs right tasks. P04 answered everything correctly. Expected: wrong < right."""),
    code("""both = [p for p in participants if df[df.participant == p].correct.nunique() == 2]
g = df[df.participant.isin(both)].groupby(["participant", "correct"]).lhipa_z.mean().unstack().reindex(columns=[True, False])
fig, ax = plt.subplots(figsize=(4, 3.4))
ax.bar([0, 1], g.mean(), width=0.6, color=[STATUS[True], STATUS[False]], edgecolor=SURFACE, linewidth=2, zorder=2)
for p in g.index:
    ax.plot([0, 1], g.loc[p], color=MUTED, lw=0.9, marker="o", ms=4, mfc=SURFACE, mec=INK2, zorder=3)
    ax.text(1.08, g.loc[p, False], p, fontsize=7.5, color=INK2, va="center")
ax.axhline(0, color=AXIS, lw=0.8)
ax.set_xticks([0, 1], ["✓ correct", "✗ wrong"])
ax.set_ylabel("mean LHIPA z (lower = more load)", fontsize=8.5, color=INK2)
style(ax)
fig.tight_layout()
w = stats.wilcoxon(g[False] - g[True])
print(f"wrong − right: {int((g[False] < g[True]).sum())}/{len(g)} participants lower; "
      f"mean {(g[False] - g[True]).mean():+.2f} z; Wilcoxon p = {w.pvalue:.3f}")"""),
    md("""## 6. LHIPA vs mental demand, effort, time and pupil dilation

Spearman ρ over each participant's 15 tasks. "Pooled" ranks within each participant first. If LHIPA tracks load, ρ
with mental demand, effort and pupil dilation should be **negative**. The rows below the primary measure repeat the
pooled ρ for the paper's form and the sensitivity checks."""),
    code("""def pooled_within(d, x, y):
    d = d.dropna(subset=[x, y])
    rx, ry = d.groupby("participant")[x].rank(), d.groupby("participant")[y].rank()
    rx, ry = rx - rx.groupby(d.participant).transform("mean"), ry - ry.groupby(d.participant).transform("mean")
    r = np.corrcoef(rx, ry)[0, 1]
    dof = len(d) - d.participant.nunique() - 1
    return r, 2 * stats.t.sf(abs(r * np.sqrt(dof / (1 - r * r))), dof)


OTHER = [("tlx_mental_demand", "mental demand"), ("tlx_effort", "effort"), ("completion_time_s", "time"),
         ("dilation_z", "pupil dilation"), ("lhipa_coverage", "data coverage")]
rows = []
for col, name in OTHER:
    row = {"measure": name}
    for p in participants:
        d = df[df.participant == p]
        row[p] = stats.spearmanr(d.lhipa, d[col])[0]
    row["pooled ρ"], row["pooled p"] = pooled_within(df, "lhipa", col)
    rows.append(row)
rhos = pd.DataFrame(rows).set_index("measure")
display(Markdown("**Primary LHIPA**"))
display(rhos.round(2))

VARIANTS = [("lhipa", "primary (level 2, ÷ signal s)"), ("lhipa_paper", "as in the listing"),
            ("lhipa_window", "level 2, ÷ window length"), ("lhipa_interp", "level 2, gaps interpolated"),
            ("lhipa_first", f"level 2, first {FIRST_S:.2f} s only"), ("lhipa_rest", "rest (fixation cross)")]
var = pd.DataFrame({label: {name: pooled_within(df, v, col)[0] for col, name in OTHER} for v, label in VARIANTS}).T
display(Markdown("**Pooled ρ for each form** (rest: the cross before each task, for reference)"))
var.round(2)"""),
    code("""fig, axes = plt.subplots(1, len(participants), figsize=(2.7 * len(participants), 2.8), sharey=True)
for ax, p in zip(axes, participants):
    d = df[df.participant == p]
    for ok in (True, False):
        s = d[d.correct == ok]
        ax.scatter(s.tlx_mental_demand, s.lhipa_z, s=32, zorder=3, lw=1.2,
                   facecolor=[CHART_COLOR[c] for c in s.chart_type] if ok else SURFACE,
                   edgecolor=SURFACE if ok else [CHART_COLOR[c] for c in s.chart_type])
    ax.set_title(f"{p}  ρ = {rhos.loc['mental demand', p]:+.2f}", fontsize=9, loc="left", color=INK)
    ax.set_xlabel("mental demand (0–100)", fontsize=8.5, color=INK2)
    style(ax, "both")
axes[0].set_ylabel("LHIPA z (lower = more load)", fontsize=8.5, color=INK2)
handles = [plt.Line2D([], [], ls="", marker="o", color=CHART_COLOR[c], label=sf.CHART_NAMES[c]) for c in CHART_COLOR]
handles.append(plt.Line2D([], [], ls="", marker="o", mfc=SURFACE, mec=INK2, label="wrong answer (hollow)"))
fig.legend(handles=handles, fontsize=7.5, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.08))
fig.tight_layout()"""),
    md("""## 7. Results summary

Generated from the numbers above."""),
    code("""lines = [f"- **Noise level:** participants' mean LHIPA {ref.loc[participants, 'mean'].min():.2f}–"
         f"{ref.loc[participants, 'mean'].max():.2f}/s (within-person SD {ref.loc[participants, 'SD'].min():.2f}–"
         f"{ref.loc[participants, 'SD'].max():.2f}); white noise through the same code {ref.iloc[0, 0]:.2f} ± "
         f"{ref.iloc[0, 1]:.2f}/s."]
pv = var.loc["as in the listing"]
lines.append(f"- **As in the listing**, LHIPA is driven by task length (pooled ρ with time {pv['time']:+.2f}), so its "
             f"apparent link with mental demand ({pv['mental demand']:+.2f}) comes through time.")
for step, r in steps.iterrows():
    lines.append(f"- **{step}**: {r['in expected direction']} participants lower LHIPA on the harder chart, mean "
                 f"{r['mean z difference']:+.2f} z (Wilcoxon p = {r['Wilcoxon p']:.3f}).")
for name in ["mental demand", "effort", "pupil dilation"]:
    lines.append(f"- **vs {name}** (primary): pooled ρ = {rhos.loc[name, 'pooled ρ']:+.2f} "
                 f"(p = {rhos.loc[name, 'pooled p']:.3f}); negative expected if LHIPA tracks load.")
lines.append(f"- **vs time** (primary): pooled ρ = {rhos.loc['time', 'pooled ρ']:+.2f} "
             f"(p = {rhos.loc['time', 'pooled p']:.3f}): no length dependence left.")
display(Markdown("\\n".join(lines)))"""),
    md("""**Limits.**
- **Sampling rate.** At ~124 Hz, LHIPA's high band (level 1) is 31–62 Hz and its level-2 low band 7.8–15.5 Hz. Both
  are far above the slow (< ~4 Hz) pupil response, so at this rate it mostly samples detection noise. The paper's
  data were at 500 Hz (experiments 1–2) and 90 Hz (experiment 3).
- **Signal processing.** The paper does not say how gaps are handled. We join the remaining samples end to end, as
  its code would. The gap-interpolated version agrees only weakly with the primary one.
- **Light.** The chart is brighter than the cross. LHIPA is a ratio of oscillations rather than a size, so it should
  depend less on the steady light level than dilation does; this has not been measured here.
- **Design.** Five participants, one trial per chart/task each."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "notebooks/lhipa_results.ipynb")
print("wrote notebooks/lhipa_results.ipynb")
