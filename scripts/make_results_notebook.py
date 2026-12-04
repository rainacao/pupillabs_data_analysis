"""Build results.ipynb: per task, the question, the chart and every participant's pen strokes overlaid."""

import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip()})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip()})


md("""
# Annotation strokes by task

For each chart task: the question, the chart, and the pen strokes of every participant drawn on the same chart
(one colour per participant). Rows are tasks, columns are chart types (line, area, stacked area).

- Strokes come from each participant's reVISit export (`answers[graph-*].answer.drawing`, Excalidraw `freedraw`
  elements). A stroke's points are `element.x/y + points`, in canvas px.
- `drawing.image` is the chart image's rectangle on the canvas, `[x, y, w, h]`; its aspect ratio matches the PNG
  exactly, so canvas px map to image px by `(x - img_x) / img_w * png_width`.
- Solid = kept stroke; faint dashed = erased stroke (only if the export kept its points).
- Questions and options: the public reVISit VLAT library config (`results_assets/vlat_config.json`). The cell below
  checks that each task's options in the exports match it.
""")

code("""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path.cwd()
PARTICIPANTS = ["p2", "p4", "p5"]          # edit to add/remove participants
ASSETS = ROOT / "results_assets"           # chart PNGs + VLAT config

CHART_TYPES = ["line", "area", "stackarea"]
# Columns: tasks aligned across chart types (stackarea's 'value-absolute' sits under 'value').
COLUMNS = ["value", "extremum", "range", "trends", "comparisons"]  # stackarea relative tasks left out
TASK_OF = {("stackarea", "value"): "value-absolute"}
IMAGE = {"line": "VLAT1.png", "area": "VLAT8.png", "stackarea": "VLAT9.png"}
COLORS = {"p2": "#ff7f0e", "p3": "#9467bd", "p4": "#d62728", "p5": "#00441b", "p6": "#8c564b"}  # avoid the charts' blues

config = json.loads((ASSETS / "vlat_config.json").read_text())["components"]
images = {ct: plt.imread(ASSETS / f) for ct, f in IMAGE.items()}


def load_export(pid):
    path = next((ROOT / "recordings" / pid).glob("VLAT_*.json"))
    return json.loads(path.read_text())["answers"]


def strokes_for(answers, chart, task):
    \"\"\"(kept, xs, ys) per stroke in image px, or None if this participant did not see the task.\"\"\"
    key = next((k for k in answers if k.rsplit("_", 1)[0] == f"graph-{chart}-{task}"), None)
    if key is None:
        return None
    drawing = answers[key]["answer"].get("drawing") or {}
    ix, iy, iw, ih = json.loads(drawing["image"]) if isinstance(drawing.get("image"), str) else drawing["image"]
    h, w = images[chart].shape[:2]
    out = []
    for e in drawing.get("elements", []):
        pts = e.get("points") or []
        if e.get("type") != "freedraw" or not pts:
            continue
        xs = [(e["x"] + px - ix) / iw * w for px, _ in pts]
        ys = [(e["y"] + py - iy) / ih * h for _, py in pts]
        out.append((not e.get("isDeleted"), xs, ys))
    return out


exports = {pid: load_export(pid) for pid in PARTICIPANTS}
cells = {}  # (chart, column) -> {pid: strokes}
for chart in CHART_TYPES:
    for col in COLUMNS:
        task = TASK_OF.get((chart, col), col)
        if f"{chart}-{task}" in config:
            cells[(chart, col)] = {pid: strokes_for(a, chart, task) for pid, a in exports.items()}

# Check: options shown in the exports match the config's options (so the questions are the right ones).
for pid, answers in exports.items():
    for k, v in answers.items():
        if k.startswith("graph-"):
            comp = k.removeprefix("graph-").rsplit("_", 1)[0]
            shown = sorted(o["value"] for o in v["optionOrders"]["answer"])
            assert shown == sorted(config[comp]["response"][0]["options"]), (pid, k)
print("options match the config for every task")
""")

md("## Counts\n\nKept strokes (erased in brackets) per participant and task; `–` = task not shown.")

code("""
import pandas as pd

rows = []
for (chart, col), by_pid in cells.items():
    row = {"chart": chart, "task": TASK_OF.get((chart, col), col)}
    for pid, s in by_pid.items():
        row[pid] = "–" if s is None else f"{sum(k for k, *_ in s)} ({sum(not k for k, *_ in s)})"
    rows.append(row)
pd.DataFrame(rows).set_index(["chart", "task"])
""")

md("## Grid: task (rows) × chart type (columns)")

code("""
def draw(ax, chart, col, by_pid, title_chars=60):
    ax.imshow(images[chart])
    for pid, strokes in by_pid.items():
        for kept, xs, ys in strokes or []:
            ax.plot(xs, ys, color=COLORS[pid], lw=1.6 if kept else 1.0,
                    ls="-" if kept else "--", alpha=0.9 if kept else 0.35)
    task = TASK_OF.get((chart, col), col)
    q = config[f"{chart}-{task}"]["instruction"]
    q = q.replace("$", r"\\$")
    ax.set_title(f"{chart} / {task}\\n" + (q if len(q) <= title_chars else q[: title_chars - 1] + "…"), fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])


fig, axes = plt.subplots(len(COLUMNS), len(CHART_TYPES), figsize=(7 * len(CHART_TYPES), 4.6 * len(COLUMNS)))
for r, col in enumerate(COLUMNS):
    for c, chart in enumerate(CHART_TYPES):
        ax = axes[r, c]
        if (chart, col) in cells:
            draw(ax, chart, col, cells[(chart, col)], title_chars=90)
        else:
            ax.axis("off")
handles = [Line2D([], [], color=COLORS[p], lw=2, label=p) for p in PARTICIPANTS]
handles.append(Line2D([], [], color="grey", lw=1, ls="--", alpha=0.5, label="erased"))
fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.985))
plt.show()
""")

md("## One task at a time\n\nSame data, larger, with the full question and the options (✓ = correct answer).")

code("""
for chart in CHART_TYPES:
    for col in COLUMNS:
        if (chart, col) not in cells:
            continue
        task = TASK_OF.get((chart, col), col)
        comp = config[f"{chart}-{task}"]
        correct = comp["correctAnswer"][0]["answer"]
        opts = "   ".join(o.replace("$", r"\\$") + (" ✓" if o == correct else "") for o in comp["response"][0]["options"])
        fig, ax = plt.subplots(figsize=(10, 6))
        draw(ax, chart, col, cells[(chart, col)], title_chars=10**6)
        ax.set_xlabel(opts, fontsize=9)
        ax.legend(handles=handles, loc="upper right", fontsize=8)
        fig.tight_layout()
        plt.show()
""")

nb = {
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i}"
Path("results.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
