"""What each chart looked like when the participant submitted it, in the same grid as the pupil dilation plot.

    uv run python scripts/final_charts.py recordings/p1 recordings/p2 recordings/p3 recordings/p4

For each participant, writes `<pid>_final_charts.png`. Rows are chart type (line / area / stackarea) and
columns are tasks, laid out as in `<pid>_pupil_dilation.png`, so the two figures can be read side by side.
The full-resolution frames go to `<pid>_final_charts/<block>-<task>.png`.

Each cell is a frame of the screen recording taken `--before` seconds (default 0.2) before the chart was
submitted. It shows the question, the selected option, and any annotations the participant drew, as they
were on screen. The time comes from `end_screen_s` in `<pid>_event_timeline.csv`, so no offset is applied here.
- The screen-recording sync residuals are at most 65 ms (p2), so 0.2 s keeps the frame inside the chart slide.
  On p1 area/value, the frame 0.1 s after submit is already the fixation cross.
- Checks (printed as warnings): the frame must look like a chart slide (white fraction >= 0.2, the
  same threshold the screen-recording sync uses), and no annotation stroke may end after the frame.

The grid crops every cell to the chart panel (the largest white region, union over the participant's frames)
plus an 8% margin, so all cells share a scale. The question and options are cropped out; the cell label gives the
chosen option (✓/✗) and the number of strokes and how many were erased. A stroke drawn far outside the panel can run
off the cell edge (p2 line/trends); the full frames are uncropped.
"""

import argparse
import subprocess
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sync_video import screen_content_size
from task_pupil_dilation import BLOCK_ORDER, TASK_ORDER, task_windows

WHITE_LEVEL = 200  # grey level counted as white panel
CHART_WHITE_FRACTION = 0.2  # screen-recording sync threshold: fixation slides ~0, charts >= 0.38
CELL_W_IN = 4.2  # inches per grid cell
# Grid crop: the chart panel plus this fraction of its size on each side, so strokes drawn just
# past the panel edge stay in. The question and options are left out (the chosen option is in the
# cell label); the full frames are saved uncropped.
MARGIN = 0.08


def grab_frame(video: Path, t: float, content: tuple[int, int]) -> np.ndarray:
    """RGB frame of `video` at `t` s, cropped to the top-left `content` (width, height)."""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t:.4f}", "-i", str(video), "-frames:v", "1",
           "-vf", f"crop={content[0]}:{content[1]}:0:0", "-f", "image2pipe", "-vcodec", "png", "-"]  # fmt: skip
    png = subprocess.run(cmd, capture_output=True, check=True).stdout
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"no frame decoded from {video} at {t:.2f} s")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def panel_box(img: np.ndarray) -> tuple[int, int, int, int]:
    """(top, bottom, left, right) of the chart panel: the largest white connected region."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, _, stats, _ = cv2.connectedComponentsWithStats((gray >= WHITE_LEVEL).astype(np.uint8))
    x, y, w, h, _ = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
    return int(y), int(y + h), int(x), int(x + w)


def cell_label(strokes: pd.DataFrame, picks: pd.DataFrame) -> str:
    """'answer: <option> ✓ · 3 strokes (1 erased)' or '... · no annotations'."""
    if len(picks):
        last = picks.sort_values("start_pupil_s").iloc[-1]
        mark = {"True": " ✓", "False": " ✗"}.get(str(last["is_correct"]), "")
        answer = f"answer: {last['answer']}{mark}"
    else:
        answer = "no answer selected"
    erased = 0 if strokes.empty else int((~strokes.kept.astype(str).eq("True")).sum())
    if strokes.empty:
        notes = "no annotations"
    else:
        notes = f"{len(strokes)} stroke{'s' * (len(strokes) != 1)}" + (f" ({erased} erased)" if erased else "")
    return f"{answer} · {notes}"


def final_frames(pdir: Path, before: float) -> tuple[pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    """Task rows (as in the dilation grid) with a label each, and the frame just before each submit."""
    pid = pdir.name
    timeline = pd.read_csv(pdir / f"{pid}_event_timeline.csv")
    windows = task_windows(timeline)
    graphs = timeline[timeline.event == "graph"].set_index(["block", "task"])
    video = pdir / f"{pid}_screen.mov"
    content = screen_content_size(video)
    out_dir = pdir / f"{pid}_final_charts"
    out_dir.mkdir(exist_ok=True)
    frames, labels = {}, []
    for r in windows.to_dict("records"):
        key = (r["block"], r["source_task"])
        t = graphs.loc[key, "end_screen_s"] - before
        img = grab_frame(video, t, content)
        sel = (timeline.block == r["block"]) & (timeline.task == r["source_task"])
        strokes = timeline[sel & (timeline.event == "annotation_stroke")]
        picks = timeline[sel & (timeline.event == "answer_select")]
        white = float((img.min(axis=2) >= WHITE_LEVEL).mean())
        if white < CHART_WHITE_FRACTION:
            print(f"warning: {pid} {key}: frame at {t:.2f} s is {white:.2f} white; may not be the chart slide")
        late = strokes.end_screen_s > t
        if late.any():
            print(f"warning: {pid} {key}: {int(late.sum())} stroke(s) end after the frame")
        frames[(r["block"], r["task"])] = img
        labels.append(cell_label(strokes, picks))
        cv2.imwrite(str(out_dir / f"{r['block']}-{r['source_task']}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    # one crop for all cells (the union of each frame's page box), so they share a scale
    boxes = np.array([panel_box(img) for img in frames.values()])
    h, w = next(iter(frames.values())).shape[:2]
    top, bottom, left, right = boxes[:, 0].min(), boxes[:, 1].max(), boxes[:, 2].min(), boxes[:, 3].max()
    dy, dx = int(MARGIN * (bottom - top)), int(MARGIN * (right - left))
    top, bottom, left, right = max(0, top - dy), min(h, bottom + dy), max(0, left - dx), min(w, right + dx)
    print(f"{pid}: grid crop x {left}-{right}, y {top}-{bottom} of {w} x {h}")
    frames = {k: img[top:bottom, left:right] for k, img in frames.items()}
    return windows.assign(label=labels), frames


def plot(pid: str, windows: pd.DataFrame, frames: dict[tuple[str, str], np.ndarray], before: float):
    """Rows = chart type in BLOCK_ORDER, columns = task in TASK_ORDER, as in task_pupil_dilation.plot."""
    present = list(windows.task.unique())
    tasks = [t for t in TASK_ORDER if t in present] + [t for t in present if t not in TASK_ORDER]
    shown = windows.drop_duplicates("block_index").sort_values("block_index").block.tolist()
    blocks = [b for b in BLOCK_ORDER if b in shown] + [b for b in shown if b not in BLOCK_ORDER]
    h, w = next(iter(frames.values())).shape[:2]
    fig, axes = plt.subplots(len(blocks), len(tasks), squeeze=False,
                             figsize=(CELL_W_IN * len(tasks) + 0.6, (CELL_W_IN * h / w + 0.45) * len(blocks) + 0.6))  # fmt: skip
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color("0.85")
        ax.text(0.5, 0.5, "not in block", transform=ax.transAxes, ha="center", va="center", color="0.6", fontsize=8)
    for j, task in enumerate(tasks):
        axes[0, j].set_title(task, fontsize=11, fontweight="bold", pad=16)
    for i, block in enumerate(blocks):
        axes[i, 0].set_ylabel(f"$\\bf{{{block}}}$ (shown {shown.index(block) + 1}/{len(shown)})", fontsize=10)
    for r in windows.to_dict("records"):
        ax = axes[blocks.index(r["block"]), tasks.index(r["task"])]
        ax.texts[0].remove()
        ax.imshow(frames[(r["block"], r["task"])])
        name = "" if r["source_task"] == r["task"] else f"[{r['source_task']}] "
        ax.text(0.0, 1.01, (name + r["label"]).replace("$", r"\$"), transform=ax.transAxes,
                ha="left", va="bottom", fontsize=7.5)  # fmt: skip
    fig.suptitle(f"{pid}: each chart as shown {before:g} s before submit (screen recording)", fontsize=12)
    fig.tight_layout()
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("participant_dirs", type=Path, nargs="+")
    ap.add_argument("--before", type=float, default=0.2, help="seconds before submit to take the frame")
    args = ap.parse_args()
    for pdir in args.participant_dirs:
        pid = pdir.name
        windows, frames = final_frames(pdir, args.before)
        out = pdir / f"{pid}_final_charts.png"
        plot(pid, windows, frames, args.before).savefig(out, dpi=150)
        print(f"wrote {out}")
        print(windows[["block", "task", "label"]].to_string(index=False))


if __name__ == "__main__":
    main()
