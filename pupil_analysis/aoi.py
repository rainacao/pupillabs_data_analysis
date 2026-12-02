"""Areas of interest (AOIs) on a reVISit chart slide, measured from a screen-recording frame.

All coordinates are screen-recording content pixels (top-left origin), the same frame as
`<pid>_gaze_screen.csv` (`sx`, `sy`).

Layout of a chart slide (p1, iPad): the question and its radio options on the left, a blue Next button below
them, the Pen/Eraser/Undo/Redo/Clear toolbar above the chart, and the chart in a white panel. The panel's
position and size change from chart to chart, so every box is measured on each task's own frame:

- `title`, `y_axis`, `plot`, `x_axis`, `legend`, `chart_other`: the chart panel (largest white region),
  split at the axis lines. The axis lines are the long, dark, unsaturated straight lines in the panel;
  area fills are saturated and gridlines light, so neither counts.
- `question`, `option_1` ... `option_N`, `next`: the column left of the panel. Options are numbered top to
  bottom (the reVISit export does not keep the option texts); each option's band reaches halfway to its
  neighbours. The question runs from the toolbar's top edge to the first option band.
- `toolbar`: the drawing buttons above the panel.
- `other`: anywhere else on the screen (browser chrome, reVISit header, empty background).
- `off_screen`: mapped gaze outside the screen content.

Each AOI is one or more rectangles `(x0, y0, x1, y1)`, half-open on the right/bottom. A point takes the
first AOI in `AOI_ORDER` that contains it, so the order settles overlaps.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd

WHITE_LEVEL = 200  # grey level counted as white (chart panel, radio buttons, enabled tool buttons)
BUTTON_LEVEL = 170  # disabled tool buttons are 181 on p1; the page background is 115
DARK_LEVEL = 120  # text on the white chart panel: grey <= this
PAGE_TEXT_LEVEL = 60  # text on the grey page (background 115 on p1, black text): grey <= this
# Axis lines are 1-2 px, antialiased, and on area charts drawn over the fill, so they are found by local contrast:
# a pixel darker by >= LINE_CONTRAST than the brightest pixel within 3 px across the line (black-hat, 7 px).
# Measured on p1 (5 charts): at 15 gridlines also pass, at 25 only the two axes, at 40 some axes are lost.
LINE_CONTRAST = 25
GAP_BRIDGE = 7  # px gap along a line that is bridged
AXIS_MIN_LEN = 200  # px; a straight line this long is an axis line (tick marks and text are far shorter)
# The px sizes above were set on p1 (iPad, 2386 x 1668), where the chart panel is 1594-1704 px wide (median 1638).
# Other displays draw the same page larger (p4, 3840 x 2160 monitor: ~2400 px), so they are scaled by panel width.
P1_PANEL_W = 1638

# Fixed AOI order: first match wins; also the row order of the dwell table.
CHART_AOIS = ["title", "y_axis", "plot", "x_axis", "legend", "chart_other"]
NON_AOI = ["other", "off_screen", "unmapped", "no_gaze"]


@dataclass
class AOI:
    name: str
    rects: list[tuple[int, int, int, int]] = field(default_factory=list)
    chosen: bool = False  # option AOIs: the radio button is selected in the final frame

    def contains(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        hit = np.zeros(np.shape(x), bool)
        for x0, y0, x1, y1 in self.rects:
            hit |= (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
        return hit


# Colours of the AOI groups, from the dataviz reference categorical palette (violet left out: the
# videos use purple for the chosen option).
AOI_COLORS_HEX = {
    "plot": "#2a78d6", "option": "#eb6834", "x_axis": "#1baf7a", "title": "#eda100", "question": "#e87ba4",
    "y_axis": "#008300", "legend": "#e34948", "toolbar": "#8c8c8c", "next": "#8c8c8c", "chart_other": "#c8c8c8",
    "other": "#e6e6e6", "off_screen": "#555555", "unmapped": "#ffffff", "no_gaze": "#ffffff",
}  # fmt: skip


def group(name: str) -> str:
    return "option" if name.startswith("option_") else name


def color_bgr(name: str) -> tuple[int, int, int]:
    h = AOI_COLORS_HEX[group(name)].lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def draw_aois(img: np.ndarray, aois: list[AOI], scale: float = 1.0, highlight: str | None = None,
              labels: bool = True) -> None:  # fmt: skip
    """Outline each AOI on a BGR image (in place); `highlight` is drawn thick and filled translucently."""
    for a in aois:
        c = color_bgr(a.name)
        for x0, y0, x1, y1 in a.rects:
            p0, p1 = (int(x0 * scale), int(y0 * scale)), (int(x1 * scale) - 1, int(y1 * scale) - 1)
            if a.name == highlight:
                over = img.copy()
                cv2.rectangle(over, p0, p1, c, -1)
                cv2.addWeighted(over, 0.25, img, 0.75, 0, dst=img)
            cv2.rectangle(img, p0, p1, c, 4 if a.name == highlight else 1, cv2.LINE_AA)
        if labels and a.rects and a.name != "chart_other":
            x0, y0 = a.rects[0][:2]
            text = a.name + (" (chosen)" if a.chosen else "")
            cv2.putText(img, text, (int(x0 * scale) + 4, int(y0 * scale) + (14 if scale < 1 else 18)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45 if scale < 1 else 0.9, c, 1 if scale < 1 else 2, cv2.LINE_AA)  # fmt: skip


def panel_box(gray: np.ndarray) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the chart panel: the largest white connected region."""
    _, _, stats, _ = cv2.connectedComponentsWithStats((gray >= WHITE_LEVEL).astype(np.uint8))
    x, y, w, h, _ = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
    return int(x), int(y), int(x + w), int(y + h)


def _components(mask: np.ndarray) -> np.ndarray:
    """Connected-component stats (x, y, w, h, area) of a boolean mask, background dropped."""
    if mask.size == 0:  # OpenCV segfaults on an empty image
        return np.zeros((0, 5), np.int32)
    return cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2][1:]


def _runs(profile: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index ranges where `profile` is true."""
    d = np.diff(np.concatenate([[0], profile.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def axis_lines(bgr: np.ndarray, panel: tuple[int, int, int, int]) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """((x_axis_y, x_left, x_right), (y_axis_x, y_top, y_bottom)) in frame px.

    The x axis is the lowest long horizontal line in the panel; the y axis the leftmost long vertical one. (The
    bottom and left gridlines, where they pass the threshold, coincide with the axes.)
    """
    left, top, right, bottom = panel
    sub = cv2.cvtColor(bgr[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    scale = (right - left) / P1_PANEL_W
    k = 2 * round(3 * scale) + 1  # black-hat width across the line: 7 px on p1
    gap, min_len = max(round(GAP_BRIDGE * scale), 1), round(AXIS_MIN_LEN * scale)

    def lines(across: tuple[int, int], along: tuple[int, int]) -> np.ndarray:
        contrast = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones(across, np.uint8)).astype(int) - sub
        mask = (contrast >= LINE_CONTRAST).astype(np.uint8)
        # Gridlines crossing an axis lower its contrast for 1-3 px (p1 line/value); bridge such gaps first.
        bridge = np.ones((1, gap) if along[0] == 1 else (gap, 1), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, bridge)
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(along, np.uint8))

    horiz = lines((k, 1), (1, min_len))
    vert = lines((1, k), (min_len, 1))
    # The panel's own edge against the grey page is soft on scaled recordings (p4) and would pass as a line.
    for m in (horiz, vert):
        m[:k], m[-k:], m[:, :k], m[:, -k:] = 0, 0, 0, 0
    rows, cols = np.flatnonzero(horiz.any(axis=1)), np.flatnonzero(vert.any(axis=0))
    if not len(rows) or not len(cols):
        raise ValueError("no axis lines found in the chart panel")
    # An antialiased line can step by a pixel along its length, so its extent is taken over a 3 px band.
    xy = int(rows[-1])
    xs = np.flatnonzero(horiz[max(xy - 2, 0) : xy + 1].any(axis=0))
    yx = int(cols[0])
    ys = np.flatnonzero(vert[:, yx : yx + 3].any(axis=1))
    return (xy + top, int(xs[0]) + left, int(xs[-1]) + 1 + left), (yx + left, int(ys[0]) + top, int(ys[-1]) + 1 + top)


def chart_aois(bgr: np.ndarray, panel: tuple[int, int, int, int]) -> list[AOI]:
    left, top, right, bottom = panel
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    (xa_y, _, xa_right), (ya_x, ya_top, _) = axis_lines(bgr, panel)
    plot_right = xa_right

    # Text lines above the plot, in the columns right of the y axis (so tick labels don't count): the last one is
    # the y-axis title when there are two or more, the rest the chart title. (+4 px skips the antialiased axis and tick.)
    text_rows = (gray[top:ya_top, ya_x + 4 : plot_right] <= DARK_LEVEL).any(axis=1)
    lines = _runs(text_rows)
    if len(lines) >= 2:
        y_title_top = top + int(lines[-1][0] + lines[-2][1]) // 2  # halfway into the gap between the two lines
        cols = np.flatnonzero(
            (gray[top + lines[-1][0] : top + lines[-1][1], left:plot_right] <= DARK_LEVEL).any(axis=0)
        )
        y_title_right = left + int(cols[-1]) + 1
    else:
        y_title_top, y_title_right = ya_top, ya_x

    # Legend: non-white marks right of the plot that end above the x axis (the x-axis title sits at the axis) and
    # are not cut by the plot edge (a data point drawn on the last x value pokes out of the plot).
    legend = AOI("legend")
    right_mask = gray[y_title_top:xa_y, plot_right + 1 : right] < WHITE_LEVEL
    boxes = [s for s in _components(right_mask) if s[1] + s[3] < xa_y - y_title_top and s[0] > 0]
    if boxes:
        b = np.array(boxes)
        x0, y0 = b[:, 0].min(), b[:, 1].min()
        x1, y1 = (b[:, 0] + b[:, 2]).max(), (b[:, 1] + b[:, 3]).max()
        pad = int(np.median(b[:, 3]))  # one legend-row height around the marks
        legend.rects = [(int(plot_right + 1 + x0 - pad), int(y_title_top + y0 - pad),
                         int(min(plot_right + 1 + x1 + pad, right)), int(y_title_top + y1 + pad))]  # fmt: skip

    return [
        AOI("title", [(left, top, right, y_title_top)]),
        AOI("y_axis", [(left, y_title_top, ya_x, xa_y), (ya_x, y_title_top, max(y_title_right, ya_x), ya_top)]),
        AOI("plot", [(ya_x, ya_top, plot_right, xa_y)]),
        AOI("x_axis", [(left, xa_y, right, bottom)]),
        legend,
        AOI("chart_other", [(left, top, right, bottom)]),
    ]


def toolbar_box(gray: np.ndarray, panel: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Bounding box of the drawing buttons: button-sized light components in the row just above the panel."""
    left, top, right, _ = panel
    stats = _components(gray[:top] >= BUTTON_LEVEL)
    x, w, h = stats[:, 0], stats[:, 2], stats[:, 3]
    # A button is wider than tall and much smaller than the address bar or the progress bar.
    cand = stats[(w > h) & (w < (right - left) / 4) & (h > 0.02 * gray.shape[0]) & (x + w > left)]
    if not len(cand):
        raise ValueError("no toolbar buttons found above the chart panel")
    low = cand[cand[:, 1] + cand[:, 3] == (cand[:, 1] + cand[:, 3]).max()]
    row = cand[np.abs(cand[:, 1] - low[0, 1]) <= low[0, 3] / 2]  # same row as the lowest button
    return (
        int(row[:, 0].min()),
        int(row[:, 1].min()),
        int((row[:, 0] + row[:, 2]).max()),
        int((row[:, 1] + row[:, 3]).max()),
    )


def radio_buttons(gray: np.ndarray, x_max: int, y_min: int) -> np.ndarray:
    """(x, y, w, h) of the radio buttons: round white blobs left of `x_max`, below `y_min`, top to bottom."""
    stats = _components(gray[y_min:, :x_max] >= WHITE_LEVEL)
    w, h, a = stats[:, 2], stats[:, 3], stats[:, 4]
    fill = a / np.maximum(w * h, 1)
    ok = (np.abs(w - h) <= 0.1 * w) & (fill > 0.6) & (fill < 0.95) & (w > 0.01 * gray.shape[0])
    r = stats[ok][:, :4].copy()
    r[:, 1] += y_min
    return r[np.argsort(r[:, 1])]


def next_button(bgr: np.ndarray, x_max: int) -> tuple[int, int, int, int] | None:
    """Bounding box of the blue Next button (largest strongly blue component left of `x_max`)."""
    sub = bgr[:, :x_max].astype(int)
    stats = _components(sub[..., 0] - sub[..., 2] > 120)
    if not len(stats):
        return None
    x, y, w, h, _ = stats[int(np.argmax(stats[:, 4]))]
    return int(x), int(y), int(x + w), int(y + h)


def is_selected(bgr: np.ndarray, box) -> bool:
    """Whether a radio button is selected: more blue than white inside its box."""
    x, y, w, h = box
    sub = bgr[y : y + h, x : x + w].astype(int)
    return bool(((sub[..., 0] - sub[..., 2]) > 120).mean() > 0.3)


def question_top(gray: np.ndarray, col: int, y_min: int, y_max: int) -> int:
    """Top of the question text: the block of text lines just above the options, in the column left of `col`.

    Text lines are rows with dark pixels; going up from the options, lines belong to the question while the gap to
    the next one is under two line heights. Half a line height is added above it. The question is top-aligned with
    the toolbar on p1 but vertically centred on the monitor sessions (p4), so it is measured.
    """
    lines = _runs((gray[y_min:y_max, :col] <= PAGE_TEXT_LEVEL).any(axis=1))
    if not lines:
        return y_min
    height = float(np.median([e - s for s, e in lines]))
    first = len(lines) - 1
    while first > 0 and lines[first][0] - lines[first - 1][1] < 2 * height:
        first -= 1
    return max(y_min + int(lines[first][0] - height / 2), y_min)


def detect_aois(bgr: np.ndarray, final_bgr: np.ndarray | None = None) -> list[AOI]:
    """AOIs of one chart slide, from a clean frame (`bgr`, before any annotation or selection).

    `final_bgr`, a frame of the same slide just before submit, marks the option whose radio is selected.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    panel = panel_box(gray)
    tool = toolbar_box(gray, panel)
    nxt = next_button(bgr, panel[0])
    radios = radio_buttons(gray, panel[0], tool[1])
    if not len(radios):
        raise ValueError("no radio buttons found left of the chart panel")
    centres = radios[:, 1] + radios[:, 3] / 2
    pitch = np.diff(centres)
    half = (
        np.concatenate([[pitch[0] if len(pitch) else radios[0, 3]], pitch, [pitch[-1] if len(pitch) else radios[0, 3]]])
        / 2
    )
    col = panel[0]
    options = []
    for k, (c, box) in enumerate(zip(centres, radios)):
        o = AOI(f"option_{k + 1}", [(0, int(c - half[k]), col, int(c + half[k + 1]))])
        o.chosen = final_bgr is not None and is_selected(final_bgr, box)
        options.append(o)
    first_option_top = options[0].rects[0][1]
    q_top = question_top(gray, col, tool[1], first_option_top)
    aois = [AOI("toolbar", [tool]), AOI("question", [(0, q_top, col, first_option_top)]), *options]
    if nxt is not None:
        aois.append(AOI("next", [nxt]))
    aois += chart_aois(bgr, panel)
    return aois


def aois_to_frame(aois: list[AOI]) -> pd.DataFrame:
    rows = [{"aoi": a.name, "rect": k, "x0": r[0], "y0": r[1], "x1": r[2], "y1": r[3], "chosen": a.chosen}
            for a in aois for k, r in enumerate(a.rects)]  # fmt: skip
    return pd.DataFrame(rows)


def aois_from_frame(df: pd.DataFrame) -> list[AOI]:
    """Inverse of `aois_to_frame`, keeping the row order (= priority order)."""
    out: dict[str, AOI] = {}
    for r in df.to_dict("records"):
        a = out.setdefault(str(r["aoi"]), AOI(str(r["aoi"]), chosen=str(r["chosen"]) == "True"))
        a.rects.append((int(r["x0"]), int(r["y0"]), int(r["x1"]), int(r["y1"])))
    return list(out.values())


def label_points(x: np.ndarray, y: np.ndarray, aois: list[AOI], content: tuple[int, int]) -> np.ndarray:
    """AOI name for each point; `off_screen` outside the content, `other` on screen but in no AOI, `unmapped` for NaN."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = np.full(x.shape, "other", dtype=object)
    done = np.zeros(x.shape, bool)
    nan = ~(np.isfinite(x) & np.isfinite(y))
    out[nan], done[nan] = "unmapped", True
    off = ~done & ((x < 0) | (y < 0) | (x >= content[0]) | (y >= content[1]))
    out[off], done[off] = "off_screen", True
    for a in aois:
        hit = ~done & a.contains(x, y)
        out[hit], done[hit] = a.name, True
    return out


def binned_aoi(gaze: pd.DataFrame, t0: float, t1: float, bin_s: float, aois: list[AOI],
               content: tuple[int, int]) -> pd.Series:  # fmt: skip
    """AOI per `bin_s` bin over [t0, t1) (Pupil s): the most common label of the gaze samples in the bin.

    Mapped labels win over `unmapped` when a bin has both; bins without samples are `no_gaze`.
    `gaze` needs `timestamp`, `sx`, `sy`. Index: bin start, s from `t0`.
    """
    n = int(np.ceil((t1 - t0) / bin_s - 1e-9))
    g = gaze[(gaze.timestamp >= t0) & (gaze.timestamp < t1)]
    labels = pd.Series(label_points(g.sx.to_numpy(), g.sy.to_numpy(), aois, content), index=g.index)
    b = ((g.timestamp - t0) // bin_s).astype(int).clip(upper=n - 1)
    out = pd.Series("no_gaze", index=np.arange(n) * bin_s, dtype=object)
    df = pd.DataFrame({"bin": b, "label": labels})
    mapped = df[df.label != "unmapped"]
    for src in (df, mapped):  # mapped majority overrides an all-bin majority
        if len(src):
            maj = src.groupby("bin").label.agg(lambda s: s.value_counts().index[0])
            out.iloc[maj.index.to_numpy()] = maj.to_numpy()
    return out


def dwell_table(bins: pd.Series, bin_s: float, names: list[str]) -> pd.DataFrame:
    """Per AOI: dwell s, % of the window, number of entries (runs of bins), first entry (s from window start)."""
    labels = bins.to_numpy()
    starts = np.r_[True, labels[1:] != labels[:-1]]
    rows = []
    for name in names:
        hit = labels == name
        rows.append({
            "aoi": name,
            "dwell_s": round(hit.sum() * bin_s, 3),
            "dwell_pct": round(100 * hit.mean(), 2) if len(hit) else np.nan,
            "entries": int((hit & starts).sum()),
            "first_entry_s": round(float(bins.index[np.argmax(hit)]), 3) if hit.any() else np.nan,
        })  # fmt: skip
    return pd.DataFrame(rows)
