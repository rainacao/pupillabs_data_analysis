import io

import cv2
import numpy as np
import pandas as pd

from pupil_analysis.aoi import (
    AOI,
    aois_from_frame,
    aois_to_frame,
    axis_lines,
    binned_aoi,
    detect_aois,
    dwell_table,
    label_points,
    panel_box,
)

W, H = 2386, 1668
PANEL = (700, 420, 2300, 1380)  # left, top, right, bottom
AXIS_X, AXIS_TOP, AXIS_Y, AXIS_RIGHT = 860, 600, 1280, 2170
RADIO_Y = [520, 590, 660]


def slide(chosen: int | None = None, legend: bool = False) -> np.ndarray:
    """Synthetic reVISit chart slide in the p1 layout (BGR)."""
    img = np.full((H, W, 3), 115, np.uint8)
    left, top, right, bottom = PANEL
    img[top:bottom, left:right] = 253
    # gridlines (light) and axes (dark, 2 px, antialiased edge)
    for y in range(AXIS_TOP, AXIS_Y, 100):
        img[y, AXIS_X:AXIS_RIGHT] = 230
    img[AXIS_TOP : AXIS_Y + 1, AXIS_X : AXIS_X + 2] = 118
    img[AXIS_Y : AXIS_Y + 2, AXIS_X:AXIS_RIGHT] = 118
    # area fill (saturated) over the plot
    img[900:AXIS_Y, AXIS_X + 2 : AXIS_RIGHT] = (208, 160, 110)
    # chart title and y-axis title text
    cv2.putText(img, "Chart title", (800, 520), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 0), 5)
    cv2.putText(img, "Price ($)", (760, 575), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    if legend:
        img[620:640, 2220:2240] = (200, 120, 60)
        img[660:680, 2220:2240] = (150, 80, 30)
    # toolbar: white buttons above the panel
    for x in (1700, 1830, 1960):
        img[335:400, x : x + 110] = 253
    # question text, radios, Next button
    cv2.putText(img, "What is the value?", (40, 380), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    for k, y in enumerate(RADIO_Y):
        cv2.circle(img, (50, y), 20, (253, 253, 253), -1)
        if chosen == k:
            cv2.circle(img, (50, y), 20, (230, 120, 20), -1)
            cv2.circle(img, (50, y), 7, (253, 253, 253), -1)
    img[760:840, 420:560] = (208, 113, 23)
    return img


def by_name(aois):
    return {a.name: a for a in aois}


def test_panel_and_axes():
    img = slide()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert panel_box(gray) == PANEL
    (xa_y, _, xa_right), (ya_x, ya_top, _) = axis_lines(img, PANEL)
    assert abs(xa_y - AXIS_Y) <= 1 and abs(ya_x - AXIS_X) <= 1
    assert abs(ya_top - AXIS_TOP) <= 1 and abs(xa_right - AXIS_RIGHT) <= 1


def test_detect_layout_and_chosen_option():
    a = by_name(detect_aois(slide(), slide(chosen=1)))
    assert [n for n in a if n.startswith("option_")] == ["option_1", "option_2", "option_3"]
    assert [a[f"option_{k}"].chosen for k in (1, 2, 3)] == [False, True, False]
    # each option band contains its radio; the question sits above the first one
    for k, y in enumerate(RADIO_Y):
        assert a[f"option_{k + 1}"].contains(np.array([50]), np.array([y]))[0]
    assert a["question"].contains(np.array([200]), np.array([370]))[0]
    assert a["next"].rects == [(420, 760, 560, 840)]
    assert a["toolbar"].rects == [(1700, 335, 2070, 400)]
    assert not a["legend"].rects


def test_chart_parts_and_legend():
    aois = detect_aois(slide(legend=True))
    a = by_name(aois)
    content = (W, H)
    pts = {
        "title": (1200, 470),
        "y_axis": (780, 900),  # tick-label column
        "plot": (1500, 1000),  # inside the fill
        "x_axis": (1500, 1330),
        "legend": (2230, 650),
        "toolbar": (1750, 360),
        "other": (1000, 1500),
    }
    xs, ys = np.array([p[0] for p in pts.values()]), np.array([p[1] for p in pts.values()])
    assert list(label_points(xs, ys, aois, content)) == list(pts)
    # the y-axis title above the plot belongs to the y axis, not the plot or the title
    assert label_points(np.array([800]), np.array([565]), aois, content)[0] == "y_axis"
    assert a["legend"].rects


def test_label_points_off_screen_and_unmapped():
    aois = [AOI("box", [(0, 0, 10, 10)])]
    out = label_points(np.array([5, -1, np.nan, 50]), np.array([5, 5, 5, 50]), aois, (100, 100))
    assert list(out) == ["box", "off_screen", "unmapped", "other"]


def test_frame_round_trip():
    aois = detect_aois(slide(legend=True), slide(chosen=2))
    back = aois_from_frame(pd.read_csv(io.StringIO(aois_to_frame(aois).to_csv(index=False))))
    assert [(a.name, a.rects, a.chosen) for a in back if a.rects] == [
        (a.name, a.rects, a.chosen) for a in aois if a.rects
    ]


def test_binned_aoi_and_dwell():
    aois = [AOI("a", [(0, 0, 10, 10)]), AOI("b", [(10, 0, 20, 10)])]
    # 0.00-0.10 s in a, 0.10-0.15 s in b, 0.15-0.20 s unmapped only, 0.20-0.25 s no samples, 0.25-0.30 s a
    t = np.array([0.01, 0.06, 0.11, 0.16, 0.26])
    gaze = pd.DataFrame({"timestamp": 100 + t, "sx": [5, 5, 15, np.nan, 5], "sy": [5, 5, 5, np.nan, 5]})
    bins = binned_aoi(gaze, 100.0, 100.3, 0.05, aois, (100, 100))
    assert list(bins) == ["a", "a", "b", "unmapped", "no_gaze", "a"]
    d = dwell_table(bins, 0.05, ["a", "b", "no_gaze"]).set_index("aoi")
    assert d.loc["a", "dwell_s"] == 0.15 and d.loc["a", "entries"] == 2 and d.loc["a", "first_entry_s"] == 0
    assert d.loc["b", "first_entry_s"] == 0.1 and d.loc["no_gaze", "entries"] == 1
    # a bin with mapped and unmapped samples takes the mapped label
    g2 = pd.DataFrame({"timestamp": [100.01, 100.02, 100.03], "sx": [np.nan, np.nan, 15], "sy": [np.nan, np.nan, 5]})
    assert binned_aoi(g2, 100.0, 100.05, 0.05, aois, (100, 100)).iloc[0] == "b"


def test_scaled_display_finds_axes_not_panel_edge():
    # monitor sessions draw the same page ~1.5x larger, with soft (interpolated) edges
    big = cv2.resize(slide(), None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    (xa_y, _, _), (ya_x, ya_top, _) = axis_lines(big, panel_box(gray))
    assert abs(xa_y - 1.5 * AXIS_Y) <= 3 and abs(ya_x - 1.5 * AXIS_X) <= 3 and abs(ya_top - 1.5 * AXIS_TOP) <= 3


def test_question_starts_at_its_text():
    a = by_name(detect_aois(slide()))
    q_top = a["question"].rects[0][1]
    # text baseline at 380, ~1 line (about 25 px) high: the box starts half a line above it, below the toolbar top
    assert 335 < q_top < 360
