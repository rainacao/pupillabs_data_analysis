"""Areas of interest per chart, measured from the screen recording, and gaze dwell in each.

    uv run python scripts/aoi_dwell.py recordings/p1

For every chart slide (`graph` event) in `<pid>_event_timeline.csv`:
- grabs a clean frame `--clean-at` s after the chart appears (before any annotation or answer) and measures the
  AOIs on it (`pupil_analysis.aoi.detect_aois`); a frame `--before` s before submit marks the chosen option;
- assigns the screen-mapped gaze (`<pid>_gaze_screen.csv`, confidence >= `--gaze-min-confidence`) to AOIs in
  50 ms bins (most common label per bin, as in the pupil trace);
- sums dwell per AOI over the chart slide (onset -> submit).

Outputs:
- `<pid>_aois.csv`: block, task, aoi, rect, x0, y0, x1, y1 (screen-recording content px), chosen.
- `<pid>_aoi_dwell.csv`: block, task, aoi, dwell_s, dwell_pct, entries, first_entry_s (s from chart onset).
  `option` rows are summed over all options; the chosen one is also listed as `option_chosen`.
- `<pid>_aois/<block>-<task>.png`: the submit frame with every AOI drawn, for checking the boxes by eye.

Frame times use `start_screen_s` / `end_screen_s` from the timeline, as in `final_charts.py`.
"""

import argparse
from pathlib import Path

import cv2
import pandas as pd
from final_charts import grab_frame
from sync_video import screen_content_size

from pupil_analysis.aoi import AOI, CHART_AOIS, NON_AOI, aois_to_frame, binned_aoi, detect_aois, draw_aois, dwell_table
from pupil_analysis.provenance import write_record

BIN_S = 0.05  # as the pupil trace
GAZE_MIN_CONFIDENCE = 0.6  # as sync_video.py's drawn gaze


def dwell_names(aois: list[AOI]) -> list[str]:
    names = [a.name for a in aois if a.name not in CHART_AOIS] + CHART_AOIS
    return names + NON_AOI


def load_screen_gaze(pdir: Path, min_conf: float) -> pd.DataFrame:
    sg = pd.read_csv(pdir / f"{pdir.name}_gaze_screen.csv", dtype={"tags": str})  # tag ids or "content-..."
    if sg.confidence.min() > min_conf + 0.01:
        print(f"warning: gaze_screen.csv only has confidence >= {sg.confidence.min():.2f}; rerun screen_mapping.py")
    return sg[sg.confidence >= min_conf]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("participant_dir", type=Path)
    ap.add_argument("--clean-at", type=float, default=0.5, help="s after chart onset for the AOI frame")
    ap.add_argument("--before", type=float, default=0.2, help="s before submit for the chosen-option frame")
    ap.add_argument("--gaze-min-confidence", type=float, default=GAZE_MIN_CONFIDENCE)
    args = ap.parse_args()
    pdir: Path = args.participant_dir
    pid = pdir.name
    timeline = pd.read_csv(pdir / f"{pid}_event_timeline.csv")
    video = pdir / f"{pid}_screen.mov"
    content = screen_content_size(video)
    gaze_path = pdir / f"{pid}_gaze_screen.csv"
    gaze = load_screen_gaze(pdir, args.gaze_min_confidence) if gaze_path.exists() else None
    if gaze is None:
        print(f"no {gaze_path.name}: AOIs only, no dwell (run screen_mapping.py first)")
    check_dir = pdir / f"{pid}_aois"
    check_dir.mkdir(exist_ok=True)

    aoi_rows, dwell_rows = [], []
    graphs = timeline[(timeline.event == "graph") & timeline.in_recording.astype(str).eq("True")]
    for g in graphs.itertuples():
        key = f"{g.block}-{g.task}"
        ev = timeline[(timeline.block == g.block) & (timeline.task == g.task)]
        early = ev[ev.event.isin(["annotation_stroke", "answer_select"])]
        if len(early) and (early.start_pupil_s - g.start_pupil_s).min() < args.clean_at:
            print(f"warning {key}: a stroke or answer starts before the AOI frame at +{args.clean_at} s")
        clean = cv2.cvtColor(grab_frame(video, g.start_screen_s + args.clean_at, content), cv2.COLOR_RGB2BGR)
        final = cv2.cvtColor(grab_frame(video, g.end_screen_s - args.before, content), cv2.COLOR_RGB2BGR)
        try:
            aois = detect_aois(clean, final)
        except ValueError as e:
            print(f"skip {key}: {e}")
            continue
        df = aois_to_frame(aois)
        aoi_rows.append(df.assign(block=g.block, task=g.task))
        check = final.copy()
        draw_aois(check, aois)
        cv2.imwrite(str(check_dir / f"{key}.png"), check)
        chosen = [a.name for a in aois if a.chosen]
        n_opt = sum(a.name.startswith("option_") for a in aois)
        msg = f"{key}: {n_opt} options, chosen {chosen or 'none detected'}, legend {'yes' if any(a.name == 'legend' and a.rects for a in aois) else 'no'}"
        if gaze is not None:
            bins = binned_aoi(gaze, g.start_pupil_s, g.end_pupil_s, BIN_S, aois, content)
            d = dwell_table(bins, BIN_S, dwell_names(aois))
            opt = d[d.aoi.str.startswith("option_")]
            extra = [{"aoi": "option", "dwell_s": opt.dwell_s.sum(), "dwell_pct": opt.dwell_pct.sum(),
                      "entries": int(opt.entries.sum()), "first_entry_s": opt.first_entry_s.min()}]  # fmt: skip
            if chosen:
                extra.append(d[d.aoi == chosen[0]].iloc[0].to_dict() | {"aoi": "option_chosen"})
            d = pd.concat([d, pd.DataFrame(extra)], ignore_index=True)
            dwell_rows.append(d.assign(block=g.block, task=g.task))
            top = d[~d.aoi.isin(["option", "option_chosen"])].nlargest(3, "dwell_pct")
            msg += " | " + ", ".join(f"{r.aoi} {r.dwell_pct:.0f}%" for r in top.itertuples())
        print(msg)

    first = ["block", "task"]
    aoi_df = pd.concat(aoi_rows, ignore_index=True)
    aoi_df = aoi_df[first + [c for c in aoi_df.columns if c not in first]]
    aoi_df.to_csv(pdir / f"{pid}_aois.csv", index=False)
    outputs = [pdir / f"{pid}_aois.csv", check_dir]
    if dwell_rows:
        dw = pd.concat(dwell_rows, ignore_index=True)
        dw = dw[first + [c for c in dw.columns if c not in first]]
        dw.to_csv(pdir / f"{pid}_aoi_dwell.csv", index=False)
        outputs.append(pdir / f"{pid}_aoi_dwell.csv")
    for o in outputs:
        print(f"wrote {o}")
    write_record(pdir / f"{pid}_aois.provenance.json", {
        "outputs": outputs,
        "aoi_frame": f"start_screen_s + {args.clean_at} s (timeline screen clock, no extra offset)",
        "chosen_frame": f"end_screen_s - {args.before} s",
        "screen_content_px": content,
        "gaze": {"source": str(gaze_path) if gaze is not None else None, "min_confidence": args.gaze_min_confidence,
                 "bin_s": BIN_S, "bin_label": "most common AOI of the bin's mapped samples",
                 "window": "chart slide: graph start_pupil_s -> end_pupil_s"},
        "not_shifted": ["gaze timestamps (Pupil time); the layout is static during a slide"],
    })  # fmt: skip


if __name__ == "__main__":
    main()
