"""Validate blind P1-P10 & P7 annotations, compute IAA, flag disagreements, and freeze GT CSVs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.external_eval.prepare import ROOT, read_csv, write_csv
from benchmarks.paper_v1 import EVENTS_10, VALID_EVENT_STATUSES, VALID_P7_GT_STATUSES


def _cohen_kappa(labels_a: list[str], labels_b: list[str]) -> float | None:
    if len(labels_a) != len(labels_b) or not labels_a:
        return None
    n = len(labels_a)
    cats = sorted(set(labels_a) | set(labels_b))
    if len(cats) == 1:
        return 1.0
    p0 = sum(a == b for a, b in zip(labels_a, labels_b)) / float(n)
    pe = sum((labels_a.count(c) / float(n)) * (labels_b.count(c) / float(n)) for c in cats)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if p0 == 1.0 else 0.0
    return (p0 - pe) / (1.0 - pe)


def _parse_int(val: str | int | None) -> int | None:
    if val is None or str(val).strip() == "":
        return None
    f = float(str(val).strip())
    if not f.is_integer():
        raise ValueError(f"Expected integer frame index, got {val!r}")
    return int(f)


def _validate_event_rows(rows: list[dict], expected_frames: dict[str, int], source_name: str) -> dict[tuple[str, str], dict]:
    parsed: dict[tuple[str, str], dict] = {}
    by_swing: dict[str, dict[str, tuple[float, int, int]]] = defaultdict(dict)
    for r in rows:
        status = (r.get("status") or "").strip()
        if not status:
            continue
        if status not in VALID_EVENT_STATUSES:
            raise ValueError(f"{source_name}: invalid status {status!r} for {r.get('swing_id')} {r.get('event')}")
        sid = r["swing_id"]
        ev = r["event"]
        if ev not in EVENTS_10:
            raise ValueError(f"{source_name}: invalid event {ev!r}")
        lo = _parse_int(r.get("frame_lo"))
        hi = _parse_int(r.get("frame_hi"))
        if status in ("visible", "between_frames"):
            if lo is None or hi is None:
                raise ValueError(f"{source_name}: {sid} {ev} ({status}) requires frame_lo and frame_hi")
            n_fr = expected_frames[sid]
            if not (0 <= lo <= hi < n_fr):
                raise ValueError(f"{source_name}: {sid} {ev} frame bounds [{lo}, {hi}] out of [0, {n_fr - 1}]")
            by_swing[sid][ev] = (0.5 * (lo + hi), lo, hi)
        else:
            if lo is not None or hi is not None:
                raise ValueError(f"{source_name}: {sid} {ev} ({status}) must leave frame_lo/frame_hi blank")
        parsed[(sid, ev)] = {**r, "status": status, "frame_lo": lo, "frame_hi": hi}

    for sid, ev_map in by_swing.items():
        present = [ev for ev in EVENTS_10 if ev in ev_map]
        mids = [ev_map[ev][0] for ev in present]
        if any(b <= a for a, b in zip(mids, mids[1:])):
            raise ValueError(f"{source_name}: {sid} event midpoints are not strictly increasing: {list(zip(present, mids))}")
    return parsed


def _validate_p7_rows(rows: list[dict], expected_frames: dict[str, int], source_name: str) -> dict[str, dict]:
    parsed: dict[str, dict] = {}
    for r in rows:
        status = (r.get("gt_p7_status") or "").strip()
        if not status:
            continue
        if status not in VALID_P7_GT_STATUSES:
            raise ValueError(f"{source_name}: invalid gt_p7_status {status!r} for {r.get('swing_id')}")
        sid = r["swing_id"]
        lo = _parse_int(r.get("bracket_lo"))
        hi = _parse_int(r.get("bracket_hi"))
        if (lo is None) != (hi is None):
            raise ValueError(f"{source_name}: {sid} must provide both bracket_lo and bracket_hi or leave both blank")
        if status in ("unobservable", "absent") and (lo is not None or hi is not None):
            raise ValueError(f"{source_name}: {sid} ({status}) must leave bracket_lo/bracket_hi blank")
        if status == "between_frames" and (lo is None or hi is None):
            raise ValueError(f"{source_name}: {sid} between_frames requires bracket_lo and bracket_hi")
        if lo is not None and hi is not None:
            n_fr = expected_frames[sid]
            if not (0 <= lo <= hi < n_fr):
                raise ValueError(f"{source_name}: {sid} bracket [{lo}, {hi}] out of [0, {n_fr - 1}]")
        parsed[sid] = {**r, "gt_p7_status": status, "bracket_lo": lo, "bracket_hi": hi}
    return parsed


def _interval_distance(lo_a: int, hi_a: int, lo_b: int, hi_b: int) -> int:
    return max(lo_a - hi_b, 0, lo_b - hi_a)


def run_adjudication(
    manifest_csv: Path,
    ann_a_events: Path,
    ann_b_events: Path,
    ann_a_p7: Path,
    ann_b_p7: Path,
    out_dir: Path,
    adjudicated_events_csv: Path | None = None,
    adjudicated_p7_csv: Path | None = None,
    allow_single_annotator: bool = False,
) -> dict[str, Path]:
    manifest = read_csv(manifest_csv)
    expected_frames = {r["swing_id"]: int(r["expected_frames"]) for r in manifest}
    clip_by_swing = {r["swing_id"]: r["clip_id"] for r in manifest}
    pts_by_swing = {
        r["swing_id"]: {int(t["frame_index"]): float(t["timestamp_ms"]) for t in read_csv(r["timestamp_path"])}
        for r in manifest
    }

    a_ev = _validate_event_rows(read_csv(ann_a_events), expected_frames, "annotator_A_events")
    b_ev = _validate_event_rows(read_csv(ann_b_events), expected_frames, "annotator_B_events")
    a_p7 = _validate_p7_rows(read_csv(ann_a_p7), expected_frames, "annotator_A_p7")
    b_p7 = _validate_p7_rows(read_csv(ann_b_p7), expected_frames, "annotator_B_p7")

    # Compute IAA summary & disagreements
    iaa_rows: list[dict] = []
    disagreements: list[dict] = []

    for ev in list(EVENTS_10) + ["ALL_10_EVENTS"]:
        pairs = (
            [(sid, e) for sid in expected_frames for e in EVENTS_10 if (sid, e) in a_ev and (sid, e) in b_ev]
            if ev == "ALL_10_EVENTS"
            else [(sid, ev) for sid in expected_frames if (sid, ev) in a_ev and (sid, ev) in b_ev]
        )
        st_a = [a_ev[k]["status"] for k in pairs]
        st_b = [b_ev[k]["status"] for k in pairs]
        dists = []
        for k in pairs:
            ra, rb = a_ev[k], b_ev[k]
            if ra["status"] in ("visible", "between_frames") and rb["status"] in ("visible", "between_frames"):
                dists.append(_interval_distance(ra["frame_lo"], ra["frame_hi"], rb["frame_lo"], rb["frame_hi"]))
        iaa_rows.append(
            {
                "scope": ev,
                "n_both_labelled": len(pairs),
                "status_exact_agreement": float(np.mean([x == y for x, y in zip(st_a, st_b)])) if pairs else "",
                "status_cohen_kappa": _cohen_kappa(st_a, st_b) if pairs else "",
                "n_both_framed": len(dists),
                "within_0f": float(np.mean([d == 0 for d in dists])) if dists else "",
                "within_1f": float(np.mean([d <= 1 for d in dists])) if dists else "",
                "within_2f": float(np.mean([d <= 2 for d in dists])) if dists else "",
                "median_interval_diff_frames": float(np.median(dists)) if dists else "",
            }
        )

    for sid in expected_frames:
        for ev in EVENTS_10:
            key = (sid, ev)
            ra, rb = a_ev.get(key), b_ev.get(key)
            if ra and rb:
                dist = (
                    _interval_distance(ra["frame_lo"], ra["frame_hi"], rb["frame_lo"], rb["frame_hi"])
                    if ra["status"] in ("visible", "between_frames") and rb["status"] in ("visible", "between_frames")
                    else None
                )
                if ra["status"] != rb["status"] or (dist is not None and dist > 0):
                    disagreements.append(
                        {
                            "kind": "event",
                            "swing_id": sid,
                            "clip_id": clip_by_swing[sid],
                            "event": ev,
                            "a_status": ra["status"],
                            "a_range": f"[{ra['frame_lo']},{ra['frame_hi']}]" if ra["frame_lo"] is not None else "",
                            "b_status": rb["status"],
                            "b_range": f"[{rb['frame_lo']},{rb['frame_hi']}]" if rb["frame_lo"] is not None else "",
                            "interval_diff_frames": dist if dist is not None else "",
                        }
                    )

    p7_pairs = [sid for sid in expected_frames if sid in a_p7 and sid in b_p7]
    p7_a_st = [a_p7[s]["gt_p7_status"] for s in p7_pairs]
    p7_b_st = [b_p7[s]["gt_p7_status"] for s in p7_pairs]
    p7_dists = [
        _interval_distance(a_p7[s]["bracket_lo"], a_p7[s]["bracket_hi"], b_p7[s]["bracket_lo"], b_p7[s]["bracket_hi"])
        for s in p7_pairs
        if a_p7[s]["bracket_lo"] is not None and b_p7[s]["bracket_lo"] is not None
    ]
    iaa_rows.append(
        {
            "scope": "T6_P7_GT_STATUS",
            "n_both_labelled": len(p7_pairs),
            "status_exact_agreement": float(np.mean([x == y for x, y in zip(p7_a_st, p7_b_st)])) if p7_pairs else "",
            "status_cohen_kappa": _cohen_kappa(p7_a_st, p7_b_st) if p7_pairs else "",
            "n_both_framed": len(p7_dists) if p7_dists else "",
            "within_0f": float(np.mean([d == 0 for d in p7_dists])) if p7_dists else "",
            "within_1f": float(np.mean([d <= 1 for d in p7_dists])) if p7_dists else "",
            "within_2f": float(np.mean([d <= 2 for d in p7_dists])) if p7_dists else "",
            "median_interval_diff_frames": float(np.median(p7_dists)) if p7_dists else "",
        }
    )
    for sid in p7_pairs:
        ra, rb = a_p7[sid], b_p7[sid]
        status_diff = ra["gt_p7_status"] != rb["gt_p7_status"]
        presence_diff = (ra["bracket_lo"] is None) != (rb["bracket_lo"] is None)
        bounds_diff = (
            ra["bracket_lo"] is not None
            and rb["bracket_lo"] is not None
            and (ra["bracket_lo"] != rb["bracket_lo"] or ra["bracket_hi"] != rb["bracket_hi"])
        )
        if status_diff or presence_diff or bounds_diff:
            p7_dist = (
                _interval_distance(ra["bracket_lo"], ra["bracket_hi"], rb["bracket_lo"], rb["bracket_hi"])
                if (ra["bracket_lo"] is not None and rb["bracket_lo"] is not None)
                else ""
            )
            disagreements.append(
                {
                    "kind": "p7_t6",
                    "swing_id": sid,
                    "clip_id": clip_by_swing[sid],
                    "event": "p7_t6",
                    "a_status": ra["gt_p7_status"],
                    "a_range": f"[{ra['bracket_lo']},{ra['bracket_hi']}]" if ra["bracket_lo"] is not None else "",
                    "b_status": rb["gt_p7_status"],
                    "b_range": f"[{rb['bracket_lo']},{rb['bracket_hi']}]" if rb["bracket_lo"] is not None else "",
                    "interval_diff_frames": p7_dist,
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    iaa_csv = out_dir / "annotations" / "iaa_summary.csv"
    dis_csv = out_dir / "annotations" / "disagreements.csv"
    write_csv(iaa_csv, iaa_rows)
    write_csv(
        dis_csv,
        disagreements,
        fields=["kind", "swing_id", "clip_id", "event", "a_status", "a_range", "b_status", "b_range", "interval_diff_frames"],
    )

    # Freeze events_gt.csv & p7_gt.csv
    adj_ev = (
        _validate_event_rows(read_csv(adjudicated_events_csv), expected_frames, "adjudicated_events")
        if adjudicated_events_csv and adjudicated_events_csv.is_file()
        else {}
    )
    adj_p7 = (
        _validate_p7_rows(read_csv(adjudicated_p7_csv), expected_frames, "adjudicated_p7")
        if adjudicated_p7_csv and adjudicated_p7_csv.is_file()
        else {}
    )

    frozen_events: list[dict] = []
    for sid in expected_frames:
        pts = pts_by_swing[sid]
        for ev in EVENTS_10:
            key = (sid, ev)
            chosen = None
            adjudicated_flag = "false"
            annotator_id = ""
            if key in adj_ev:
                chosen = adj_ev[key]
                adjudicated_flag = "true"
                annotator_id = chosen.get("annotator_id") or "adjudicated"
            elif key in a_ev and key in b_ev:
                ra, rb = a_ev[key], b_ev[key]
                if ra["status"] == rb["status"]:
                    if ra["status"] in ("absent", "unobservable"):
                        chosen = ra
                        annotator_id = "A+B_agreed"
                    elif _interval_distance(ra["frame_lo"], ra["frame_hi"], rb["frame_lo"], rb["frame_hi"]) == 0:
                        chosen = {
                            **ra,
                            "frame_lo": min(ra["frame_lo"], rb["frame_lo"]),
                            "frame_hi": max(ra["frame_hi"], rb["frame_hi"]),
                        }
                        annotator_id = "A+B_agreed"
            elif allow_single_annotator and (key in a_ev or key in b_ev):
                chosen = a_ev.get(key) or b_ev.get(key)
                annotator_id = chosen.get("annotator_id") or "single_annotator"

            if chosen is not None:
                lo, hi = chosen["frame_lo"], chosen["frame_hi"]
                frozen_events.append(
                    {
                        "swing_id": sid,
                        "event": ev,
                        "annotator_id": annotator_id,
                        "status": chosen["status"],
                        "frame_lo": "" if lo is None else lo,
                        "frame_hi": "" if hi is None else hi,
                        "time_lo_ms": "" if lo is None else pts[lo],
                        "time_hi_ms": "" if hi is None else pts[hi],
                        "adjudicated": adjudicated_flag,
                        "uncertainty_reason": chosen.get("uncertainty_reason", ""),
                    }
                )

    frozen_p7: list[dict] = []
    for sid in expected_frames:
        pts = pts_by_swing[sid]
        chosen = None
        adjudicated_flag = "false"
        annotator_id = ""
        if sid in adj_p7:
            chosen = adj_p7[sid]
            adjudicated_flag = "true"
            annotator_id = chosen.get("annotator_id") or "adjudicated"
        elif (
            sid in a_p7
            and sid in b_p7
            and a_p7[sid]["gt_p7_status"] == b_p7[sid]["gt_p7_status"]
            and a_p7[sid]["bracket_lo"] == b_p7[sid]["bracket_lo"]
            and a_p7[sid]["bracket_hi"] == b_p7[sid]["bracket_hi"]
        ):
            chosen = dict(a_p7[sid])
            annotator_id = "A+B_agreed"
        elif allow_single_annotator and (sid in a_p7 or sid in b_p7):
            chosen = a_p7.get(sid) or b_p7.get(sid)
            annotator_id = chosen.get("annotator_id") or "single_annotator"

        if chosen is not None:
            lo, hi = chosen["bracket_lo"], chosen["bracket_hi"]
            frozen_p7.append(
                {
                    "swing_id": sid,
                    "annotator_id": annotator_id,
                    "gt_p7_status": chosen["gt_p7_status"],
                    "bracket_lo": "" if lo is None else lo,
                    "bracket_hi": "" if hi is None else hi,
                    "time_lo_ms": "" if lo is None else pts[lo],
                    "time_hi_ms": "" if hi is None else pts[hi],
                    "ball_visible_at_p1": chosen.get("ball_visible_at_p1", ""),
                    "adjudicated": adjudicated_flag,
                    "notes": chosen.get("notes", ""),
                }
            )

    events_gt_csv = out_dir / "events_gt.csv"
    p7_gt_csv = out_dir / "p7_gt.csv"
    write_csv(
        events_gt_csv,
        frozen_events,
        fields=["swing_id", "event", "annotator_id", "status", "frame_lo", "frame_hi", "time_lo_ms", "time_hi_ms", "adjudicated", "uncertainty_reason"],
    )
    write_csv(
        p7_gt_csv,
        frozen_p7,
        fields=["swing_id", "annotator_id", "gt_p7_status", "bracket_lo", "bracket_hi", "time_lo_ms", "time_hi_ms", "ball_visible_at_p1", "adjudicated", "notes"],
    )
    return {"iaa": iaa_csv, "disagreements": dis_csv, "events_gt": events_gt_csv, "p7_gt": p7_gt_csv}


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute IAA and adjudicate blind P1-P10 & T6 annotations")
    base = ROOT / "benchmarks" / "paper_v1"
    parser.add_argument("--manifest", type=Path, default=base / "manifest.csv")
    parser.add_argument("--ann-a-events", type=Path, default=base / "annotations" / "annotator_A_events.csv")
    parser.add_argument("--ann-b-events", type=Path, default=base / "annotations" / "annotator_B_events.csv")
    parser.add_argument("--ann-a-p7", type=Path, default=base / "annotations" / "annotator_A_p7.csv")
    parser.add_argument("--ann-b-p7", type=Path, default=base / "annotations" / "annotator_B_p7.csv")
    parser.add_argument("--adjudicated-events", type=Path, default=None)
    parser.add_argument("--adjudicated-p7", type=Path, default=None)
    parser.add_argument("--allow-single-annotator", action="store_true")
    parser.add_argument("--out", type=Path, default=base)
    args = parser.parse_args()

    res = run_adjudication(
        manifest_csv=args.manifest,
        ann_a_events=args.ann_a_events,
        ann_b_events=args.ann_b_events,
        ann_a_p7=args.ann_a_p7,
        ann_b_p7=args.ann_b_p7,
        out_dir=args.out,
        adjudicated_events_csv=args.adjudicated_events,
        adjudicated_p7_csv=args.adjudicated_p7,
        allow_single_annotator=args.allow_single_annotator,
    )
    print(f"IAA summary: {res['iaa']}")
    print(f"Disagreements: {res['disagreements']}")
    print(f"Frozen events GT: {res['events_gt']}")
    print(f"Frozen P7 GT: {res['p7_gt']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
