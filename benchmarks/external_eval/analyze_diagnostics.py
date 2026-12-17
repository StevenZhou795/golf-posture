"""Compute common-success subset comparisons and failure-overlap diagnostics from frozen GolfDB tables."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .prepare import EVENTS, ROOT, read_csv, write_csv
from .report_p0 import DYNAMIC_EVENTS, PROTOCOLS, _load_event_rows, _paired_ci_for, _summarize_subset

WORKFLOW_ORDER = ("rtmw", "golfpose", "blazepose", "yolo")
EVENT_LIST = tuple(EVENTS)
SUBSET_DEFS = (
    ("full_planned", "All planned swings (n=350)", WORKFLOW_ORDER),
    ("common_3_strong", "Common completed: rtmw ∩ golfpose ∩ blazepose", ("rtmw", "golfpose", "blazepose")),
    ("common_4_all", "Common completed: all 4 workflows", WORKFLOW_ORDER),
    ("pair_rtmw_golfpose", "Pairwise completed: rtmw ∩ golfpose", ("rtmw", "golfpose")),
    ("pair_rtmw_blazepose", "Pairwise completed: rtmw ∩ blazepose", ("rtmw", "blazepose")),
    ("pair_rtmw_yolo", "Pairwise completed: rtmw ∩ yolo", ("rtmw", "yolo")),
)


def run_common_subset_diagnostics(golfdb_tables: Path) -> dict[str, Path]:
    event_rows = _load_event_rows(golfdb_tables)
    runs_rows = read_csv(golfdb_tables / "runs.csv")
    manifest = read_csv(golfdb_tables / "manifest.frozen.csv")

    all_swings = [r["swing_id"] for r in manifest]
    group_by_swing = {r["swing_id"]: r["source_group"] for r in manifest}

    completed_by_wf: dict[str, set[str]] = defaultdict(set)
    for r in runs_rows:
        if r.get("semantic_status") == "completed":
            completed_by_wf[r["workflow_id"]].add(r["swing_id"])

    subset_swings: dict[str, set[str]] = {
        "full_planned": set(all_swings),
        "common_3_strong": completed_by_wf["rtmw"] & completed_by_wf["golfpose"] & completed_by_wf["blazepose"],
        "common_4_all": (
            completed_by_wf["rtmw"]
            & completed_by_wf["golfpose"]
            & completed_by_wf["blazepose"]
            & completed_by_wf["yolo"]
        ),
        "pair_rtmw_golfpose": completed_by_wf["rtmw"] & completed_by_wf["golfpose"],
        "pair_rtmw_blazepose": completed_by_wf["rtmw"] & completed_by_wf["blazepose"],
        "pair_rtmw_yolo": completed_by_wf["rtmw"] & completed_by_wf["yolo"],
    }

    subset_rows: list[dict] = []
    ci_rows: list[dict] = []

    for sub_id, sub_label, wf_tuple in SUBSET_DEFS:
        sids = subset_swings[sub_id]
        n_groups = len({group_by_swing[s] for s in sids})
        for ev_set_name, ev_tuple in (("all_6_events", EVENT_LIST), ("dynamic_5_events", DYNAMIC_EVENTS)):
            filtered = [r for r in event_rows if r["swing_id"] in sids and r["event"] in ev_tuple]
            for wf in wf_tuple:
                wf_rows = [r for r in filtered if r["workflow_id"] == wf]
                s1 = _summarize_subset(wf_rows, 1, ev_tuple)
                s2 = _summarize_subset(wf_rows, 2, ev_tuple)
                soff = _summarize_subset(wf_rows, "official", ev_tuple)
                subset_rows.append(
                    {
                        "subset_id": sub_id,
                        "subset_label": sub_label,
                        "event_set": ev_set_name,
                        "workflow_id": wf,
                        "n_swings": s2["n_swings"],
                        "n_groups": n_groups,
                        "pce1": s1["macro"],
                        "pce2": s2["macro"],
                        "official_pce": soff["macro"],
                        "coverage": s2["coverage"],
                        "median_error": s2["median_error"],
                        "p90_error": s2["p90_error"],
                        "valid_sequence_rate_pce2": s2["valid_sequence_rate"],
                    }
                )

            # Pairwise descriptive CIs inside each subset
            for wf, base in (
                ("rtmw", "golfpose"),
                ("rtmw", "blazepose"),
                ("rtmw", "yolo"),
                ("golfpose", "blazepose"),
            ):
                if wf in wf_tuple and base in wf_tuple:
                    for proto_name, thresh in (("fixed_2", 2), ("golfdb_six_official_tolerance", "official")):
                        ci = _paired_ci_for(filtered, wf, base, thresh)
                        ci_rows.append(
                            {
                                "subset_id": sub_id,
                                "subset_label": sub_label,
                                "event_set": ev_set_name,
                                "protocol": proto_name,
                                **ci,
                            }
                        )

    # Per-stage comparison on pair_rtmw_golfpose (isolates localization from completion gap)
    rg_sids = subset_swings["pair_rtmw_golfpose"]
    rg_groups = len({group_by_swing[s] for s in rg_sids})
    t3_common_rows: list[dict] = []
    for ev in EVENT_LIST:
        ev_sub = [r for r in event_rows if r["swing_id"] in rg_sids and r["event"] == ev]
        ci2 = _paired_ci_for(ev_sub, "rtmw", "golfpose", 2)
        cioff = _paired_ci_for(ev_sub, "rtmw", "golfpose", "official")
        for wf in ("rtmw", "golfpose"):
            wf_sub = [r for r in ev_sub if r["workflow_id"] == wf]
            s1 = _summarize_subset(wf_sub, 1, (ev,))
            s2 = _summarize_subset(wf_sub, 2, (ev,))
            soff = _summarize_subset(wf_sub, "official", (ev,))
            t3_common_rows.append(
                {
                    "subset_id": "pair_rtmw_golfpose",
                    "event": ev,
                    "workflow_id": wf,
                    "n_swings": s2["n_swings"],
                    "n_groups": rg_groups,
                    "pce1": s1["macro"],
                    "pce2": s2["macro"],
                    "official_pce": soff["macro"],
                    "median_error": s2["median_error"],
                    "p90_error": s2["p90_error"],
                    "delta_pce2_rtmw_minus_golfpose": ci2["delta_pce"] if wf == "rtmw" else -ci2["delta_pce"],
                    "ci95_low_pce2": ci2["ci95_low"] if wf == "rtmw" else -ci2["ci95_high"],
                    "ci95_high_pce2": ci2["ci95_high"] if wf == "rtmw" else -ci2["ci95_low"],
                    "delta_official_rtmw_minus_golfpose": cioff["delta_pce"] if wf == "rtmw" else -cioff["delta_pce"],
                }
            )

    # Exact completion-pattern overlap across the 4 workflows
    pattern_counts: Counter[tuple[bool, bool, bool, bool]] = Counter()
    for sid in all_swings:
        pattern_counts[tuple(sid in completed_by_wf[wf] for wf in WORKFLOW_ORDER)] += 1

    overlap_rows: list[dict] = []
    for pat, cnt in sorted(pattern_counts.items(), key=lambda x: (-x[1], x[0])):
        completed_list = [wf for wf, ok in zip(WORKFLOW_ORDER, pat) if ok]
        failed_list = [wf for wf, ok in zip(WORKFLOW_ORDER, pat) if not ok]
        overlap_rows.append(
            {
                "rtmw_completed": pat[0],
                "golfpose_completed": pat[1],
                "blazepose_completed": pat[2],
                "yolo_completed": pat[3],
                "completed_workflows": ",".join(completed_list) if completed_list else "none",
                "failed_workflows": ",".join(failed_list) if failed_list else "none",
                "n_swings": cnt,
                "pct_of_planned": cnt / len(all_swings),
            }
        )

    out_paths = {
        "subsets": golfdb_tables / "T2_common_success_subsets.csv",
        "subsets_ci": golfdb_tables / "T2_common_success_ci.csv",
        "t3_common": golfdb_tables / "T3_common_rtmw_golfpose_per_stage.csv",
        "overlap": golfdb_tables / "failure_overlap_summary.csv",
    }
    write_csv(out_paths["subsets"], subset_rows)
    write_csv(out_paths["subsets_ci"], ci_rows)
    write_csv(out_paths["t3_common"], t3_common_rows)
    write_csv(out_paths["overlap"], overlap_rows)
    return out_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute GolfDB common-success subset diagnostics")
    parser.add_argument(
        "--golfdb-tables",
        type=Path,
        default=ROOT / "runs" / "external_eval" / "golfdb_split1_v2_tables",
    )
    args = parser.parse_args()
    out = run_common_subset_diagnostics(args.golfdb_tables)
    for k, p in out.items():
        print(f"{k}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
