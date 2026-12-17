from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from benchmarks.external_eval.prepare import read_csv, write_csv
from benchmarks.paper_v1 import EVENTS_10
from benchmarks.paper_v1.adjudicate import run_adjudication
from benchmarks.paper_v1.blind_annotator_web import BlindAnnotationStore
from benchmarks.paper_v1.evaluate_p1_p10_t6 import evaluate_p1_p10_t6
from benchmarks.paper_v1.prepare_local import prepare_local_dataset


def _make_dummy_video(path: Path, n_frames: int = 30, w: int = 64, h: int = 64) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (w, h))
    for i in range(n_frames):
        frame = np.full((h, w, 3), i % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def _write_ts(path: Path, n_frames: int = 30, step_ms: float = 33.333) -> None:
    rows = [{"frame_index": i, "timestamp_ms": i * step_ms} for i in range(n_frames)]
    write_csv(path, rows)


class PaperV1Tests(unittest.TestCase):
    def test_dedup_and_negative_pts_shift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pro = root / "pro_refs"
            usr = root / "user_swings"
            out = root / "paper_v1"
            _make_dummy_video(pro / "001.mp4", n_frames=12)
            # Exact byte-identical copy of 001.mp4
            (pro / "006.mp4").write_bytes((pro / "001.mp4").read_bytes())
            _make_dummy_video(usr / "u01.mp4", n_frames=10)

            # Simulate OpenCV negative priming delay on first video
            class FakeCap:
                def __init__(self, path: str, backend: int = 0) -> None:
                    self.idx = -1
                    self.raw = [-33.333 + i * 33.333 for i in range(10)]

                def isOpened(self) -> bool:
                    return True

                def read(self) -> tuple[bool, np.ndarray | None]:
                    self.idx += 1
                    if self.idx < len(self.raw):
                        return True, np.zeros((64, 64, 3), dtype=np.uint8)
                    return False, None

                def get(self, prop: int) -> float:
                    if prop == cv2.CAP_PROP_POS_MSEC:
                        return self.raw[self.idx]
                    if prop == cv2.CAP_PROP_FRAME_WIDTH:
                        return 64.0
                    if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                        return 64.0
                    if prop == cv2.CAP_PROP_FPS:
                        return 30.0
                    return 0.0

                def release(self) -> None:
                    pass

            with mock.patch("benchmarks.paper_v1.prepare_local.shutil.which", return_value=None), mock.patch(
                "benchmarks.paper_v1.prepare_local.cv2.VideoCapture", side_effect=lambda p, b=0: FakeCap(p, b)
            ):
                res = prepare_local_dataset(pro, usr, out)

            manifest = read_csv(res["manifest"])
            dedup = read_csv(res["dedup_groups"])
            self.assertEqual(len(dedup), 3)
            self.assertEqual(len(manifest), 2)
            self.assertTrue(all("negative_first_pts_shifted" in r["timestamp_anomaly"] for r in manifest))
            ts0 = read_csv(manifest[0]["timestamp_path"])
            self.assertAlmostEqual(float(ts0[0]["timestamp_ms"]), 0.0, places=5)
            self.assertAlmostEqual(float(ts0[1]["timestamp_ms"]), 33.333, places=3)

    def test_adjudicate_iaa_and_disagreements(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ts_path = base / "ts.csv"
            _write_ts(ts_path, n_frames=45)
            man = base / "manifest.csv"
            write_csv(
                man,
                [
                    {
                        "swing_id": "s1",
                        "clip_id": "c1",
                        "expected_frames": 45,
                        "timestamp_path": str(ts_path),
                    }
                ],
            )
            a_ev, b_ev = [], []
            for idx, ev in enumerate(EVENTS_10):
                f_a = 2 + idx * 4
                # Disagree on p4 by 3 frames (>1f) while staying strictly < p5 (18)
                f_b = f_a + 3 if ev == "p4" else f_a
                a_ev.append({"swing_id": "s1", "clip_id": "c1", "event": ev, "annotator_id": "A", "status": "visible", "frame_lo": f_a, "frame_hi": f_a})
                b_ev.append({"swing_id": "s1", "clip_id": "c1", "event": ev, "annotator_id": "B", "status": "visible", "frame_lo": f_b, "frame_hi": f_b})
            a_ev_p, b_ev_p = base / "a_ev.csv", base / "b_ev.csv"
            write_csv(a_ev_p, a_ev)
            write_csv(b_ev_p, b_ev)

            a_p7_p, b_p7_p = base / "a_p7.csv", base / "b_p7.csv"
            write_csv(a_p7_p, [{"swing_id": "s1", "clip_id": "c1", "annotator_id": "A", "gt_p7_status": "between_frames", "bracket_lo": 26, "bracket_hi": 27}])
            write_csv(b_p7_p, [{"swing_id": "s1", "clip_id": "c1", "annotator_id": "B", "gt_p7_status": "captured_candidate", "bracket_lo": "", "bracket_hi": ""}])

            adj_ev_p = base / "adj_ev.csv"
            write_csv(adj_ev_p, [{"swing_id": "s1", "clip_id": "c1", "event": "p4", "annotator_id": "adj", "status": "visible", "frame_lo": 15, "frame_hi": 15}])
            adj_p7_p = base / "adj_p7.csv"
            write_csv(adj_p7_p, [{"swing_id": "s1", "clip_id": "c1", "annotator_id": "adj", "gt_p7_status": "between_frames", "bracket_lo": 26, "bracket_hi": 27}])

            res = run_adjudication(man, a_ev_p, b_ev_p, a_p7_p, b_p7_p, base / "out", adj_ev_p, adj_p7_p)
            dis = read_csv(res["disagreements"])
            self.assertEqual(len(dis), 2)
            self.assertEqual({d["event"] for d in dis}, {"p4", "p7_t6"})

            ev_gt = read_csv(res["events_gt"])
            self.assertEqual(len(ev_gt), 10)
            p4_row = next(r for r in ev_gt if r["event"] == "p4")
            self.assertEqual(p4_row["adjudicated"], "true")
            self.assertEqual(p4_row["frame_lo"], "15")
            self.assertAlmostEqual(float(p4_row["time_lo_ms"]), 15 * 33.333, places=2)

    def test_evaluate_p1_p10_and_t6_blazepose_na_and_zero_denom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ts1, ts2 = base / "ts1.csv", base / "ts2.csv"
            _write_ts(ts1, n_frames=40, step_ms=30.0)
            _write_ts(ts2, n_frames=40, step_ms=30.0)

            man = base / "manifest.csv"
            write_csv(
                man,
                [
                    {"swing_id": "s1", "source_group": "g1", "golfer_id": "p1", "split": "independent_test", "complete_swing": "true", "timestamp_path": str(ts1)},
                    {"swing_id": "s2", "source_group": "g2", "golfer_id": "p2", "split": "independent_test", "complete_swing": "false", "timestamp_path": str(ts2)},
                ],
            )
            ev_gt = []
            for idx, ev in enumerate(EVENTS_10):
                f = 3 + idx * 3
                ev_gt.append({"swing_id": "s1", "event": ev, "status": "visible", "frame_lo": f, "frame_hi": f, "time_lo_ms": f * 30.0, "time_hi_ms": f * 30.0})
                if idx < 4:
                    ev_gt.append({"swing_id": "s2", "event": ev, "status": "visible", "frame_lo": f, "frame_hi": f, "time_lo_ms": f * 30.0, "time_hi_ms": f * 30.0})
            ev_gt_p = base / "events_gt.csv"
            write_csv(ev_gt_p, ev_gt)

            p7_gt_p = base / "p7_gt.csv"
            write_csv(
                p7_gt_p,
                [
                    {"swing_id": "s1", "gt_p7_status": "between_frames", "bracket_lo": 21, "bracket_hi": 22},
                    {"swing_id": "s2", "gt_p7_status": "absent", "bracket_lo": "", "bracket_hi": ""},
                ],
            )

            # Build synthetic workflow outputs:
            # rtmw: s1 perfect 10 events + bracket [21, 22] (scoring_eligible=False); s2 rejected (cli_failure)
            # golfpose: s1 confirmed wrongly (scoring_eligible=True, observed_contact_candidate) -> 100% unsupported confirmation
            # yolo: both failed -> 0% PCE, 0 confirmed (tests zero-denominator -> NA)
            # blazepose: s1 completed (no T6) -> NA (unsupported)
            runs = []
            for wf in ("rtmw", "golfpose", "blazepose", "yolo"):
                for sid in ("s1", "s2"):
                    art = base / "artifacts" / wf / sid
                    art.mkdir(parents=True, exist_ok=True)
                    status = "cli_failure"
                    if wf in ("rtmw", "golfpose", "blazepose") and sid == "s1":
                        status = "completed"
                        pos = {ev: 3 + idx * 3 for idx, ev in enumerate(EVENTS_10)}
                        if wf == "blazepose":
                            (art / "identified_frames.json").write_text(json.dumps({"positions": pos}), encoding="utf-8")
                        elif wf == "rtmw":
                            (art / "identified_frames.json").write_text(
                                json.dumps(
                                    {
                                        "positions": pos,
                                        "impact_assessment": {"status": "bracketed_between_frames", "scoring_eligible": False, "contact_between": [21, 22]},
                                        "impact_contact": {"contact_captured": False, "contact_status": "bracketed_between_frames", "contact_between": [21, 22]},
                                    }
                                ),
                                encoding="utf-8",
                            )
                        elif wf == "golfpose":
                            (art / "identified_frames.json").write_text(
                                json.dumps(
                                    {
                                        "positions": pos,
                                        "impact_assessment": {"status": "observed_contact_candidate", "scoring_eligible": True, "contact_between": [21, 22]},
                                        "impact_contact": {"contact_captured": True, "contact_status": "observed_contact_candidate"},
                                    }
                                ),
                                encoding="utf-8",
                            )
                    runs.append({"run_id": f"{wf}_{sid}", "workflow_id": wf, "config_id": "c1", "swing_id": sid, "repeat": 1, "semantic_status": status, "output_path": str(art)})

            runs_p = base / "runs.csv"
            write_csv(runs_p, runs)
            paths = evaluate_p1_p10_t6(man, ev_gt_p, p7_gt_p, runs_p, base / "tables")

            t2 = {(r["workflow_id"], r["event_set"], r["protocol"]): r for r in read_csv(paths["T2"])}
            # YOLO failed -> 0% macro PCE (kept in denominator)
            self.assertEqual(float(t2[("yolo", "all_10_events", "fixed_2")]["macro"]), 0.0)
            # RTMW s1 matched P7 eligibility (False == not captured_candidate) -> qualified_assessment_rate == 1.0
            self.assertEqual(float(t2[("rtmw", "all_10_events", "fixed_2")]["qualified_assessment_rate"]), 1.0)
            # GolfPose wrongly confirmed s1 -> qualified_assessment_rate == 0.0
            self.assertEqual(float(t2[("golfpose", "all_10_events", "fixed_2")]["qualified_assessment_rate"]), 0.0)

            t6 = {r["workflow_id"]: r for r in read_csv(paths["T6"])}
            self.assertEqual(t6["blazepose"]["unsupported_confirmation_rate"], "NA (unsupported)")
            self.assertEqual(t6["yolo"]["unsupported_confirmation_rate"], "NA")
            self.assertEqual(float(t6["golfpose"]["unsupported_confirmation_rate"]), 1.0)
            self.assertEqual(float(t6["rtmw"]["interval_coverage"]), 1.0)
            self.assertAlmostEqual(float(t6["rtmw"]["median_interval_width_ms"]), 30.0, places=3)

    def test_t6_confirmation_coverage_bounded_with_unobservable_false_confirm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ts1, ts2 = base / "ts1.csv", base / "ts2.csv"
            _write_ts(ts1, n_frames=40, step_ms=30.0)
            _write_ts(ts2, n_frames=40, step_ms=30.0)
            man = base / "manifest.csv"
            write_csv(
                man,
                [
                    {"swing_id": "s1", "source_group": "g1", "golfer_id": "p1", "split": "independent_test", "complete_swing": "true", "timestamp_path": str(ts1)},
                    {"swing_id": "s2", "source_group": "g2", "golfer_id": "p2", "split": "independent_test", "complete_swing": "true", "timestamp_path": str(ts2)},
                ],
            )
            ev_gt = []
            for idx, ev in enumerate(EVENTS_10):
                f = 3 + idx * 3
                ev_gt.append({"swing_id": "s1", "event": ev, "status": "visible", "frame_lo": f, "frame_hi": f, "time_lo_ms": f * 30.0, "time_hi_ms": f * 30.0})
                ev_gt.append({"swing_id": "s2", "event": ev, "status": "visible", "frame_lo": f, "frame_hi": f, "time_lo_ms": f * 30.0, "time_hi_ms": f * 30.0})
            ev_gt_p = base / "events_gt.csv"
            write_csv(ev_gt_p, ev_gt)

            p7_gt_p = base / "p7_gt.csv"
            write_csv(
                p7_gt_p,
                [
                    {"swing_id": "s1", "gt_p7_status": "captured_candidate", "bracket_lo": 21, "bracket_hi": 21},
                    {"swing_id": "s2", "gt_p7_status": "unobservable", "bracket_lo": "", "bracket_hi": ""},
                ],
            )
            runs = []
            pos = {ev: 3 + idx * 3 for idx, ev in enumerate(EVENTS_10)}
            for sid in ("s1", "s2"):
                art = base / "artifacts" / "rtmw" / sid
                art.mkdir(parents=True, exist_ok=True)
                (art / "identified_frames.json").write_text(
                    json.dumps(
                        {
                            "positions": pos,
                            "impact_assessment": {"status": "observed_contact_candidate", "scoring_eligible": True},
                            "impact_contact": {"contact_captured": True, "contact_status": "observed_contact_candidate"},
                        }
                    ),
                    encoding="utf-8",
                )
                runs.append({"run_id": f"rtmw_{sid}", "workflow_id": "rtmw", "config_id": "c1", "swing_id": sid, "repeat": 1, "semantic_status": "completed", "output_path": str(art)})
            runs_p = base / "runs.csv"
            write_csv(runs_p, runs)
            paths = evaluate_p1_p10_t6(man, ev_gt_p, p7_gt_p, runs_p, base / "tables")
            t6 = {r["workflow_id"]: r for r in read_csv(paths["T6"])}["rtmw"]
            self.assertEqual(float(t6["confirmation_coverage"]), 1.0)
            self.assertEqual(float(t6["unsupported_confirmation_rate"]), 0.5)
            self.assertEqual(float(t6["confirmation_precision"]), 0.5)
            self.assertEqual(float(t6["confirmation_recall_on_captured"]), 1.0)
            self.assertEqual(int(t6["unobservable_absent_false_confirmations"]), 1)

    def test_t6_distinguishes_explicit_rejection_from_failure_and_missing_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            man_rows, ev_gt, p7_gt, runs = [], [], [], []
            pos = {ev: 3 + idx * 3 for idx, ev in enumerate(EVENTS_10)}
            for idx, (sid, gt_st, sem_st, write_art) in enumerate(
                [
                    ("s1", "unobservable", "completed", True),
                    ("s2", "absent", "cli_failure", False),
                    ("s3", "unobservable", "completed", False),
                ]
            ):
                ts = base / f"ts_{sid}.csv"
                _write_ts(ts, n_frames=40, step_ms=30.0)
                man_rows.append({"swing_id": sid, "source_group": f"g{idx}", "golfer_id": "p1", "split": "independent_test", "complete_swing": "false", "timestamp_path": str(ts)})
                ev_gt.append({"swing_id": sid, "event": "p1", "status": "visible", "frame_lo": 3, "frame_hi": 3, "time_lo_ms": 90.0, "time_hi_ms": 90.0})
                p7_gt.append({"swing_id": sid, "gt_p7_status": gt_st, "bracket_lo": "", "bracket_hi": ""})
                art = base / "artifacts" / "rtmw" / sid
                art.mkdir(parents=True, exist_ok=True)
                if write_art:
                    (art / "identified_frames.json").write_text(
                        json.dumps(
                            {
                                "positions": pos,
                                "impact_assessment": {"status": "unconfirmed", "scoring_eligible": False},
                                "impact_contact": {"contact_captured": False, "contact_status": "unconfirmed"},
                            }
                        ),
                        encoding="utf-8",
                    )
                runs.append({"run_id": f"rtmw_{sid}", "workflow_id": "rtmw", "config_id": "c1", "swing_id": sid, "repeat": 1, "semantic_status": sem_st, "output_path": str(art)})

            man, ev_gt_p, p7_gt_p, runs_p = base / "man.csv", base / "ev_gt.csv", base / "p7_gt.csv", base / "runs.csv"
            write_csv(man, man_rows)
            write_csv(ev_gt_p, ev_gt)
            write_csv(p7_gt_p, p7_gt)
            write_csv(runs_p, runs)
            paths = evaluate_p1_p10_t6(man, ev_gt_p, p7_gt_p, runs_p, base / "tables")
            t6 = {r["workflow_id"]: r for r in read_csv(paths["T6"])}["rtmw"]
            self.assertAlmostEqual(float(t6["correct_rejection_on_unobservable_absent"]), 1.0 / 3.0, places=6)
            self.assertEqual(int(t6["unobservable_absent_explicit_rejections"]), 1)
            self.assertEqual(int(t6["unobservable_absent_runtime_failures"]), 1)
            self.assertEqual(int(t6["unobservable_absent_missing_artifacts"]), 1)

    def test_adjudicate_p7_flags_disjoint_brackets_and_does_not_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ts_path = base / "ts.csv"
            _write_ts(ts_path, n_frames=45)
            man = base / "manifest.csv"
            write_csv(man, [{"swing_id": "s1", "clip_id": "c1", "expected_frames": 45, "timestamp_path": str(ts_path)}])
            a_ev = [{"swing_id": "s1", "clip_id": "c1", "event": ev, "annotator_id": "A", "status": "visible", "frame_lo": 2 + i * 4, "frame_hi": 2 + i * 4} for i, ev in enumerate(EVENTS_10)]
            b_ev = list(a_ev)
            a_ev_p, b_ev_p = base / "a_ev.csv", base / "b_ev.csv"
            write_csv(a_ev_p, a_ev)
            write_csv(b_ev_p, b_ev)

            a_p7_p, b_p7_p = base / "a_p7.csv", base / "b_p7.csv"
            write_csv(a_p7_p, [{"swing_id": "s1", "clip_id": "c1", "annotator_id": "A", "gt_p7_status": "between_frames", "bracket_lo": 10, "bracket_hi": 11}])
            write_csv(b_p7_p, [{"swing_id": "s1", "clip_id": "c1", "annotator_id": "B", "gt_p7_status": "between_frames", "bracket_lo": 30, "bracket_hi": 31}])

            res = run_adjudication(man, a_ev_p, b_ev_p, a_p7_p, b_p7_p, base / "out_unadj")
            dis = read_csv(res["disagreements"])
            self.assertEqual(len(dis), 1)
            self.assertEqual(dis[0]["kind"], "p7_t6")
            self.assertEqual(dis[0]["interval_diff_frames"], "19")
            self.assertEqual(len(read_csv(res["p7_gt"])), 0)

            adj_p7_p = base / "adj_p7.csv"
            write_csv(adj_p7_p, [{"swing_id": "s1", "clip_id": "c1", "annotator_id": "adj", "gt_p7_status": "between_frames", "bracket_lo": 26, "bracket_hi": 27}])
            res2 = run_adjudication(man, a_ev_p, b_ev_p, a_p7_p, b_p7_p, base / "out_adj", adjudicated_p7_csv=adj_p7_p)
            p7_gt = read_csv(res2["p7_gt"])
            self.assertEqual(len(p7_gt), 1)
            self.assertEqual((p7_gt[0]["bracket_lo"], p7_gt[0]["bracket_hi"], p7_gt[0]["adjudicated"]), ("26", "27", "true"))

    def test_blind_annotator_store_isolation_validation_and_manifest_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ts_path = base / "timestamps" / "c1.csv"
            ts_path.parent.mkdir(parents=True, exist_ok=True)
            _write_ts(ts_path, n_frames=50, step_ms=33.333)
            vid_path = base / "c1.mp4"
            _make_dummy_video(vid_path, n_frames=50)

            write_csv(
                base / "manifest.csv",
                [
                    {
                        "clip_id": "c1",
                        "swing_id": "local_c1",
                        "source_group": "c1",
                        "golfer_id": "unknown",
                        "session_id": "unknown",
                        "original_source_id": "pro_refs",
                        "path": str(vid_path),
                        "sha256": "deadbeef1234",
                        "split": "development_retrospective",
                        "complete_swing": "requires_review",
                        "view": "requires_review",
                        "handedness": "requires_review",
                        "people": "requires_review",
                        "occlusion": "requires_review",
                        "blur": "requires_review",
                        "body_height_px": "",
                        "impact_observability": "requires_review",
                        "development_exposure": "dev_reviewed",
                        "data_available": "true",
                        "timestamp_path": str(ts_path),
                        "expected_frames": "50",
                        "width": "64",
                        "height": "64",
                        "fps_nominal": "30.0",
                        "timestamp_anomaly": "none",
                        "duplicate_count": "1",
                        "notes": "",
                    }
                ],
            )
            ann_dir = base / "annotations"
            ann_dir.mkdir(parents=True, exist_ok=True)
            for ann in ("A", "B"):
                write_csv(
                    ann_dir / f"annotator_{ann}_events.csv",
                    [
                        {
                            "swing_id": "local_c1",
                            "clip_id": "c1",
                            "event": ev,
                            "annotator_id": f"annotator_{ann}",
                            "status": "",
                            "frame_lo": "",
                            "frame_hi": "",
                            "uncertainty_reason": "",
                            "notes": "",
                        }
                        for ev in EVENTS_10
                    ],
                )
                write_csv(
                    ann_dir / f"annotator_{ann}_p7.csv",
                    [
                        {
                            "swing_id": "local_c1",
                            "clip_id": "c1",
                            "annotator_id": f"annotator_{ann}",
                            "gt_p7_status": "",
                            "bracket_lo": "",
                            "bracket_hi": "",
                            "ball_visible_at_p1": "",
                            "notes": "",
                        }
                    ],
                )

            store = BlindAnnotationStore(base)
            # 1. Valid A save & strict isolation from B
            valid_events = [
                {"event": ev, "status": "visible", "frame_lo": str(2 + i * 4), "frame_hi": str(2 + i * 4), "notes": ""}
                for i, ev in enumerate(EVENTS_10)
            ]
            res = store.save_annotations(
                "A",
                "c1",
                valid_events,
                {"gt_p7_status": "captured_candidate", "bracket_lo": "26", "bracket_hi": "26", "ball_visible_at_p1": "true"},
            )
            self.assertTrue(res["ok"])
            b_data = store.get_clip_data("B", "c1")
            self.assertTrue(all(r["status"] == "" for r in b_data["events"]))

            # 2. Non-monotonic rejection leaves A CSV unchanged
            bad_events = list(valid_events)
            bad_events[1] = {"event": "p2", "status": "visible", "frame_lo": "1", "frame_hi": "1", "notes": ""}
            with self.assertRaises(ValueError):
                store.save_annotations("A", "c1", bad_events, {"gt_p7_status": "captured_candidate", "bracket_lo": "26", "bracket_hi": "26"})
            a_after = store.get_clip_data("A", "c1")
            self.assertEqual(a_after["events"][1]["frame_lo"], "6")

            # 3. Manifest edit preserves read-only sha256 & blocks overwriting dev_reviewed
            with self.assertRaises(ValueError):
                store.save_manifest("A", "c1", {"development_exposure": "unreviewed"})
            store.save_manifest("A", "c1", {"sha256": "hacked", "view": "face_on", "complete_swing": "true"})
            m_row = store.get_clip_data("A", "c1")["manifest"]
            self.assertEqual(m_row["sha256"], "deadbeef1234")
            self.assertEqual(m_row["view"], "face_on")

            # 4. B cannot edit manifest; lock_annotator blocks other annotator
            with self.assertRaises(PermissionError):
                store.save_manifest("B", "c1", {"view": "oblique"})
            locked = BlindAnnotationStore(base, lock_annotator="B")
            with self.assertRaises(PermissionError):
                locked.list_clips("A")


if __name__ == "__main__":
    unittest.main()
