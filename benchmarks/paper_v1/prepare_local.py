"""Deduplicate local full-resolution videos, extract canonical PTS maps, and build blind annotation templates."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from benchmarks.external_eval.prepare import ROOT, read_csv, sha, write_csv
from benchmarks.paper_v1 import EVENTS_10

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
DEV_REVIEWED_CLIPS = {"005", "007", "008", "009", "010", "w01", "w03", "w07", "w09"}

MANIFEST_FIELDS = [
    "clip_id",
    "swing_id",
    "source_group",
    "golfer_id",
    "session_id",
    "original_source_id",
    "path",
    "sha256",
    "split",
    "complete_swing",
    "view",
    "handedness",
    "people",
    "occlusion",
    "blur",
    "body_height_px",
    "impact_observability",
    "development_exposure",
    "data_available",
    "timestamp_path",
    "expected_frames",
    "width",
    "height",
    "fps_nominal",
    "timestamp_anomaly",
    "duplicate_count",
    "notes",
]

EVENT_TEMPLATE_FIELDS = [
    "swing_id",
    "clip_id",
    "event",
    "annotator_id",
    "status",
    "frame_lo",
    "frame_hi",
    "uncertainty_reason",
    "notes",
]

P7_TEMPLATE_FIELDS = [
    "swing_id",
    "clip_id",
    "annotator_id",
    "gt_p7_status",
    "bracket_lo",
    "bracket_hi",
    "ball_visible_at_p1",
    "notes",
]


def extract_canonical_timestamps(video_path: Path, out_csv: Path) -> tuple[int, int, int, float, str]:
    """Decode every frame's presentation timestamp, normalize negative initial priming delay, and write CSV."""
    cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_nominal = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()

    if shutil.which("ffprobe"):
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_frames",
                "-show_entries",
                "frame=best_effort_timestamp_time",
                "-of",
                "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        raw_times = [float(f["best_effort_timestamp_time"]) * 1000.0 for f in json.loads(result.stdout)["frames"]]
        provider = "ffprobe_best_effort_timestamp"
    else:
        cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video with OpenCV: {video_path}")
        raw_times = []
        while cap.read()[0]:
            raw_times.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))
        cap.release()
        provider = f"opencv_{cv2.__version__}_ffmpeg_POS_MSEC"

    if not raw_times:
        raise ValueError(f"Zero frames decoded: {video_path}")
    raw_arr = np.asarray(raw_times, dtype=np.float64)
    if not np.isfinite(raw_arr).all():
        raise ValueError(f"Non-finite PTS in {video_path}")

    flags: list[str] = []
    if raw_arr[0] < 0.0:
        norm_arr = raw_arr - raw_arr[0]
        flags.append("negative_first_pts_shifted")
    else:
        norm_arr = raw_arr.copy()

    diffs = np.diff(norm_arr)
    if norm_arr[0] < 0.0 or (len(diffs) > 0 and np.any(diffs <= 0.0)):
        raise ValueError(f"Non-monotonic or negative normalized PTS in {video_path}: first={norm_arr[:4]}")

    if len(diffs) > 0 and float(np.min(diffs)) > 0.0:
        if float(np.max(diffs)) / float(np.min(diffs)) > 1.15:
            flags.append("vfr_detected")

    anomaly_str = ";".join(flags) if flags else "none"
    rows = []
    for i in range(len(norm_arr)):
        dt_ms = 0.0 if i == 0 else float(diffs[i - 1])
        rows.append(
            {
                "frame_index": i,
                "timestamp_ms": float(norm_arr[i]),
                "raw_timestamp_ms": float(raw_arr[i]),
                "dt_ms": dt_ms,
                "provider": provider,
                "anomaly": anomaly_str,
            }
        )
    write_csv(out_csv, rows)
    return len(norm_arr), width, height, fps_nominal, anomaly_str


def _scan_video_dirs(
    pro_dir: Path,
    user_dir: Path,
    extra_dirs: list[tuple[Path, str]],
) -> list[tuple[Path, str, str]]:
    """Return list of (video_path, source_domain, default_split) in deterministic order."""
    found: list[tuple[Path, str, str]] = []
    for base, domain, split in [(pro_dir, "pro_refs", "development_retrospective"), (user_dir, "user_swings", "development_retrospective")]:
        if base.is_dir():
            for p in sorted(base.iterdir(), key=lambda x: x.name.lower()):
                if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                    found.append((p.resolve(), domain, split))
    for extra_path, extra_split in extra_dirs:
        if extra_path.is_dir():
            for p in sorted(extra_path.rglob("*"), key=lambda x: str(x).lower()):
                if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                    found.append((p.resolve(), extra_path.name, extra_split))
    return found


def prepare_local_dataset(
    pro_dir: Path,
    user_dir: Path,
    out_dir: Path,
    extra_dirs: list[tuple[Path, str]] | None = None,
    seed_labels_path: Path | None = None,
    preserve_manifest: bool = True,
    overwrite_templates: bool = False,
) -> dict[str, Path]:
    """Scan local videos, deduplicate by SHA256, extract timestamps, and write manifest & templates."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_dir = out_dir / "timestamps"
    ann_dir = out_dir / "annotations"
    ts_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    existing_by_sha: dict[str, dict] = {}
    manifest_path = out_dir / "manifest.csv"
    if preserve_manifest and manifest_path.is_file():
        for r in read_csv(manifest_path):
            if r.get("sha256"):
                existing_by_sha[r["sha256"]] = r

    scanned = _scan_video_dirs(pro_dir, user_dir, extra_dirs or [])
    if not scanned:
        raise ValueError("No video files found in pro_refs / user_swings / extra_dirs")

    by_sha: dict[str, list[tuple[Path, str, str]]] = {}
    for p, domain, split in scanned:
        digest = sha(p)
        by_sha.setdefault(digest, []).append((p, domain, split))

    dedup_rows: list[dict] = []
    manifest_rows: list[dict] = []
    used_clip_ids: set[str] = set()

    for digest, group in by_sha.items():
        canon_path, canon_domain, canon_split = group[0]
        clip_id = canon_path.stem
        if clip_id in used_clip_ids:
            clip_id = f"{canon_domain}_{clip_id}"
        used_clip_ids.add(clip_id)
        swing_id = f"local_{clip_id}"

        for p, domain, _ in group:
            dedup_rows.append(
                {
                    "sha256": digest,
                    "canonical_clip_id": clip_id,
                    "canonical_swing_id": swing_id,
                    "file_path": str(p),
                    "source_domain": domain,
                    "is_canonical": str(p == canon_path).lower(),
                    "group_size": len(group),
                }
            )

        ts_csv = (ts_dir / f"{clip_id}.csv").resolve()
        n_frames, width, height, fps_nom, anomaly = extract_canonical_timestamps(canon_path, ts_csv)

        prev = existing_by_sha.get(digest, {})
        default_dev = "dev_reviewed" if clip_id in DEV_REVIEWED_CLIPS else "requires_review"

        manifest_rows.append(
            {
                "clip_id": clip_id,
                "swing_id": prev.get("swing_id") or swing_id,
                "source_group": prev.get("source_group") or clip_id,
                "golfer_id": prev.get("golfer_id") or "unknown",
                "session_id": prev.get("session_id") or "unknown",
                "original_source_id": prev.get("original_source_id") or canon_domain,
                "path": str(canon_path),
                "sha256": digest,
                "split": prev.get("split") or canon_split,
                "complete_swing": prev.get("complete_swing") or "requires_review",
                "view": prev.get("view") or "requires_review",
                "handedness": prev.get("handedness") or "requires_review",
                "people": prev.get("people") or "requires_review",
                "occlusion": prev.get("occlusion") or "requires_review",
                "blur": prev.get("blur") or "requires_review",
                "body_height_px": prev.get("body_height_px") or "",
                "impact_observability": prev.get("impact_observability") or "requires_review",
                "development_exposure": prev.get("development_exposure") or default_dev,
                "data_available": "true",
                "timestamp_path": str(ts_csv),
                "expected_frames": n_frames,
                "width": width,
                "height": height,
                "fps_nominal": round(fps_nom, 4),
                "timestamp_anomaly": anomaly,
                "duplicate_count": len(group),
                "notes": prev.get("notes") or "pending_source_group_review",
            }
        )

    dedup_csv = out_dir / "dedup_groups.csv"
    write_csv(dedup_csv, dedup_rows)
    write_csv(manifest_path, manifest_rows, fields=MANIFEST_FIELDS)

    if seed_labels_path and seed_labels_path.is_file():
        (out_dir / "development_seed_labels.json").write_bytes(seed_labels_path.read_bytes())

    # Build/extend blind annotation templates without clobbering existing human annotations
    for ann_id in ("A", "B"):
        ev_path = ann_dir / f"annotator_{ann_id}_events.csv"
        existing_ev = (
            {(r["swing_id"], r["event"]): r for r in read_csv(ev_path)}
            if (ev_path.is_file() and not overwrite_templates)
            else {}
        )
        ev_rows = []
        for m in manifest_rows:
            for ev in EVENTS_10:
                key = (m["swing_id"], ev)
                if key in existing_ev:
                    ev_rows.append(existing_ev[key])
                else:
                    ev_rows.append(
                        {
                            "swing_id": m["swing_id"],
                            "clip_id": m["clip_id"],
                            "event": ev,
                            "annotator_id": f"annotator_{ann_id}",
                            "status": "",
                            "frame_lo": "",
                            "frame_hi": "",
                            "uncertainty_reason": "",
                            "notes": "",
                        }
                    )
        write_csv(ev_path, ev_rows, fields=EVENT_TEMPLATE_FIELDS)

        p7_path = ann_dir / f"annotator_{ann_id}_p7.csv"
        existing_p7 = (
            {r["swing_id"]: r for r in read_csv(p7_path)}
            if (p7_path.is_file() and not overwrite_templates)
            else {}
        )
        p7_rows = []
        for m in manifest_rows:
            sid = m["swing_id"]
            if sid in existing_p7:
                p7_rows.append(existing_p7[sid])
            else:
                p7_rows.append(
                    {
                        "swing_id": sid,
                        "clip_id": m["clip_id"],
                        "annotator_id": f"annotator_{ann_id}",
                        "gt_p7_status": "",
                        "bracket_lo": "",
                        "bracket_hi": "",
                        "ball_visible_at_p1": "",
                        "notes": "",
                    }
                )
        write_csv(p7_path, p7_rows, fields=P7_TEMPLATE_FIELDS)

    return {
        "manifest": manifest_path,
        "dedup_groups": dedup_csv,
        "annotator_A_events": ann_dir / "annotator_A_events.csv",
        "annotator_B_events": ann_dir / "annotator_B_events.csv",
        "annotator_A_p7": ann_dir / "annotator_A_p7.csv",
        "annotator_B_p7": ann_dir / "annotator_B_p7.csv",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare local full-resolution P1-P10 & T6 manifest and blind templates")
    parser.add_argument("--pro-dir", type=Path, default=ROOT / "pro_refs")
    parser.add_argument("--user-dir", type=Path, default=ROOT / "user_swings")
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "paper_v1")
    parser.add_argument("--extra-dir", type=Path, action="append", default=[], help="Additional unseen video directory")
    parser.add_argument("--extra-split", default="independent_test")
    parser.add_argument("--seed-labels", type=Path, default=ROOT / "benchmarks" / "p_position_labels.json")
    parser.add_argument("--preserve-manifest", action="store_true", default=True)
    parser.add_argument("--overwrite-templates", action="store_true")
    args = parser.parse_args()

    extra = [(p, args.extra_split) for p in args.extra_dir]
    outputs = prepare_local_dataset(
        pro_dir=args.pro_dir,
        user_dir=args.user_dir,
        out_dir=args.out,
        extra_dirs=extra,
        seed_labels_path=args.seed_labels,
        preserve_manifest=args.preserve_manifest,
        overwrite_templates=args.overwrite_templates,
    )
    manifest = read_csv(outputs["manifest"])
    dedup = read_csv(outputs["dedup_groups"])
    anomalies = [r["clip_id"] for r in manifest if r["timestamp_anomaly"] != "none"]
    print(f"Scanned {len(dedup)} video files -> {len(manifest)} unique canonical clips.")
    print(f"Timestamp anomalies normalized: {len(anomalies)} ({anomalies})")
    print(f"Manifest: {outputs['manifest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
