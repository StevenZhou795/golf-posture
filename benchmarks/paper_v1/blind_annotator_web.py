"""Zero-dependency local Web server for blind P1-P10, T6, and manifest annotation (paper_v1)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import threading
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2

from benchmarks.external_eval.prepare import ROOT, read_csv
from benchmarks.paper_v1 import EVENTS_10, VALID_EVENT_STATUSES, VALID_P7_GT_STATUSES
from benchmarks.paper_v1.adjudicate import _validate_event_rows, _validate_p7_rows

MANIFEST_READONLY_COLS = frozenset(
    {
        "clip_id",
        "swing_id",
        "path",
        "sha256",
        "split",
        "data_available",
        "timestamp_path",
        "expected_frames",
        "width",
        "height",
        "fps_nominal",
        "timestamp_anomaly",
        "duplicate_count",
    }
)

MANIFEST_ALLOWED_ENUMS: dict[str, set[str]] = {
    "complete_swing": {"true", "false", "requires_review"},
    "view": {"face_on", "down_the_line", "oblique", "unknown", "requires_review"},
    "handedness": {"right", "left", "unknown", "requires_review"},
    "people": {"single", "background_people", "overlap", "requires_review"},
    "occlusion": {"none", "partial_body", "club_occluded", "out_of_frame", "requires_review"},
    "blur": {"low", "moderate", "severe_club_blur", "requires_review"},
    "impact_observability": {
        "captured_candidate",
        "between_frames",
        "unobservable",
        "absent",
        "requires_review",
    },
    "development_exposure": {"dev_reviewed", "unreviewed", "requires_review"},
}

MANIFEST_EDITABLE_FIELDS = (
    "source_group",
    "golfer_id",
    "session_id",
    "complete_swing",
    "view",
    "handedness",
    "people",
    "occlusion",
    "blur",
    "body_height_px",
    "impact_observability",
    "development_exposure",
    "notes",
)


def _read_csv_with_header(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    return header, rows


def _atomic_write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in fieldnames})
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


class _ClipDecodeSession:
    """Sequential decoder + bounded JPEG LRU cache for a single video clip."""

    def __init__(self, video_path: Path, max_frames_cached: int = 400) -> None:
        self.video_path = video_path
        self.max_frames_cached = max_frames_cached
        self.lock = threading.Lock()
        self.cap: cv2.VideoCapture | None = None
        self.next_idx = 0
        self.full_cache: OrderedDict[int, bytes] = OrderedDict()
        self.thumb_cache: OrderedDict[int, bytes] = OrderedDict()

    def close(self) -> None:
        with self.lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.next_idx = 0
            self.full_cache.clear()
            self.thumb_cache.clear()

    def _ensure_open(self) -> cv2.VideoCapture:
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(str(self.video_path), cv2.CAP_FFMPEG)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(str(self.video_path))
            if not self.cap.isOpened():
                raise RuntimeError(f"Cannot open video: {self.video_path}")
            self.next_idx = 0
        return self.cap

    def _encode_pair(self, bgr: Any) -> tuple[bytes, bytes]:
        h, w = bgr.shape[:2]
        full_img = bgr
        if max(h, w) > 1280:
            scale = 1280.0 / float(max(h, w))
            full_img = cv2.resize(
                bgr,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok_full, buf_full = cv2.imencode(".jpg", full_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok_full:
            raise RuntimeError(f"JPEG encode failed for {self.video_path}")

        tw = 220
        th = max(1, int(round(h * (tw / float(w)))))
        thumb_img = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
        ok_thumb, buf_thumb = cv2.imencode(".jpg", thumb_img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ok_thumb:
            raise RuntimeError(f"Thumbnail JPEG encode failed for {self.video_path}")
        return buf_full.tobytes(), buf_thumb.tobytes()

    def _store_frame(self, idx: int, full_jpg: bytes, thumb_jpg: bytes) -> None:
        self.full_cache[idx] = full_jpg
        self.full_cache.move_to_end(idx)
        self.thumb_cache[idx] = thumb_jpg
        self.thumb_cache.move_to_end(idx)
        while len(self.full_cache) > self.max_frames_cached:
            self.full_cache.popitem(last=False)
        while len(self.thumb_cache) > self.max_frames_cached:
            self.thumb_cache.popitem(last=False)

    def get_frame(self, frame_idx: int, thumb: bool = False) -> bytes:
        with self.lock:
            target_cache = self.thumb_cache if thumb else self.full_cache
            if frame_idx in target_cache:
                self.full_cache.move_to_end(frame_idx)
                self.thumb_cache.move_to_end(frame_idx)
                return target_cache[frame_idx]

            cap = self._ensure_open()
            if frame_idx < self.next_idx:
                cap.release()
                self.cap = None
                cap = self._ensure_open()

            cache_start = max(self.next_idx, frame_idx - 60)
            while self.next_idx < cache_start:
                if not cap.grab():
                    raise IndexError(f"Frame {frame_idx} out of range (stopped at {self.next_idx})")
                self.next_idx += 1

            while self.next_idx <= frame_idx:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    raise IndexError(f"Frame {frame_idx} unreadable (stopped at {self.next_idx})")
                full_jpg, thumb_jpg = self._encode_pair(bgr)
                self._store_frame(self.next_idx, full_jpg, thumb_jpg)
                self.next_idx += 1

            return self.thumb_cache[frame_idx] if thumb else self.full_cache[frame_idx]


class ClipFrameStore:
    """Thread-safe LRU pool of sequential OpenCV clip decoders."""

    def __init__(self, max_clips: int = 3, max_frames_per_clip: int = 400) -> None:
        self.max_clips = max_clips
        self.max_frames_per_clip = max_frames_per_clip
        self._lock = threading.Lock()
        self._sessions: OrderedDict[Path, _ClipDecodeSession] = OrderedDict()

    def get_frame(self, video_path: Path, frame_idx: int, thumb: bool = False) -> bytes:
        resolved = video_path.resolve()
        with self._lock:
            session = self._sessions.get(resolved)
            if session is None:
                session = _ClipDecodeSession(resolved, max_frames_cached=self.max_frames_per_clip)
                self._sessions[resolved] = session
                while len(self._sessions) > self.max_clips:
                    _, evicted = self._sessions.popitem(last=False)
                    evicted.close()
            else:
                self._sessions.move_to_end(resolved)
        return session.get_frame(frame_idx, thumb=thumb)

    def close_all(self) -> None:
        with self._lock:
            for sess in self._sessions.values():
                sess.close()
            self._sessions.clear()


class BlindAnnotationStore:
    """Thread-safe, strict-blinding store for manifest.csv and annotator_{A,B}_{events,p7}.csv."""

    def __init__(
        self,
        paper_v1_dir: Path,
        lock_annotator: str | None = None,
        token: str | None = None,
    ) -> None:
        self.paper_v1_dir = paper_v1_dir
        self.manifest_path = paper_v1_dir / "manifest.csv"
        self.annotations_dir = paper_v1_dir / "annotations"
        self.lock_annotator = lock_annotator.upper() if lock_annotator else None
        if self.lock_annotator not in (None, "A", "B"):
            raise ValueError(f"Invalid lock_annotator: {lock_annotator!r}")
        self.token = token or None
        self._lock = threading.Lock()
        self._ts_cache: dict[str, list[float]] = {}

    def check_annotator(self, annotator: str | None) -> str:
        ann = (annotator or "").strip().upper()
        if ann not in ("A", "B"):
            raise ValueError(f"Invalid annotator {annotator!r}; expected 'A' or 'B'")
        if self.lock_annotator and ann != self.lock_annotator:
            raise PermissionError(f"Server is locked to annotator {self.lock_annotator}")
        return ann

    def _event_csv_path(self, ann: str) -> Path:
        return self.annotations_dir / f"annotator_{ann}_events.csv"

    def _p7_csv_path(self, ann: str) -> Path:
        return self.annotations_dir / f"annotator_{ann}_p7.csv"

    def _load_timestamps(self, clip_id: str, ts_path: Path) -> list[float]:
        if clip_id not in self._ts_cache:
            rows = read_csv(ts_path)
            self._ts_cache[clip_id] = [float(r["timestamp_ms"]) for r in rows]
        return self._ts_cache[clip_id]

    @staticmethod
    def _is_manifest_reviewed(row: dict[str, str]) -> bool:
        check_cols = (
            "complete_swing",
            "view",
            "handedness",
            "people",
            "occlusion",
            "blur",
            "impact_observability",
            "development_exposure",
        )
        return all((row.get(c) or "").strip() not in ("", "requires_review") for c in check_cols)

    def get_clip_video_info(self, clip_id: str) -> tuple[Path, int]:
        with self._lock:
            _, rows = _read_csv_with_header(self.manifest_path)
        for row in rows:
            if row["clip_id"] == clip_id:
                return Path(row["path"]), int(row["expected_frames"])
        raise KeyError(f"Unknown clip_id: {clip_id}")

    def list_clips(self, annotator: str) -> dict[str, Any]:
        ann = self.check_annotator(annotator)
        with self._lock:
            _, m_rows = _read_csv_with_header(self.manifest_path)
            _, ev_rows = _read_csv_with_header(self._event_csv_path(ann))
            _, p7_rows = _read_csv_with_header(self._p7_csv_path(ann))

        ev_filled_by_swing: dict[str, int] = {}
        for r in ev_rows:
            sid = r["swing_id"]
            if (r.get("status") or "").strip():
                ev_filled_by_swing[sid] = ev_filled_by_swing.get(sid, 0) + 1

        p7_status_by_swing: dict[str, str] = {
            r["swing_id"]: (r.get("gt_p7_status") or "").strip() for r in p7_rows
        }

        clips: list[dict[str, Any]] = []
        for r in m_rows:
            sid = r["swing_id"]
            ev_count = ev_filled_by_swing.get(sid, 0)
            p7_status = p7_status_by_swing.get(sid, "")
            clips.append(
                {
                    "clip_id": r["clip_id"],
                    "swing_id": sid,
                    "original_source_id": r.get("original_source_id", ""),
                    "split": r.get("split", ""),
                    "expected_frames": int(r["expected_frames"]),
                    "width": int(r["width"]),
                    "height": int(r["height"]),
                    "fps_nominal": float(r["fps_nominal"]),
                    "timestamp_anomaly": r.get("timestamp_anomaly", "none"),
                    "events_filled": ev_count,
                    "events_total": len(EVENTS_10),
                    "p7_filled": bool(p7_status),
                    "gt_p7_status": p7_status,
                    "manifest_reviewed": self._is_manifest_reviewed(r),
                }
            )
        return {
            "annotator": ann,
            "can_edit_manifest": ann == "A",
            "clips": clips,
        }

    def get_clip_data(self, annotator: str, clip_id: str) -> dict[str, Any]:
        ann = self.check_annotator(annotator)
        with self._lock:
            _, m_rows = _read_csv_with_header(self.manifest_path)
            _, ev_rows = _read_csv_with_header(self._event_csv_path(ann))
            _, p7_rows = _read_csv_with_header(self._p7_csv_path(ann))

        m_row = next((r for r in m_rows if r["clip_id"] == clip_id), None)
        if m_row is None:
            raise KeyError(f"Unknown clip_id: {clip_id}")

        sid = m_row["swing_id"]
        clip_events = [r for r in ev_rows if r["swing_id"] == sid]
        ev_order = {ev: idx for idx, ev in enumerate(EVENTS_10)}
        clip_events.sort(key=lambda r: ev_order.get(r["event"], 99))
        clip_p7 = next((r for r in p7_rows if r["swing_id"] == sid), None)
        if clip_p7 is None:
            raise KeyError(f"Missing P7 row for {sid} in annotator_{ann}_p7.csv")

        timestamps = self._load_timestamps(clip_id, Path(m_row["timestamp_path"]))
        manifest_safe = dict(m_row)
        manifest_safe["dev_exposure_locked"] = m_row.get("development_exposure") == "dev_reviewed"
        return {
            "annotator": ann,
            "can_edit_manifest": ann == "A",
            "manifest": manifest_safe,
            "timestamps_ms": timestamps,
            "events": clip_events,
            "p7": clip_p7,
        }

    def save_annotations(
        self,
        annotator: str,
        clip_id: str,
        events_payload: list[dict[str, Any]],
        p7_payload: dict[str, Any],
    ) -> dict[str, Any]:
        ann = self.check_annotator(annotator)
        ev_path = self._event_csv_path(ann)
        p7_path = self._p7_csv_path(ann)

        with self._lock:
            _, m_rows = _read_csv_with_header(self.manifest_path)
            m_row = next((r for r in m_rows if r["clip_id"] == clip_id), None)
            if m_row is None:
                raise KeyError(f"Unknown clip_id: {clip_id}")
            sid = m_row["swing_id"]
            expected_frames = {r["swing_id"]: int(r["expected_frames"]) for r in m_rows}

            ev_header, ev_rows = _read_csv_with_header(ev_path)
            p7_header, p7_rows = _read_csv_with_header(p7_path)

            payload_by_ev: dict[str, dict[str, Any]] = {}
            for item in events_payload:
                ev_name = str(item.get("event", "")).strip()
                if ev_name not in EVENTS_10:
                    raise ValueError(f"Invalid event name: {ev_name!r}")
                payload_by_ev[ev_name] = item

            updated_ev_rows: list[dict[str, Any]] = []
            for row in ev_rows:
                if row["swing_id"] == sid and row["event"] in payload_by_ev:
                    src = payload_by_ev[row["event"]]
                    status = str(src.get("status") or "").strip()
                    if status and status not in VALID_EVENT_STATUSES:
                        raise ValueError(f"Invalid status {status!r} for {row['event']}")
                    lo = "" if src.get("frame_lo") is None else str(src.get("frame_lo")).strip()
                    hi = "" if src.get("frame_hi") is None else str(src.get("frame_hi")).strip()
                    new_row = dict(row)
                    new_row["status"] = status
                    new_row["frame_lo"] = lo
                    new_row["frame_hi"] = hi
                    new_row["uncertainty_reason"] = str(src.get("uncertainty_reason") or "").strip()
                    new_row["notes"] = str(src.get("notes") or "").strip()
                    updated_ev_rows.append(new_row)
                else:
                    updated_ev_rows.append(row)

            updated_p7_rows: list[dict[str, Any]] = []
            found_p7 = False
            for row in p7_rows:
                if row["swing_id"] == sid:
                    found_p7 = True
                    gt_p7_status = str(p7_payload.get("gt_p7_status") or "").strip()
                    if gt_p7_status and gt_p7_status not in VALID_P7_GT_STATUSES:
                        raise ValueError(f"Invalid gt_p7_status: {gt_p7_status!r}")
                    b_lo = "" if p7_payload.get("bracket_lo") is None else str(p7_payload.get("bracket_lo")).strip()
                    b_hi = "" if p7_payload.get("bracket_hi") is None else str(p7_payload.get("bracket_hi")).strip()
                    ball_vis = str(p7_payload.get("ball_visible_at_p1") or "").strip().lower()
                    if ball_vis not in ("", "true", "false"):
                        raise ValueError(f"Invalid ball_visible_at_p1: {ball_vis!r}")
                    new_p7 = dict(row)
                    new_p7["gt_p7_status"] = gt_p7_status
                    new_p7["bracket_lo"] = b_lo
                    new_p7["bracket_hi"] = b_hi
                    new_p7["ball_visible_at_p1"] = ball_vis
                    new_p7["notes"] = str(p7_payload.get("notes") or "").strip()
                    updated_p7_rows.append(new_p7)
                else:
                    updated_p7_rows.append(row)
            if not found_p7:
                raise KeyError(f"Missing P7 row for {sid}")

            parsed_ev = _validate_event_rows(updated_ev_rows, expected_frames, f"annotator_{ann}_events")
            parsed_p7 = _validate_p7_rows(updated_p7_rows, expected_frames, f"annotator_{ann}_p7")

            warnings: list[str] = []
            p7_ev = parsed_ev.get((sid, "p7"))
            p7_t6 = parsed_p7.get(sid)
            if p7_ev and p7_t6:
                expected_map = {
                    "visible": "captured_candidate",
                    "between_frames": "between_frames",
                    "absent": "absent",
                    "unobservable": "unobservable",
                }
                if expected_map.get(p7_ev["status"]) != p7_t6["gt_p7_status"]:
                    warnings.append(
                        f"P7 事件状态 ({p7_ev['status']}) 与 T6 gt_p7_status ({p7_t6['gt_p7_status']}) 不一致，请确认。"
                    )

            _atomic_write_csv(ev_path, ev_header, updated_ev_rows)
            _atomic_write_csv(p7_path, p7_header, updated_p7_rows)

        return {"ok": True, "clip_id": clip_id, "warnings": warnings}

    def save_manifest(
        self,
        annotator: str,
        clip_id: str,
        manifest_payload: dict[str, Any],
    ) -> dict[str, Any]:
        ann = self.check_annotator(annotator)
        if ann != "A":
            raise PermissionError("Only annotator A may edit manifest.csv")

        for ro in MANIFEST_READONLY_COLS:
            if ro in manifest_payload:
                pass  # Read-only columns are strictly ignored when writing back

        with self._lock:
            m_header, m_rows = _read_csv_with_header(self.manifest_path)
            updated_rows: list[dict[str, Any]] = []
            found = False
            for row in m_rows:
                if row["clip_id"] != clip_id:
                    updated_rows.append(row)
                    continue
                found = True
                new_row = dict(row)
                for field in MANIFEST_EDITABLE_FIELDS:
                    if field not in manifest_payload:
                        continue
                    val = str(manifest_payload[field] or "").strip()
                    if field == "development_exposure" and row.get("development_exposure") == "dev_reviewed":
                        if val != "dev_reviewed":
                            raise ValueError("development_exposure='dev_reviewed' is locked and cannot be altered")
                    if field in MANIFEST_ALLOWED_ENUMS and val not in MANIFEST_ALLOWED_ENUMS[field]:
                        raise ValueError(f"Invalid value {val!r} for {field}")
                    if field == "source_group" and not val:
                        raise ValueError("source_group cannot be empty")
                    if field == "body_height_px" and val != "":
                        bh = float(val)
                        if bh <= 0:
                            raise ValueError("body_height_px must be > 0")
                        val = str(int(bh)) if bh.is_integer() else str(bh)
                    new_row[field] = val
                updated_rows.append(new_row)

            if not found:
                raise KeyError(f"Unknown clip_id: {clip_id}")

            _atomic_write_csv(self.manifest_path, m_header, updated_rows)

        return {"ok": True, "clip_id": clip_id}


def create_server(
    host: str,
    port: int,
    paper_v1_dir: Path,
    lock_annotator: str | None = None,
    token: str | None = None,
) -> tuple[ThreadingHTTPServer, ClipFrameStore]:
    store = BlindAnnotationStore(paper_v1_dir, lock_annotator=lock_annotator, token=token)
    frame_store = ClipFrameStore()
    ui_path = Path(__file__).with_name("blind_annotator_ui.html")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(code, body, "application/json; charset=utf-8")

        def _check_auth(self, query: dict[str, list[str]]) -> bool:
            if not store.token:
                return True
            hdr = self.headers.get("X-Annotator-Token", "")
            q_tok = (query.get("token") or [""])[0]
            if hdr == store.token or q_tok == store.token:
                return True
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid or missing access token"})
            return False

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if path == "/" or path == "/index.html":
                if not ui_path.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "UI file missing"})
                    return
                self._send_bytes(HTTPStatus.OK, ui_path.read_bytes(), "text/html; charset=utf-8")
                return

            if path == "/api/config":
                self._send_json(
                    HTTPStatus.OK,
                    {"lock_annotator": store.lock_annotator, "requires_token": bool(store.token)},
                )
                return

            if not self._check_auth(query):
                return

            try:
                if path == "/api/clips":
                    ann = (query.get("annotator") or [""])[0]
                    self._send_json(HTTPStatus.OK, store.list_clips(ann))
                    return

                parts = [p for p in path.split("/") if p]
                if len(parts) == 3 and parts[0] == "api" and parts[1] == "clip":
                    ann = (query.get("annotator") or [""])[0]
                    self._send_json(HTTPStatus.OK, store.get_clip_data(ann, parts[2]))
                    return

                if len(parts) == 4 and parts[0] == "api" and parts[1] == "frame":
                    clip_id = parts[2]
                    frame_idx = int(parts[3])
                    thumb = (query.get("thumb") or ["0"])[0] == "1"
                    video_path, expected = store.get_clip_video_info(clip_id)
                    if not (0 <= frame_idx < expected):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Frame {frame_idx} out of [0, {expected - 1}]"})
                        return
                    jpg = frame_store.get_frame(video_path, frame_idx, thumb=thumb)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.send_header("Cache-Control", "public, max-age=300")
                    self.end_headers()
                    self.wfile.write(jpg)
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
            except PermissionError as exc:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except (ValueError, IndexError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            if not self._check_auth(query):
                return

            try:
                parts = [p for p in path.split("/") if p]
                ann = (query.get("annotator") or [""])[0]
                body = self._read_json_body()
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "clip" and parts[3] == "annotations":
                    res = store.save_annotations(
                        ann,
                        parts[2],
                        body.get("events", []),
                        body.get("p7", {}),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "clip" and parts[3] == "manifest":
                    res = store.save_manifest(ann, parts[2], body)
                    self._send_json(HTTPStatus.OK, res)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
            except PermissionError as exc:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    server = ThreadingHTTPServer((host, port), Handler)
    return server, frame_store


def main() -> int:
    parser = argparse.ArgumentParser(description="Local Web blind annotator for paper_v1 P1-P10, T6, and manifest")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 for LAN/Tailscale)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port")
    parser.add_argument(
        "--paper-v1-dir",
        type=Path,
        default=ROOT / "benchmarks" / "paper_v1",
        help="Path to benchmarks/paper_v1 directory",
    )
    parser.add_argument(
        "--lock-annotator",
        choices=("A", "B"),
        default=None,
        help="Optional: lock this server instance to only annotator A or B",
    )
    parser.add_argument("--token", default=None, help="Optional access token for remote/LAN sharing")
    args = parser.parse_args()

    server, frame_store = create_server(
        args.host,
        args.port,
        args.paper_v1_dir,
        lock_annotator=args.lock_annotator,
        token=args.token,
    )
    print(
        f"Blind annotator running at http://{args.host}:{args.port}/ "
        f"(paper_v1={args.paper_v1_dir}, lock_annotator={args.lock_annotator or 'none'})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        frame_store.close_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
