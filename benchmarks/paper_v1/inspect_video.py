"""Blind frame-browsing contact sheet exporter for human P1-P10 & T6 annotation (no model overlays)."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from benchmarks.external_eval.prepare import ROOT, read_csv


def render_contact_sheet(
    video_path: Path,
    timestamp_csv: Path,
    out_dir: Path,
    clip_id: str,
    start_frame: int = 0,
    end_frame: int | None = None,
    step: int = 1,
    cols: int = 5,
    tile_width: int = 320,
    max_tiles_per_page: int = 25,
    explicit_indices: list[int] | None = None,
) -> list[Path]:
    """Export blind raw-frame contact sheets stamped ONLY with 0-based frame_index and timestamp_ms."""
    ts_rows = read_csv(timestamp_csv)
    pts = {int(r["frame_index"]): float(r["timestamp_ms"]) for r in ts_rows}
    total_frames = len(pts)

    if explicit_indices is not None:
        indices = sorted(set(i for i in explicit_indices if 0 <= i < total_frames))
        if not indices:
            raise ValueError(f"No valid indices in explicit_indices for {clip_id} (total={total_frames})")
    else:
        lo = max(0, start_frame)
        hi = total_frames - 1 if end_frame is None else min(total_frames - 1, end_frame)
        if lo > hi:
            raise ValueError(f"Invalid frame range [{lo}, {hi}] for {clip_id} (total={total_frames})")
        indices = sorted(set(range(lo, hi + 1, max(1, step))))
    cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    tiles: list[tuple[int, np.ndarray]] = []
    cur = 0
    for idx in indices:
        while cur < idx:
            if not cap.grab():
                break
            cur += 1
        if cur != idx:
            break
        ok, frame = cap.read()
        cur += 1
        if not ok or frame is None:
            continue
        h, w = frame.shape[:2]
        scale = tile_width / float(w)
        tile_h = max(1, int(round(h * scale)))
        resized = cv2.resize(frame, (tile_width, tile_h), interpolation=cv2.INTER_AREA)
        label = f"f{idx} | {pts[idx]:.0f}ms"
        cv2.rectangle(resized, (4, 4), (4 + 10 * len(label), 30), (0, 0, 0), -1)
        cv2.putText(resized, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append((idx, resized))
    cap.release()

    if not tiles:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    tile_h, tile_w = tiles[0][1].shape[:2]
    for page_idx, offset in enumerate(range(0, len(tiles), max_tiles_per_page), start=1):
        chunk = tiles[offset : offset + max_tiles_per_page]
        nrows = (len(chunk) + cols - 1) // cols
        canvas = np.full((nrows * tile_h, cols * tile_w, 3), 24, dtype=np.uint8)
        for pos, (_, tile) in enumerate(chunk):
            r, c = divmod(pos, cols)
            canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = tile
        first_f, last_f = chunk[0][0], chunk[-1][0]
        out_path = out_dir / f"{clip_id}_f{first_f:04d}_f{last_f:04d}_p{page_idx:02d}.jpg"
        cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        saved.append(out_path)
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Export blind raw-frame contact sheets for human P1-P10 annotation")
    parser.add_argument("--manifest", type=Path, default=ROOT / "benchmarks" / "paper_v1" / "manifest.csv")
    parser.add_argument("--out-dir", type=Path, default=Path(r"E:\Golf_Posture_runs\paper_v1_review_sheets"))
    parser.add_argument("--clip", help="Single clip_id to render")
    parser.add_argument("--all", action="store_true", help="Render overview sheets for all clips in manifest")
    parser.add_argument("--range", nargs=2, type=int, metavar=("START", "END"), help="Inclusive 0-based frame range")
    parser.add_argument(
        "--ranges",
        help="Comma-separated inclusive 0-based ranges, e.g. 38-52,78-92,140-192",
    )
    parser.add_argument("--step", type=int, default=0, help="Frame step (0=auto overview ~50 tiles, or explicit e.g. 1)")
    args = parser.parse_args()

    manifest = read_csv(args.manifest)
    if args.clip:
        targets = [r for r in manifest if r["clip_id"] == args.clip]
        if not targets:
            raise ValueError(f"Unknown clip_id: {args.clip}")
    elif args.all:
        targets = manifest
    else:
        raise ValueError("Specify either --clip <clip_id> or --all")

    for r in targets:
        n_frames = int(r["expected_frames"])
        explicit_indices: list[int] | None = None
        if args.ranges:
            step = max(1, args.step)
            explicit_indices = []
            for part in args.ranges.split(","):
                part = part.strip()
                if not part:
                    continue
                if "-" in part:
                    a_str, b_str = part.split("-", 1)
                    a, b = int(a_str), int(b_str)
                else:
                    a = b = int(part)
                explicit_indices.extend(range(max(0, a), min(n_frames - 1, b) + 1, step))
            lo, hi = 0, n_frames - 1
        else:
            lo, hi = (args.range[0], args.range[1]) if args.range else (0, n_frames - 1)
            step = args.step if args.step > 0 else max(1, (hi - lo + 1) // 50)
        paths = render_contact_sheet(
            Path(r["path"]),
            Path(r["timestamp_path"]),
            args.out_dir / r["clip_id"],
            r["clip_id"],
            start_frame=lo,
            end_frame=hi,
            step=step,
            explicit_indices=explicit_indices,
        )
        print(f"{r['clip_id']}: wrote {len(paths)} sheet(s) to {args.out_dir / r['clip_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
