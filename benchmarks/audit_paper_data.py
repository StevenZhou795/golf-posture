"""Read-only source/result inventory for planning the paper; no model inference.

Run from the repository root:
    .venv/Scripts/python.exe benchmarks/audit_paper_data.py
Writes derived CSV/JSON and source-video contact sheets under benchmarks/paper_audit.
The presence of saved predictions does not establish their accuracy or code version.
"""
from pathlib import Path
import csv
import hashlib
import json
from collections import Counter, defaultdict

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'benchmarks' / 'paper_audit'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rel(path):
    return path.relative_to(ROOT).as_posix()


def csv_write(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def thumb(frame, label):
    tile = np.full((230, 300, 3), 245, dtype=np.uint8)
    if frame is not None:
        h, w = frame.shape[:2]
        scale = min(300 / w, 195 / h)
        resized = cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))))
        hh, ww = resized.shape[:2]
        tile[:hh, (300-ww)//2:(300-ww)//2+ww] = resized
    cv2.putText(tile, label[:38], (4, 215), cv2.FONT_HERSHEY_SIMPLEX, .43, (0, 0, 0), 1)
    return tile


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources, overview = [], []
    for directory in ['pro_refs', 'user_swings']:
        for path in sorted((ROOT / directory).rglob('*')):
            if not path.is_file() or path.suffix.lower() not in {'.mp4', '.mov', '.avi', '.mkv'}:
                continue
            digest = hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda: f.read(1024*1024), b''):
                    digest.update(block)
            cap = cv2.VideoCapture(str(path))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            row = dict(clip_id=path.stem, path=rel(path), sha256=digest.hexdigest(),
                       source_domain=directory, frames_reported=n, fps_reported=fps,
                       width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                       height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                       duration_nominal_s=round(n/fps, 3) if fps > 0 else None,
                       timestamp_status='not_audited', view='', golfer_id='', session_id='',
                       original_source_id='', swing_id='', handedness='', speed_mode='',
                       coverage='', impact_observability='', people='', body_occlusion='',
                       club_occlusion='', motion_blur='', lighting='', framing='', split='',
                       development_exposure='requires_review', notes='')
            sources.append(row)
            tiles = []
            for fraction in [0, .2, .4, .6, .8, .98]:
                index = min(max(0, n-1), round(max(0, n-1)*fraction))
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = cap.read()
                tiles.append(thumb(frame if ok else None, f'{path.stem[:24]} f{index}'))
            cap.release()
            cv2.imwrite(str(OUT / f'source_{path.stem}.jpg'), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))
            overview.append(tiles[2])
    csv_write('video_manifest.csv', sources)
    cols = 5
    while len(overview) % cols:
        overview.append(np.full((230, 300, 3), 245, np.uint8))
    cv2.imwrite(str(OUT / 'source_overview.jpg'), np.vstack([np.hstack(overview[i:i+cols]) for i in range(0, len(overview), cols)]))

    result_rows = []
    folders = [('yolo', 'runs/workflows/videos', '*_3d.json'),
               ('golfpose', 'runs/golfpose_workflow/videos', '*_3d.json'),
               ('blazepose', 'runs/blazepose_workflow/videos', '*_pose.json')]
    coverage = {}
    for workflow, folder, pattern in folders:
        clips = set()
        for p in sorted((ROOT / folder).rglob(pattern)):
            j = read(p)
            clip = p.name.removesuffix('_3d.json').removesuffix('_pose.json')
            positions = j.get('positions') or {}
            exported = p.parent / 'identified_frames.json'
            export_data = read(exported) if exported.exists() else {}
            exported_frames = export_data.get('frames')
            full = (isinstance(exported_frames, list) and len(exported_frames) == 10) or (
                len(positions) == 10 and all(v is not None for v in positions.values()))
            if full:
                clips.add(clip)
            result_rows.append(dict(workflow=workflow, clip_id=clip, result=rel(p),
                                    saved_ten_positions=full, error=j.get('error'),
                                    pose_backend=json.dumps(j.get('pose_backend'), ensure_ascii=False),
                                    code_version_verified=False))
        coverage[workflow] = sorted(clips)
    current_rtmw = set()
    rtmw_attempts = []
    for p in sorted((ROOT / 'rtmw_workflow' / 'outputs').rglob('batch_summary.json')):
        j = read(p)
        for item in j.get('results', []):
            clip = Path(item['video']).stem
            row = dict(batch=p.parent.name, clip_id=clip, pose_backend=j.get('pose_backend'),
                       club_backend=j.get('club_backend'), status=item.get('status'),
                       seconds=item.get('seconds'), error=item.get('error'),
                       pose_device=j.get('pose_device'), club_device=j.get('club_device'),
                       output=item.get('output'), code_version_verified=False)
            export_path = p.parent / clip / 'identified_frames.json'
            if export_path.exists():
                assessment = read(export_path).get('impact_assessment') or {}
                row['impact_status'] = assessment.get('status', 'legacy_unverified')
                row['impact_scoring_eligible'] = assessment.get('scoring_eligible')
            rtmw_attempts.append(row)
            if row['pose_backend'] == 'rtmw-x-2d' and row['club_backend'] == 'swingtrace-yolo11m' and row['status'] == 'success':
                current_rtmw.add(clip)
    coverage['rtmw_2d_swingtrace'] = sorted(current_rtmw)
    labels = read(ROOT / 'benchmarks' / 'p_position_labels.json')
    hashes = defaultdict(list)
    for row in sources:
        hashes[row['sha256']].append(row['path'])
    summary = dict(source_files=len(sources), exact_unique_files=len(hashes),
                   exact_duplicate_groups=[v for v in hashes.values() if len(v)>1],
                   sources_by_directory=dict(Counter(r['source_domain'] for r in sources)),
                   total_reported_frames=sum(r['frames_reported'] for r in sources),
                   label_clips_registered=len(labels['clips']),
                   label_clips_nonempty=sum(bool(c['labels']) for c in labels['clips'].values()),
                   label_events=sum(len(c['labels']) for c in labels['clips'].values()),
                   labels_by_event=dict(Counter(k for c in labels['clips'].values() for k in c['labels'])),
                   historical_saved_position_coverage=coverage,
                   common_clips_all_four=sorted(set.intersection(*(set(v) for v in coverage.values()))),
                   caveats=['Coverage means saved predictions/program success, not verified correct output.',
                            'Historical runs differ in code, model, ROI, devices and manual intervention.',
                            'Exact hashes do not detect recompressed or trimmed copies of the same swing.',
                            'FPS and duration are decoder metadata, not physical capture rates or VFR audit.',
                            'CSV semantic categories are intentionally blank pending human source review.'])
    csv_write('historical_results.csv', result_rows)
    csv_write('rtmw_attempts.csv', rtmw_attempts)
    (OUT / 'audit_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
