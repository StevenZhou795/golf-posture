"""Prepare explicit, zero-based external benchmark manifests and GT tables."""
import argparse
import csv
import hashlib
import json
import subprocess
import shutil
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]
EVENTS = dict(zip(['p1', 'p2', 'p3', 'p4', 'p5', 'p7'], range(1, 7)))
WORKFLOWS = ['yolo', 'golfpose', 'blazepose', 'rtmw']


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    with path.open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def timestamps(video, out):
    # ffprobe decodes the actual frame presentation timestamps. Never pretend FPS is PTS.
    if shutil.which('ffprobe'):
        result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                 '-show_frames', '-show_entries', 'frame=best_effort_timestamp_time',
                                 '-of', 'json', str(video)], capture_output=True, text=True, check=True)
        times = [float(f['best_effort_timestamp_time']) * 1000 for f in json.loads(result.stdout)['frames']]
        provider = 'ffprobe_best_effort_timestamp'
    else:
        import cv2
        cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
        if not cap.isOpened(): raise ValueError(f'Cannot decode {video}')
        times = []
        while cap.read()[0]:
            times.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))
        cap.release()
        provider = f'opencv_{cv2.__version__}_ffmpeg_POS_MSEC'
    if not times or not np.isfinite(times).all() or times[0] < 0 or np.any(np.diff(times) <= 0):
        raise ValueError(f'Non-monotonic/negative/missing PTS: {video}')
    write_csv(out, [dict(frame_index=i, timestamp_ms=t, provider=provider) for i, t in enumerate(times)])
    return times


def golfdb(args):
    records = loadmat(args.annotations, simplify_cells=True)['golfDB']
    manifest, gt, inventory = [], [], []
    for row in records:
        clip = str(int(row['id']))
        ev = np.asarray(row['events'], dtype=int)
        # Official preprocessor counts source frames starting at 1 and includes both boundaries.
        relative = ev - ev[0]
        video = (args.videos / f'{clip}.mp4').resolve()
        exists = video.is_file()
        times = None
        if exists and args.timestamps:
            times = timestamps(video, args.out / 'timestamps' / f'{clip}.csv')
            if len(times) != int(relative[-1]) + 1:
                raise ValueError(f'{clip}: decoded length disagrees with official inclusive boundaries')
        inventory.append(dict(clip_id=clip, available=exists, official_split=int(row['split']),
                              original_source_id=row['youtube_id']))
        manifest.append(dict(clip_id=clip, swing_id=f'golfdb_{clip}', source_group=row['youtube_id'],
            golfer_id=row['player'], session_id='unknown', original_source_id=row['youtube_id'],
            path=str(video), sha256=sha(video) if exists else '', split=f"official_{int(row['split'])}",
            complete_swing='true', view=row['view'], people='unknown', occlusion='unknown', blur='unknown',
            body_height_px='', impact_observability='unknown', development_exposure='unreviewed',
            data_available=str(exists).lower(), timestamp_path=str((args.out/'timestamps'/f'{clip}.csv').resolve()),
            input_profile='official_gt_crop_160', expected_frames=int(relative[-1])+1,
            golfdb_tolerance=max(int(np.round((relative[6]-relative[1])/30)), 1)))
        for event, index in EVENTS.items():
            frame = int(relative[index])
            gt.append(dict(swing_id=f'golfdb_{clip}', event=event, annotator_id='GolfDB_official',
                status='official_nearest_frame', frame_lo=frame, frame_hi=frame,
                time_lo_ms=times[frame] if times is not None else '',
                time_hi_ms=times[frame] if times is not None else '', adjudicated='official',
                uncertainty_reason='Original observability/individual annotations unavailable; impact may be between frames'))
    write_csv(args.out/'manifest.csv', manifest)
    write_csv(args.out/'events_gt.csv', gt)
    write_csv(args.out/'inventory.csv', inventory)
    (args.out/'protocol.json').write_text(json.dumps(dict(dataset='GolfDB', events=list(EVENTS),
        frame_index_base=0, protocols=['fixed_1', 'fixed_2', 'golfdb_official_tolerance_six_event_subset'],
        primary='per_swing_macro_PCE@2', baseline='yolo', ci_unit='source_group',
        split_policy='No test tuning; official splits group YouTube source, not necessarily golfer',
        limitations=['Six events do not establish P1-P10 correctness',
                    'Official crops provide GT spatial assistance and 160px resolution',
                    'Nearest-frame labels do not establish captured impact or scoring eligibility'],
        acceptance_reference='results/paper figures and tables guide.md section 5'), indent=2), encoding='utf-8')
    print(json.dumps(dict(swings=len(manifest), available=sum(r['available'] for r in inventory), events=len(gt))))


def _assemble_video(image_paths, video_path, fps):
    import cv2
    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    first = cv2.imread(str(image_paths[0]))
    if first is None:
        raise ValueError(f'Cannot read frame {image_paths[0]}')
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'), float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f'Cannot open VideoWriter for {video_path}')
    try:
        for img_path in image_paths:
            frame = cv2.imread(str(img_path))
            if frame is None or frame.shape[:2] != (h, w):
                raise ValueError(f'Invalid or mismatched frame {img_path}')
            writer.write(frame)
    finally:
        writer.release()


def _golfswing_coco(args, config):
    coco = json.loads(args.annotations.read_text(encoding='utf-8'))
    kps_names = coco['categories'][0]['keypoints']
    for name, index in config['joint_indices'].items():
        if not (0 <= index < len(kps_names)) or kps_names[index] != name:
            raise ValueError(f'Joint {name} index {index} does not match COCO keypoint {kps_names[index] if 0 <= index < len(kps_names) else None}')
    imgs = {im['id']: im for im in coco['images']}
    by_dir = {}
    for ann in coco['annotations']:
        im = imgs[ann['image_id']]
        seq_dir = '/'.join(im['file_name'].split('/')[:2])
        by_dir.setdefault(seq_dir, []).append((im['file_name'], np.asarray(ann['keypoints'], float).reshape(-1, 3)))
    images_root = args.images.resolve()
    manifest, points = [], []
    for seq in config['sequences']:
        if seq['subject'] not in config['test_subjects']:
            raise ValueError('Sequence is not in predeclared held-out subjects')
        seq_dir = seq['image_dir']
        rows = sorted(by_dir.get(seq_dir, []), key=lambda item: item[0])
        if not rows:
            raise ValueError(f'No COCO annotations found for {seq_dir}')
        image_paths = [images_root / rel for rel, _ in rows]
        for p in image_paths:
            if not p.is_file():
                raise FileNotFoundError(f'Missing image frame {p}')
        video = (ROOT / seq['video']).resolve() if not Path(seq['video']).is_absolute() else Path(seq['video']).resolve()
        if not video.is_file():
            _assemble_video(image_paths, video, args.fps)
        swing = seq['swing_id']
        times = timestamps(video, args.out/'timestamps'/f'{swing}.csv')
        if len(times) != len(rows):
            raise ValueError(f'{swing}: decoded {len(times)} frames != {len(rows)} COCO frames')
        manifest.append(dict(clip_id=video.stem, swing_id=swing, source_group=seq['subject'],
            golfer_id=seq['subject'], session_id=seq.get('session_id', 'unknown'),
            original_source_id=seq_dir, path=str(video), sha256=sha(video),
            split='held_out_test', complete_swing=seq['complete_swing'], view=seq['view'], people='single',
            occlusion='none', blur='low', body_height_px='', impact_observability='unknown',
            development_exposure=seq['development_exposure'], data_available='true',
            timestamp_path=str((args.out/'timestamps'/f'{swing}.csv').resolve()), expected_frames=len(times)))
        for i, (time, (_, kps)) in enumerate(zip(times, rows)):
            for name, index in config['joint_indices'].items():
                x, y, vis = kps[index]
                ok = vis > 0 and np.isfinite([x, y]).all()
                points.append(dict(swing_id=swing, frame_index=i, timestamp_ms=time, joint_name=name,
                    x_px=float(x), y_px=float(y), visibility='projected_mocap' if ok else 'unobservable',
                    annotator_id='GolfSwing_COCO_kps22_2d_test'))
    write_csv(args.out/'manifest.csv', manifest)
    write_csv(args.out/'pose_gt.csv', points)
    (args.out/'mapping.frozen.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(f'Imported {len(manifest)} sequences / {len(points)} COCO 2D points')


def golfswing(args):
    """Explicit sequence/camera mapping: do not guess identities, frames, or marker semantics."""
    config = json.loads(args.mapping.read_text(encoding='utf-8'))
    if not config.get('semantics_verified') or not config.get('training_overlap_reviewed'):
        raise ValueError('Verify joint semantics and all three checkpoints training overlap before import')
    required = {f'{side}_{joint}' for side in ('left','right') for joint in ('shoulder','elbow','wrist','hip','knee','foot')} | {'shaft','hosel'}
    if not required.issubset(config['joint_indices']) or not config['sequences']:
        raise ValueError('Explicit 12-body/2-club mapping and at least one sequence are required')
    if args.annotations.suffix.lower() == '.json':
        return _golfswing_coco(args, config)
    data = np.load(args.annotations, allow_pickle=True)['positions_2d'].item()
    manifest, points = [], []
    for seq in config['sequences']:
        if seq['subject'] not in config['test_subjects']:
            raise ValueError('Sequence is not in predeclared held-out subjects')
        xy = np.asarray(data[seq['subject']][seq['action']][seq['camera_index']])
        video = Path(seq['video']).resolve()
        times = timestamps(video, args.out/'timestamps'/f"{seq['swing_id']}.csv")
        start = int(seq.get('gt_start_frame', 0))
        if start < 0 or start + len(times) > len(xy):
            raise ValueError('GT/video frame alignment exceeds GT length')
        swing = seq['swing_id']
        manifest.append(dict(clip_id=video.stem, swing_id=swing, source_group=seq['subject'],
            golfer_id=seq['subject'], session_id=seq.get('session_id', 'unknown'),
            original_source_id=f"{seq['subject']}/{seq['action']}", path=str(video), sha256=sha(video),
            split='held_out_test', complete_swing=seq['complete_swing'], view=seq['view'], people='unknown',
            occlusion='unknown', blur='unknown', body_height_px='', impact_observability='unknown',
            development_exposure=seq['development_exposure'], data_available='true',
            timestamp_path=str((args.out/'timestamps'/f'{swing}.csv').resolve()), expected_frames=len(times)))
        for i, time in enumerate(times):
            for name, index in config['joint_indices'].items():
                x, y = xy[start+i, index, :2]
                points.append(dict(swing_id=swing, frame_index=i, timestamp_ms=time, joint_name=name,
                    x_px=float(x), y_px=float(y), visibility='projected_mocap' if np.isfinite([x,y]).all() else 'unobservable',
                    annotator_id='GolfSwing_calibrated_mocap_projection'))
    write_csv(args.out/'manifest.csv', manifest)
    write_csv(args.out/'pose_gt.csv', points)
    (args.out/'mapping.frozen.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(f'Imported {len(manifest)} sequences / {len(points)} projected points')


def main():
    parser = argparse.ArgumentParser(__doc__)
    sub = parser.add_subparsers(dest='dataset', required=True)
    db = sub.add_parser('golfdb')
    db.add_argument('--annotations', type=Path, default=ROOT/'datasets/external/golfdb/golfDB.mat')
    db.add_argument('--videos', type=Path, default=ROOT/'datasets/external/golfdb/videos_160')
    db.add_argument('--timestamps', action='store_true', help='Requires ffprobe; mandatory before planning runs')
    db.add_argument('--out', type=Path, default=ROOT/'benchmarks/external_eval/data/golfdb')
    swing = sub.add_parser('golfswing')
    swing.add_argument('--annotations', type=Path, required=True)
    swing.add_argument('--mapping', type=Path, required=True)
    swing.add_argument('--images', type=Path, default=ROOT/'datasets/external/images')
    swing.add_argument('--fps', type=float, default=60.0)
    swing.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (golfdb if args.dataset == 'golfdb' else golfswing)(args)


if __name__ == '__main__':
    main()
