"""Evaluate planned tasks, including failures, without importing inference models."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .prepare import EVENTS, read_csv, write_csv


def load_positions(folder):
    path = Path(folder) / 'identified_frames.json'
    if not path.exists():
        return {}, {}, 'missing_artifact'
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        if data.get('frame_index_base', 0) != 0:
            raise ValueError('Only zero-based predictions supported')
        positions = data.get('positions') or {r['position']: r['frame_index'] for r in data.get('frames', [])}
        return positions, data.get('times_ms', {}), ''
    except (ValueError, KeyError, TypeError) as exc:
        return {}, {}, f'invalid_artifact:{exc}'


def number(value):
    try:
        result = float(value)
        return result if np.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def summarize(rows, threshold):
    if not rows:
        return dict(n_events=0, n_swings=0, macro=None, micro=None, coverage=None,
                    median_error=None, p90_error=None, valid_sequence_rate=None)
    per = defaultdict(list)
    for r in rows:
        k = r['official_tolerance'] if threshold == 'official' else threshold
        per[r['swing_id']].append(int(r['error_frames'] is not None and r['error_frames'] <= k))
    errors = [r['error_frames'] for r in rows if r['error_frames'] is not None]
    complete = {r['swing_id'] for r in rows if str(r['complete_swing']).lower() == 'true'}
    eligible = [v for s, v in per.items() if s in complete and len(v) == len(EVENTS)]
    return dict(n_events=len(rows), n_swings=len(per),
                macro=float(np.mean([np.mean(v) for v in per.values()])),
                micro=float(np.mean([v for values in per.values() for v in values])),
                coverage=len(errors)/len(rows), median_error=float(np.median(errors)) if errors else None,
                p90_error=float(np.percentile(errors, 90)) if errors else None,
                valid_sequence_rate=float(np.mean([all(v) and next(r['ordered'] for r in rows if r['swing_id']==s)
                    for s,v in per.items() if s in complete and len(v)==len(EVENTS)])) if eligible else None)


def paired_ci(rows, baseline, iterations=2000):
    def values(method):
        by = defaultdict(list)
        for r in rows:
            if r['workflow_id'] == method:
                by[(r['source_group'], r['swing_id'])].append(int(r['error_frames'] is not None and r['error_frames']<=2))
        return {k: float(np.mean(v)) for k,v in by.items()}
    base = values(baseline)
    results = {}
    for method in sorted({r['workflow_id'] for r in rows}):
        current = values(method)
        if current.keys() != base.keys():
            raise ValueError('Paired methods must have identical planned swing sets')
        groups = defaultdict(list)
        for key in base:
            groups[key[0]].append(current[key]-base[key])
        point = float(np.mean([v for group in groups.values() for v in group])) if groups else None
        bounds = [None, None]
        if len(groups) >= 2:
            arrays = list(groups.values())
            rng = np.random.default_rng(20261127)
            samples = [np.mean([v for idx in rng.integers(len(arrays), size=len(arrays)) for v in arrays[idx]])
                       for _ in range(iterations)]
            bounds = np.percentile(samples, [2.5, 97.5]).tolist()
        results[method] = dict(baseline=baseline, delta_pce2=point, ci95_low=bounds[0], ci95_high=bounds[1],
                               n_groups=len(groups), ci_note='cluster bootstrap source_group; descriptive CI, no multiplicity-adjusted test')
    return results


def evaluate_events(manifest, gt, tasks, out, baseline='yolo'):
    if any(t.get('semantic_status') in ('planned','running') for t in tasks):
        raise ValueError('Unattempted/running tasks are not measured failures; finish the frozen task list first')
    lookup = {r['swing_id']: r for r in manifest}
    labels = defaultdict(list)
    for r in gt:
        if r['event'] in EVENTS and r['status'] in ('visible', 'between_frames', 'official_nearest_frame'):
            labels[r['swing_id']].append(r)
    if len({(r['workflow_id'],r['config_id'],r['swing_id'],r['repeat']) for r in tasks}) != len(tasks):
        raise ValueError('Duplicate task keys; evaluate repeat/config profiles separately')
    if len({(r['config_id'],r['repeat']) for r in tasks}) != 1:
        raise ValueError('Evaluate one config/repeat profile per report; repeats are not new swings')
    planned = defaultdict(set)
    for task in tasks:
        planned[task['workflow_id']].add(task['swing_id'])
    if len({frozenset(v) for v in planned.values()}) != 1:
        raise ValueError('Methods have different planned input sets')
    rows, failures = [], []
    for task in tasks:
        sample = lookup[task['swing_id']]
        pts_rows = read_csv(sample['timestamp_path'])
        pts = {int(r['frame_index']): float(r['timestamp_ms']) for r in pts_rows}
        positions, native, reason = load_positions(task['output_path'])
        available = [number(positions.get(key)) for key in EVENTS]
        ordered = all(v is not None and v.is_integer() and int(v) in pts for v in available)
        ordered = ordered and all(a<b for a,b in zip(available,available[1:]))
        if reason or task.get('semantic_status') != 'completed':
            failures.append(dict(run_id=task['run_id'], failure_type=task.get('semantic_status') or reason,
                expected_rejection='unknown', affected_events=','.join(EVENTS), evidence_path=task['output_path'], reviewer='pending'))
        for label in labels[sample['swing_id']]:
            frame = number(positions.get(label['event']))
            if frame is not None and (not frame.is_integer() or int(frame) not in pts):
                frame = None
            lo, hi = float(label['frame_lo']), float(label['frame_hi'])
            if lo > hi:
                raise ValueError('Reversed GT interval')
            error = None if frame is None else max(lo-frame, 0, frame-hi)
            if not lo.is_integer() or not hi.is_integer() or int(lo) not in pts or int(hi) not in pts:
                raise ValueError('GT frame outside canonical timeline')
            time_error = None if frame is None else max(pts[int(lo)]-pts[int(frame)],0,pts[int(frame)]-pts[int(hi)])
            rows.append(dict(run_id=task['run_id'], workflow_id=task['workflow_id'], swing_id=sample['swing_id'],
                source_group=sample['source_group'], event=label['event'], gt_status=label['status'],
                predicted_frame=frame, canonical_time_ms=pts.get(int(frame)) if frame is not None else None,
                native_time_ms=native.get(label['event']), error_frames=error, error_media_ms=time_error,
                scoring_eligibility='not_established_by_event_localization',
                missing_reason=reason or ('missing_or_invalid_prediction' if frame is None else ''),
                ordered=ordered, complete_swing=sample['complete_swing'],
                official_tolerance=int(sample['golfdb_tolerance'])))
    write_csv(out/'event_metrics.csv', rows)
    write_csv(out/'event_predictions.csv', [{k:r[k] for k in ['run_id','event','predicted_frame','canonical_time_ms','native_time_ms','missing_reason']} for r in rows])
    write_csv(out/'failure_cases.csv', failures, ['run_id','failure_type','expected_rejection','affected_events','evidence_path','reviewer'])
    ci = paired_ci(rows, baseline)
    summary, stages = [], []
    for method in planned:
        subset = [r for r in rows if r['workflow_id']==method]
        for protocol, threshold in [('fixed_1',1),('fixed_2',2),('golfdb_six_official_tolerance','official')]:
            for include in [True,False]:
                use = subset if include else [r for r in subset if r['event']!='p7']
                item = dict(workflow_id=method, protocol=protocol, includes_p7=include, **summarize(use,threshold), **ci[method])
                if protocol!='fixed_2' or not include:
                    item.update(delta_pce2=None,ci95_low=None,ci95_high=None)
                item['ci_metric'] = 'fixed_2_all_six_events' if protocol=='fixed_2' and include else 'not_computed'
                method_tasks=[t for t in tasks if t['workflow_id']==method]
                item['program_completion_rate']=float(np.mean([t.get('exit_code') in (0,'0') for t in method_tasks]))
                summary.append(item)
        for event in EVENTS:
            stages.append(dict(workflow_id=method,event=event,**summarize([r for r in subset if r['event']==event],2)))
    write_csv(out/'T2_events.csv', summary)
    write_csv(out/'T3_events.csv', stages)
    return rows


BODY = [f'{side}_{joint}' for side in ['left','right'] for joint in ['shoulder','elbow','wrist','hip','knee','foot']]
BLAZEPOSE_JOINT_MAP = {'left_foot': 'left_ankle', 'right_foot': 'right_ankle'}


def evaluate_spatial(manifest, gt, tasks, out):
    """2D common-body PCK and club direction. Markers are not equated to box centres."""
    if any(t.get('semantic_status') in ('planned','running') for t in tasks):
        raise ValueError('Unattempted/running spatial tasks cannot be scored')
    labels = defaultdict(dict)
    for r in gt:
        if r['visibility'] not in ('unobservable','absent'):
            labels[(r['swing_id'],int(r['frame_index']))][r['joint_name']] = np.array([float(r['x_px']),float(r['y_px'])])
    if len({(t['workflow_id'],t['swing_id']) for t in tasks}) != len(tasks):
        raise ValueError('Evaluate one attempt/config per swing and workflow')
    sets = [{t['swing_id'] for t in tasks if t['workflow_id']==w} for w in {t['workflow_id'] for t in tasks}]
    if any(s != sets[0] for s in sets): raise ValueError('Spatial methods require identical planned inputs')
    rows = []
    for task in tasks:
        is_blazepose = task['workflow_id']=='blazepose'
        pattern = '*_pose.npz' if is_blazepose else '*_3d.npz'
        files = list(Path(task['output_path']).glob(pattern))
        if len(files)>1:
            raise ValueError('Ambiguous full-sequence artifacts')
        data = np.load(files[0],allow_pickle=False) if files else None
        names = list(data['joints']) if data is not None else []
        # This field is already tracked/cleaned, not raw detector output.
        pred = data['image_2d' if is_blazepose else 'keypoints_2d'] if data is not None else None
        valid = None if is_blazepose or data is None else data['keypoints_2d_valid']
        def point(frame,name):
            mapped = BLAZEPOSE_JOINT_MAP.get(name, name) if is_blazepose else name
            if pred is None or mapped not in names or frame>=len(pred):
                return None
            index=names.index(mapped)
            xy=pred[frame,index,:2]
            ok = True if valid is None else bool(valid[frame,index])
            return xy if ok and np.isfinite(xy).all() else None
        targets = BODY if is_blazepose else BODY + ['shaft','hosel']
        for (swing,frame), joints in labels.items():
            if swing!=task['swing_id']:
                continue
            reliable = all(k in joints and np.isfinite(joints[k]).all() for k in ['left_shoulder','right_shoulder','left_hip','right_hip'])
            scale = np.linalg.norm((joints['left_shoulder']+joints['right_shoulder']-joints['left_hip']-joints['right_hip'])/2) if reliable else None
            if scale is not None and scale<=0:
                scale=None
            for name in targets:
                if name not in joints or not np.isfinite(joints[name]).all():
                    continue
                proxy = task['workflow_id']=='rtmw' and name in ('shaft','hosel')
                xy = point(frame,name)
                error = float(np.linalg.norm(xy-joints[name])) if xy is not None else None
                nme = error/scale if error is not None and scale is not None else None
                rows.append(dict(run_id=task['run_id'],workflow_id=task['workflow_id'],swing_id=swing,frame_index=frame,
                    target=name,coordinate_stage='exported_tracked_2d',gt_evaluable=True,prediction_available=xy is not None,
                    comparison='proxy_to_marker_diagnostic' if proxy else 'semantic_joint',error_px=error,nme=nme,
                    correct_010=int(nme is not None and nme<=.1) if scale is not None and not proxy else None,
                    angle_error_deg=None,normalization_available=scale is not None))
            if not is_blazepose and all(k in joints for k in ('shaft','hosel')):
                a,b=point(frame,'shaft'),point(frame,'hosel')
                u=joints['hosel']-joints['shaft']
                angle=None
                if a is not None and b is not None and np.linalg.norm(u)>0 and np.linalg.norm(b-a)>0:
                    angle=float(np.degrees(np.arccos(np.clip(abs(np.dot(u,b-a)/(np.linalg.norm(u)*np.linalg.norm(b-a))),0,1))))
                rows.append(dict(run_id=task['run_id'],workflow_id=task['workflow_id'],swing_id=swing,frame_index=frame,
                    target='shaft_axis',coordinate_stage='exported_tracked_2d',gt_evaluable=True,prediction_available=angle is not None,
                    comparison='undirected_axis_proxy' if task['workflow_id']=='rtmw' else 'undirected_axis_markers',
                    error_px=None,nme=None,correct_010=None,angle_error_deg=angle,normalization_available=scale is not None))
        if data is not None:
            data.close()
    if not rows:
        raise ValueError('No evaluable spatial GT matched planned tasks')
    write_csv(out/'spatial_metrics.csv', rows)
    summary=[]
    for method in sorted({r['workflow_id'] for r in rows}):
        for target in BODY+['shaft','hosel','shaft_axis']:
            use=[r for r in rows if r['workflow_id']==method and r['target']==target]
            if not use: continue
            errors=[r['error_px'] for r in use if r['error_px'] is not None]
            angles=[r['angle_error_deg'] for r in use if r['angle_error_deg'] is not None]
            pck=[r['correct_010'] for r in use if r['correct_010'] is not None]
            by_swing=defaultdict(list)
            for row in use: by_swing[row['swing_id']].append(row)
            longest=0
            for sequence in by_swing.values():
                gap=0
                for row in sorted(sequence,key=lambda r:r['frame_index']):
                    gap=0 if row['prediction_available'] else gap+1
                    longest=max(longest,gap)
            summary.append(dict(workflow_id=method,target=target,n=len(use),coverage=np.mean([r['prediction_available'] for r in use]),
                median_px=float(np.median(errors)) if errors else None,pck010=float(np.mean(pck)) if pck else None,
                median_angle_deg=float(np.median(angles)) if angles else None,comparison=use[0]['comparison'],
                axis_within10=float(np.mean([r['angle_error_deg'] is not None and r['angle_error_deg']<=10 for r in use])) if target=='shaft_axis' else None,
                longest_missing_evaluated_samples=longest,missing_scale=sum(not r['normalization_available'] for r in use)))
    write_csv(out/'spatial_summary.csv',summary)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('mode',choices=['events','spatial'])
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--runs',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--baseline',default='yolo')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    manifest=read_csv(args.data/'manifest.csv')
    tasks=read_csv(args.runs)
    if not tasks: raise ValueError('No planned tasks')
    if args.mode=='events':
        evaluate_events(manifest,read_csv(args.data/'events_gt.csv'),tasks,args.out,args.baseline)
    else:
        evaluate_spatial(manifest,read_csv(args.data/'pose_gt.csv'),tasks,args.out)


if __name__=='__main__':
    main()
