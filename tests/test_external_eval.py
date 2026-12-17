"""Acceptance checks for failure denominators and external annotation alignment."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks.external_eval.evaluate import evaluate_events, evaluate_spatial, load_positions, paired_ci
from benchmarks.external_eval.prepare import EVENTS, read_csv, write_csv


class ExternalEvaluationTests(unittest.TestCase):
    def test_unattempted_tasks_cannot_be_published_as_failures(self):
        with self.assertRaisesRegex(ValueError,'Unattempted'):
            evaluate_events([],[],[dict(semantic_status='planned')],Path('.'))

    def test_different_task_sets_are_rejected(self):
        tasks=[dict(run_id='r',workflow_id='yolo',config_id='c',repeat='1',swing_id='a',semantic_status='timeout'),
               dict(run_id='s',workflow_id='rtmw',config_id='c',repeat='1',swing_id='b',semantic_status='timeout')]
        with self.assertRaisesRegex(ValueError,'different planned'):
            evaluate_events([],[],tasks,Path('.'))

    def test_missing_failure_counts_and_cluster_pairing(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            manifest=[]
            labels=[]
            tasks=[]
            for i in range(3):
                pts=root/f'{i}.csv'
                write_csv(pts,[dict(frame_index=f,timestamp_ms=f*40) for f in range(20)])
                manifest.append(dict(swing_id=str(i),timestamp_path=str(pts),source_group=f'g{i//2}',complete_swing='true',golfdb_tolerance='1'))
                for e,f in zip(EVENTS,range(2,8)):
                    labels.append(dict(swing_id=str(i),event=e,status='visible',frame_lo=f,frame_hi=f))
                for method in ['yolo','rtmw']:
                    folder=root/f'{method}{i}'
                    folder.mkdir()
                    if method=='rtmw':
                        (folder/'identified_frames.json').write_text(json.dumps(dict(positions=dict(zip(EVENTS,range(2,8))))))
                    tasks.append(dict(run_id=f'{method}{i}',workflow_id=method,config_id='fixed',repeat='1',swing_id=str(i),
                                      output_path=str(folder),semantic_status='completed' if method=='rtmw' else 'timeout'))
            rows=evaluate_events(manifest,labels,tasks,root)
            table=read_csv(root/'T2_events.csv')
            yolo=next(r for r in table if r['workflow_id']=='yolo' and r['includes_p7']=='True')
            self.assertEqual(float(yolo['macro']),0)
            self.assertEqual(float(yolo['coverage']),0)
            self.assertEqual(yolo['median_error'],'')
            self.assertEqual(float(yolo['valid_sequence_rate']),0)
            ci=paired_ci(rows,'yolo',100)
            self.assertEqual(ci['rtmw']['delta_pce2'],1)
            self.assertEqual(ci['rtmw']['n_groups'],2)
            self.assertEqual(len(read_csv(root/'failure_cases.csv')),3)

    def test_interval_error_unobservable_and_out_of_range(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            write_csv(root/'pts.csv',[dict(frame_index=i,timestamp_ms=i*30) for i in range(20)])
            (root/'identified_frames.json').write_text(json.dumps(dict(frames=[dict(position='p1',frame_index=4),dict(position='p2',frame_index=999)])))
            manifest=[dict(swing_id='s',timestamp_path=str(root/'pts.csv'),source_group='g',complete_swing='false',golfdb_tolerance='2')]
            labels=[dict(swing_id='s',event=e,status=status,frame_lo=3,frame_hi=5) for e,status in [('p1','visible'),('p2','visible'),('p3','unobservable')]]
            tasks=[dict(run_id='x',workflow_id='yolo',config_id='c',repeat='1',swing_id='s',output_path=str(root),semantic_status='completed')]
            rows=evaluate_events(manifest,labels,tasks,root)
            self.assertEqual(len(rows),2)
            self.assertEqual(rows[0]['error_frames'],0)
            self.assertIsNone(rows[1]['error_frames'])

    def test_proxy_is_not_scored_as_exact_marker(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            names=['left_shoulder','right_shoulder','left_hip','right_hip','shaft','hosel']
            xy=np.array([[[0,0],[2,0],[0,4],[2,4],[3,0],[4,0]]],float)
            np.savez(root/'x_3d.npz',joints=names,keypoints_2d=xy,keypoints_2d_valid=np.ones((1,6),bool))
            gt=[dict(swing_id='s',frame_index=0,joint_name=n,x_px=xy[0,i,0],y_px=xy[0,i,1],visibility='projected_mocap') for i,n in enumerate(names)]
            tasks=[dict(run_id='r',workflow_id='rtmw',swing_id='s',output_path=str(root))]
            evaluate_spatial([],gt,tasks,root)
            table=read_csv(root/'spatial_metrics.csv')
            self.assertEqual(next(r for r in table if r['target']=='shaft')['correct_010'],'')
            self.assertEqual(float(next(r for r in table if r['target']=='shaft_axis')['angle_error_deg']),0)

    def test_blazepose_spatial_body_only_and_ankle_mapping(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            bp_names=['nose','left_shoulder','right_shoulder','left_hip','right_hip','left_ankle','right_ankle']
            xy=np.array([[[1,1],[0,0],[2,0],[0,4],[2,4],[0,8],[np.nan,np.nan]]],float)
            np.savez(root/'s_pose.npz',joints=bp_names,image_2d=xy)
            gt_names=['left_shoulder','right_shoulder','left_hip','right_hip','left_foot','right_foot','shaft','hosel']
            gt_xy=[(0,0),(2,0),(0,4),(2,4),(0,8),(2,8),(3,0),(4,0)]
            gt=[dict(swing_id='s',frame_index=0,joint_name=n,x_px=x,y_px=y,visibility='projected_mocap') for n,(x,y) in zip(gt_names,gt_xy)]
            tasks=[dict(run_id='b',workflow_id='blazepose',swing_id='s',output_path=str(root))]
            evaluate_spatial([],gt,tasks,root)
            table=read_csv(root/'spatial_metrics.csv')
            targets={r['target']:r for r in table}
            self.assertNotIn('shaft',targets)
            self.assertNotIn('hosel',targets)
            self.assertNotIn('shaft_axis',targets)
            self.assertEqual(float(targets['left_foot']['error_px']),0.0)
            self.assertEqual(targets['left_foot']['correct_010'],'1')
            self.assertEqual(targets['right_foot']['prediction_available'],'False')
            self.assertEqual(targets['right_foot']['correct_010'],'0')

    def test_position_selection_ablation_switches(self):
        from golf_workflows.position_selection import select_positions
        n = 40
        poses = np.zeros((n, 19, 3), dtype=float)
        # Pelvis/thorax vertical torso
        poses[:, 8, :] = [0.0, 0.5, 0.0]
        # Left arm (11 shoulder, 12 elbow, 13 wrist) moving up during backswing (5->20) and down (20->30) and up (30->39)
        poses[:, 11, :] = [-0.2, 0.5, 0.0]
        poses[:, 14, :] = [0.2, 0.5, 0.0]
        t = np.linspace(0, 1, n)
        # Simple smooth wrist trajectory
        wrist_y = np.concatenate([
            np.linspace(0.0, 0.0, 6),
            np.linspace(0.0, 0.9, 15)[1:],
            np.linspace(0.9, 0.0, 11)[1:],
            np.linspace(0.0, 0.9, 11)[1:],
        ])
        poses[:, 13, 0] = -0.1
        poses[:, 13, 1] = wrist_y
        poses[:, 12, :] = (poses[:, 11, :] + poses[:, 13, :]) / 2.0
        poses[:, 15, :] = (poses[:, 14, :] + poses[:, 13, :]) / 2.0
        poses[:, 16, :] = poses[:, 13, :]
        # Shaft (17) and clubhead (18) horizontal at frames 10, 26, 33
        poses[:, 17, :] = poses[:, 13, :]
        poses[:, 18, :] = poses[:, 13, :] + np.array([0.0, -0.5, 0.0])
        for f in (10, 26, 33):
            poses[f, 18, :] = poses[f, 17, :] + np.array([0.5, 0.0, 0.0])
        observed = np.ones(n, dtype=bool)
        pos_full, det_full = select_positions(poses, 5, 20, 30, lead='left', club_observed=observed)
        pos_no_club, det_no_club = select_positions(poses, 5, 20, 30, lead='left', club_observed=observed, use_club_cues=False)
        pos_indep, det_indep = select_positions(poses, 5, 20, 30, lead='left', club_observed=observed, independent_selection=True)
        self.assertEqual(det_full['method'], 'joint_dp')
        self.assertFalse(det_no_club.get('ablation_use_club_cues', True))
        for k in ('p2', 'p6', 'p8'):
            if pos_no_club[k] is not None:
                self.assertEqual(det_no_club['sources'][k], 'lead_arm_progress')
        self.assertEqual(det_indep['method'], 'independent_argmin')
        self.assertTrue(det_indep.get('ablation_independent_selection'))
        self.assertEqual(pos_indep['p1'], 5)
        self.assertEqual(pos_indep['p4'], 20)
        self.assertEqual(pos_indep['p7'], 30)

    def test_p7_change_breakdown_counts(self):
        from benchmarks.external_eval.ablate import compute_p7_change_breakdown
        full_rows = [
            {'swing_id': 's1', 'event': 'p7', 'predicted_frame': 20, 'error_frames': 0.0},  # improved: 3 -> 0 (gained @1, @2)
            {'swing_id': 's2', 'event': 'p7', 'predicted_frame': 22, 'error_frames': 4.0},  # worsened: 1 -> 4 (lost @1, @2)
            {'swing_id': 's3', 'event': 'p7', 'predicted_frame': 25, 'error_frames': 1.0},  # changed frame, same error: 1 -> 1
            {'swing_id': 's4', 'event': 'p7', 'predicted_frame': 30, 'error_frames': 1.0},  # unchanged frame
            {'swing_id': 's5', 'event': 'p7', 'predicted_frame': 40, 'error_frames': 0.0},  # not triggered
        ]
        no_rows = [
            {'swing_id': 's1', 'event': 'p7', 'predicted_frame': 17, 'error_frames': 3.0},
            {'swing_id': 's2', 'event': 'p7', 'predicted_frame': 19, 'error_frames': 1.0},
            {'swing_id': 's3', 'event': 'p7', 'predicted_frame': 23, 'error_frames': 1.0},
            {'swing_id': 's4', 'event': 'p7', 'predicted_frame': 30, 'error_frames': 1.0},
            {'swing_id': 's5', 'event': 'p7', 'predicted_frame': 40, 'error_frames': 0.0},
        ]
        res = {r['scope']: r for r in compute_p7_change_breakdown(full_rows, no_rows, {'s1', 's2', 's3', 's4'})}
        trig = res['triggered_subset']
        self.assertEqual((trig['n_swings'], trig['n_frame_changed'], trig['n_frame_unchanged']), (4, 3, 1))
        self.assertEqual((trig['improved_count'], trig['worsened_count'], trig['changed_same_error_count']), (1, 1, 1))
        self.assertEqual((trig['gained_pce1'], trig['lost_pce1'], trig['gained_pce2'], trig['lost_pce2']), (1, 1, 1, 1))
        self.assertEqual((trig['max_improvement_frames'], trig['max_worsening_frames']), (3.0, 3.0))
        chg = res['frame_changed_only']
        self.assertEqual(chg['n_swings'], 3)


if __name__=='__main__': unittest.main()
