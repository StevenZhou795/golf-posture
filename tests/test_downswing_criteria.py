import unittest
import numpy as np

from golf_workflows.downswing_criteria import evaluate_downswing
from golf_workflows.position_selection import select_positions
from test_position_selection import follow_through


def transition():
    poses = np.zeros((12, 19, 3))
    poses[:, 0] = [0, .5, 0]
    poses[:, 8] = [0, 0, 0]
    for f in range(12):
        for left, right, onset, y in ((4, 1, 2, .5), (11, 14, 4, 0)):
            angle = np.radians(10 * max(0, f - onset))
            vector = .2 * np.array([np.cos(angle), 0, np.sin(angle)])
            poses[f, left] = vector + [0, y, 0]
            poses[f, right] = -vector + [0, y, 0]
        poses[f, 13] = [.1 + .03 * max(0, f - 4), .2, 0]
        poses[f, 16] = poses[f, 13]
    poses[:, 12] = [.1, .2, 0]
    poses[:, 15] = [-.1, .2, 0]
    poses[:, 18] = [1, 0, 0]
    summary = dict(fps=30, positions=dict(p4=2, p5=5, p6=8, p7=10),
                   checkpoint_selection=dict(position_sources=dict(p6='lead_arm_progress')))
    return poses, np.ones((12, 19), bool), summary


class DownswingCriteriaTests(unittest.TestCase):
    def test_interval_and_quality_are_independent(self):
        poses, valid, summary = transition()
        result = evaluate_downswing(poses, valid, summary)
        self.assertEqual(result['identification']['p5_interval'], [2, 8])
        self.assertEqual(result['criteria']['lower_body_sequence']['score'], 100)
        self.assertEqual(result['criteria']['arms_connected']['score'], 100)
        self.assertIsNone(result['criteria']['club_on_plane']['score'])
        self.assertIsNone(result['criteria']['p6_clubface']['score'])
        self.assertFalse(result['affects_pose_score'])

    def test_arm_push_reduces_quality_without_relabelling_position(self):
        poses, valid, summary = transition()
        poses[5:9, 15, 0] -= .3
        result = evaluate_downswing(poses, valid, summary)
        self.assertEqual(result['criteria']['arms_connected']['score'], 0)
        self.assertEqual(result['identification']['p5_representative_frame'], 5)

    def test_missing_joints_are_not_filled_evidence(self):
        poses, valid, summary = transition()
        valid[5, [12, 1]] = False
        result = evaluate_downswing(poses, valid, summary)
        self.assertIsNone(result['criteria']['lower_body_sequence']['score'])
        self.assertIsNone(result['criteria']['arms_connected']['score'])

    def test_same_frame_onset_does_not_prove_lower_body_initiation(self):
        poses, valid, summary = transition()
        # Make the shoulders turn with the hips at frame 3.
        poses[:, 11] = poses[:, 4] - [0, .5, 0]
        poses[:, 14] = poses[:, 1] - [0, .5, 0]
        result = evaluate_downswing(poses, valid, summary)
        self.assertEqual(result['criteria']['lower_body_sequence']['status'], 'temporal_resolution_limited')
        self.assertIsNone(result['criteria']['lower_body_sequence']['score'])

    def test_plane_requires_explicit_reference_and_observed_shaft(self):
        poses, valid, summary = transition()
        result = evaluate_downswing(poses, valid, summary, reference_plane_normal=[0, 1, 0])
        self.assertEqual(result['criteria']['club_on_plane']['score'], 100)
        valid[6, 17] = False
        result = evaluate_downswing(poses, valid, summary, reference_plane_normal=[0, 1, 0])
        self.assertIsNone(result['criteria']['club_on_plane']['score'])

    def test_bad_order_is_not_a_valid_interval(self):
        poses, valid, summary = transition()
        summary['positions']['p6'] = 5
        result = evaluate_downswing(poses, valid, summary)
        self.assertEqual(result['identification']['status'], 'invalid_or_missing_downswing_order')

    def test_unseen_horizontal_prediction_cannot_confirm_p6(self):
        poses, _ = follow_through()
        poses[11:20, 18] = poses[11:20, 17] + [1, .7, 0]
        # Parallel at the top and at a missing frame are not observed P6.
        poses[11, 18] = poses[11, 17] + [1, 0, 0]
        poses[16, 18] = poses[16, 17] + [1, 0, 0]
        observed = np.ones(50, dtype=bool)
        observed[16] = False
        positions, details = select_positions(poses, 0, 10, 20, club_observed=observed)
        self.assertEqual(details['sources']['p6'], 'lead_arm_progress')
        self.assertEqual(details['downswing_identification']['p6_status'], 'estimated_checkpoint')
        self.assertLess(positions['p5'], positions['p6'])
        self.assertGreater(positions['p6'], 11)
