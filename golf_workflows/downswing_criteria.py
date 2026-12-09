"""Supplementary P5/P6 checks; separate identification from movement quality.

Thresholds below are explicit engineering heuristics, not HackMotion limits.
Only observed joints support quality scores. A bounding box cannot measure a
clubface normal, wrist flexion, pressure transfer or a calibrated swing plane.
"""
import numpy as np
import json
from pathlib import Path

SOURCE = 'https://hackmotion.com/golf-swing-positions/'
LIMITS = dict(rotation_onset_deg=5., hand_onset_torso=.10, sustain_frames=2,
              sequence_late_ms=100., arm_separation_free_torso=.10,
              arm_separation_zero_torso=.40, plane_free_deg=10., plane_zero_deg=30.)


def _unavailable(reason):
    return dict(status='unavailable', score=None, reason=reason)


def _onset(signal, good, start, stop, threshold):
    for frame in range(start + 1, stop):
        if good[frame:frame + 2].all() and (signal[frame:frame + 2] >= threshold).all():
            return frame
    return None


def from_folder(folder):
    """Never infer transition dynamics from an exported set of ten stills."""
    folder = Path(folder)
    saved = folder / 'downswing_criteria.json'
    summaries, arrays = sorted(folder.glob('*_3d.json')), sorted(folder.glob('*_3d.npz'))
    if summaries and arrays:
        summary = json.loads(summaries[0].read_text(encoding='utf-8'))
        with np.load(arrays[0]) as data:
            if 'keypoints_2d_valid' in data and 'keypoints_3d' in data:
                return evaluate_downswing(data['keypoints_3d'], data['keypoints_2d_valid'], summary)
    if saved.is_file():
        return json.loads(saved.read_text(encoding='utf-8'))
    return dict(version=1, affects_pose_score=False, status='unavailable',
                reason='Full sequence and original observation mask required; ten stills cannot measure initiation timing.')


def evaluate_downswing(poses, valid, summary, reference_plane_normal=None):
    """Full-sequence checks for export and scoring, using GolfPose joint order.

    `valid` is the observation mask, never the filled-joint mask. Scores are
    independent diagnostic heuristics; they do not alter the 14-angle score.
    """
    result = dict(version=1, source=SOURCE, thresholds=LIMITS.copy(),
                  affects_pose_score=False, identification={}, criteria={})
    criteria = result['criteria']
    criteria.update(lower_body_sequence=_unavailable('Full observed transition required.'),
                    arms_connected=_unavailable('Observed shoulders, elbows and torso required.'),
                    club_on_plane=_unavailable('No calibrated reference swing plane supplied.'),
                    p6_clubface=_unavailable('No clubface normal or calibrated clubface observation; boxes are insufficient.'))
    positions = summary.get('positions') or {}
    phases = summary.get('phases') or {}
    top = positions.get('p4', phases.get('top'))
    p5, p6 = positions.get('p5'), positions.get('p6')
    impact = positions.get('p7', phases.get('impact'))
    if any(f is None for f in (top, p5, p6, impact)) or not (0 <= top < p5 < p6 < impact < len(poses)):
        result['identification']['status'] = 'invalid_or_missing_downswing_order'
        return result
    poses, valid = np.asarray(poses), np.asarray(valid, dtype=bool)
    valid = valid & np.isfinite(poses).all(axis=-1)
    selection = summary.get('checkpoint_selection') or {}
    identifier = selection.get('downswing_identification') or {}
    result['identification'] = dict(p5_interval=[int(top), int(p6)],
        interval_definition='P4 to P6; P6 is the end boundary',
        p5_representative_frame=int(p5), p6_frame=int(p6),
        p6_source=(selection.get('position_sources') or {}).get('p6'),
        p6_status=identifier.get('p6_status', 'not_verified'),
        note='P5 is an interval; its single thumbnail uses descending lead-arm parallel. Estimated P6 is not confirmed shaft-parallel.')
    frames = np.arange(top, p6 + 1)
    core = [0, 8, 11, 14, 1, 4, 13, 16]
    good = valid[:, core].all(axis=1)
    torso = np.linalg.norm(poses[:, 8] - poses[:, 0], axis=1)
    scale = float(np.median(torso[frames]))
    if not np.isfinite(scale) or scale < 1e-8:
        return result

    # Thorax-relative hands avoid mistaking whole-body translation for arm onset.
    hands = (poses[:, 13] + poses[:, 16]) / 2 - poses[:, 8]
    hip = poses[:, 4] - poses[:, 1]
    shoulder = poses[:, 11] - poses[:, 14]
    if good[frames].all() and good[impact] and np.isfinite(summary.get('fps', np.nan)) and summary['fps'] > 0:
        yaw = []
        for vector in (hip, shoulder):
            horizontal_length = np.linalg.norm(vector[frames][:, [0, 2]], axis=1)
            if (horizontal_length < .1 * scale).any():
                yaw = []
                break
            # Work only in this finite interval; NaNs outside it must not poison unwrap.
            angle = np.degrees(np.unwrap(np.arctan2(vector[top:impact + 1, 2], vector[top:impact + 1, 0])))
            direction = np.sign(angle[-1] - angle[0])
            signed = np.full(len(poses), np.nan)
            signed[top:impact + 1] = direction * (angle - angle[0])
            yaw.append(signed)
        if len(yaw) == 2:
            onset = [_onset(s, good, top, p6, LIMITS['rotation_onset_deg']) for s in yaw]
            hand_motion = np.linalg.norm(hands - hands[top], axis=1) / scale
            onset.append(_onset(hand_motion, good, top, p6, LIMITS['hand_onset_torso']))
            if all(f is not None for f in onset):
                lag = 1000 * max(onset[0] - onset[1], onset[0] - onset[2]) / summary['fps']
                score = 100 * np.clip(1 - max(0., lag) / LIMITS['sequence_late_ms'], 0, 1)
                tied = onset[0] == onset[1] or onset[0] == onset[2]
                criteria['lower_body_sequence'] = dict(
                    status='temporal_resolution_limited' if tied else 'kinematic_proxy',
                    score=None if tied else round(float(score), 1),
                    hip_onset_frame=onset[0], chest_onset_frame=onset[1], hands_onset_frame=onset[2],
                    hip_lateness_ms=round(float(lag), 1),
                    note='Relative to P4 only; same-frame onsets cannot establish who initiated first. Cannot infer pre-P4 initiation, force, pressure or weight transfer.')

    # Both upper arms: distance from elbow to the thorax-root segment, in torso units.
    arm_joints = [0, 8, 11, 12, 14, 15]
    if valid[frames][:, arm_joints].all():
        root, chest = poses[frames, 0], poses[frames, 8]
        axis = chest - root
        length2 = (axis * axis).sum(axis=1)
        if (length2 > 1e-8).all():
            growth = []
            for elbow in (12, 15):
                offset = poses[frames, elbow] - root
                t = np.clip((offset * axis).sum(axis=1) / length2, 0, 1)
                distance = np.linalg.norm(offset - t[:, None] * axis, axis=1) / scale
                growth.append(max(0., float(np.max(distance) - distance[0])))
            increase = max(growth)
            score = 100 * np.clip((LIMITS['arm_separation_zero_torso'] - increase)
                                  / (LIMITS['arm_separation_zero_torso'] - LIMITS['arm_separation_free_torso']), 0, 1)
            criteria['arms_connected'] = dict(status='kinematic_proxy', score=round(float(score), 1),
                max_elbow_separation_growth_torso=round(increase, 4),
                note='Elbow-to-torso separation proxy; does not measure contact or hand forward motion.')

    if reference_plane_normal is not None:
        normal = np.asarray(reference_plane_normal, dtype=float)
        length = np.linalg.norm(normal)
        shaft = poses[frames, 18] - poses[frames, 17]
        shaft_length = np.linalg.norm(shaft, axis=1)
        if normal.shape == (3,) and np.isfinite(normal).all() and length > 1e-8:
            usable = valid[frames][:, [17, 18]].all(axis=1) & (shaft_length > 1e-8)
            if usable.all():
                deviation = np.degrees(np.arcsin(np.clip(np.abs(shaft @ (normal / length)) / shaft_length, 0, 1)))
                error = float(np.percentile(deviation, 90))
                score = 100 * np.clip((LIMITS['plane_zero_deg'] - error)
                                      / (LIMITS['plane_zero_deg'] - LIMITS['plane_free_deg']), 0, 1)
                criteria['club_on_plane'] = dict(status='reference_plane_proxy', score=round(float(score), 1),
                    p90_deviation_deg=round(error, 2),
                    note='Requires an externally calibrated plane in the same coordinates; proxy shaft points are not calibrated club markers.')
    return result
