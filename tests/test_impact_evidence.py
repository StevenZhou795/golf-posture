import unittest

from golf_workflows.impact_evidence import assess_impact


class ImpactEvidenceTests(unittest.TestCase):
    def test_departure_or_legacy_proximity_does_not_confirm_rtmw_contact(self):
        summary = dict(pose_backend=dict(pose_backend='rtmw-x-2d'),
                       impact_contact=dict(contact_captured=True))
        self.assertFalse(assess_impact(summary)['scoring_eligible'])
        summary['impact_contact'] = dict(contact_captured=False, contact_between=[38,39])
        self.assertFalse(assess_impact(summary)['scoring_eligible'])

    def test_strict_observed_contact_candidate_can_be_scored(self):
        result = assess_impact(dict(impact_contact=dict(validation_version=2, contact_captured=True)))
        self.assertTrue(result['scoring_eligible'])
        self.assertEqual(result['status'], 'observed_contact_candidate')

    def test_reviewed_checkpoint_is_explicit(self):
        result = assess_impact(dict(phase_detection=dict(method='reviewed_indices')))
        self.assertEqual(result['status'], 'reviewed_checkpoint')
        self.assertTrue(result['scoring_eligible'])
