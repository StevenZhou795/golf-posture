"""Keep an approximate P7 image from silently becoming an impact score."""


def assess_impact(summary):
    if isinstance(summary.get('impact_assessment'), dict):
        return summary['impact_assessment']
    contact = summary.get('impact_contact') or {}
    method = (summary.get('phase_detection') or {}).get('method')
    backend = summary.get('pose_backend') or {}
    rtmw = isinstance(backend, dict) and backend.get('pose_backend') == 'rtmw-x-2d'
    if method == 'reviewed_indices':
        return dict(status='reviewed_checkpoint', scoring_eligible=True,
                    note='User supplied reviewed P7; no automatic physical-contact claim.')
    if contact.get('validation_version') == 2 and contact.get('contact_captured') is True:
        return dict(status='observed_contact_candidate', scoring_eligible=True,
                    contact_between=contact.get('contact_between'),
                    note='Ball transition plus directly observed clubhead within tight positional tolerance; still a frame-level candidate.')
    if contact.get('contact_captured') is False or rtmw or contact.get('validation_version') == 2:
        return dict(status=contact.get('contact_status', 'impact_not_verified'), scoring_eligible=False,
                    contact_between=contact.get('contact_between'),
                    reason='No captured contact candidate. P7 is an approximate display frame; do not grade impact posture.')
    return dict(status='legacy_unverified', scoring_eligible=None,
                note='Legacy result has no contact verification; historical scoring behavior retained.')
