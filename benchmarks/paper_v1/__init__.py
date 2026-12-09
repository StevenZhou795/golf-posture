"""P0-3 full-resolution P1-P10 and T6 impact-evidence evaluation package."""

from __future__ import annotations

EVENTS_10: tuple[str, ...] = ("p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10")
DYNAMIC_EVENTS_9: tuple[str, ...] = ("p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10")
VALID_EVENT_STATUSES: tuple[str, ...] = ("visible", "between_frames", "absent", "unobservable")
VALID_P7_GT_STATUSES: tuple[str, ...] = ("captured_candidate", "between_frames", "unobservable", "absent")
WORKFLOWS: tuple[str, ...] = ("yolo", "golfpose", "blazepose", "rtmw")
