"""Should this door open? Judged frame by frame, then held for a second.

The rule is positive, never "no violation found":

    exactly ONE person stands in the gate zone (judged by where their feet
    are), fully visible, and person, helmet and vest are EACH detected at
    >= gate_policy.min_confidence -- continuously for gate_policy.hold_s.

Every other situation is a reason not to open. ``min_confidence`` (0.6) is
deliberately stricter than the alert threshold (0.25): a missed alert costs a
notification, a wrong OPEN lets someone through a door.

Pure, like ``ppe.rules``: no camera, no network, no clock. Time comes in with
each frame, so every case is a plain unit test.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ppe.config.schema import GatePolicyConfig
from ppe.core.types import PersonAssessment, PPEClass
from ppe.rules.zones import anchor_point, point_in_polygon

Zone = Sequence[tuple[float, float]]
FEET = "bottom_centre"


@dataclass(frozen=True, slots=True)
class FrameVerdict:
    """One frame's answer: does it count toward opening, and if not, why not."""

    ok: bool
    reason: str
    people: int
    person: PersonAssessment | None = None
    person_conf: float | None = None
    helmet_conf: float | None = None
    vest_conf: float | None = None


def people_in_zone(
    assessments: Sequence[PersonAssessment],
    zone: Zone,
    frame_size: tuple[int, int],
    min_person: float,
) -> list[PersonAssessment]:
    """Everyone whose feet are in the zone. The zone is in fractions of the frame."""
    width, height = frame_size
    polygon = [(x * width, y * height) for x, y in zone]
    return [
        a
        for a in assessments
        if a.person.confidence >= min_person
        and point_in_polygon(anchor_point(a.person.box, FEET), polygon)
    ]


def judge_frame(
    assessments: Sequence[PersonAssessment],
    zone: Zone,
    frame_size: tuple[int, int],
    policy: GatePolicyConfig,
    min_person_to_count: float,
) -> FrameVerdict:
    """Judge one detection frame.

    ``min_person_to_count`` is the (lower) alert threshold for *counting*
    people: a faint second person still counts as a second person. Counting
    generously only ever makes the gate deny more, which is the safe side.
    """
    inside = people_in_zone(assessments, zone, frame_size, min_person_to_count)
    if not inside:
        return FrameVerdict(False, "no person in the gate zone", 0)
    if len(inside) > 1:
        return FrameVerdict(
            False, f"{len(inside)} people in the gate zone (one at a time)", len(inside)
        )

    person = inside[0]
    helmet = person.matches.get(PPEClass.HELMET)
    vest = person.matches.get(PPEClass.VEST)
    confs = {
        "person_conf": person.person.confidence,
        "helmet_conf": helmet.item.confidence if helmet else None,
        "vest_conf": vest.item.confidence if vest else None,
    }
    floor = policy.min_confidence

    def no(reason: str) -> FrameVerdict:
        return FrameVerdict(False, reason, 1, person, **confs)

    if not person.evaluated:
        reason = person.skip_reason.value if person.skip_reason else "not judged"
        return no(f"person not fully visible ({reason})")
    if person.person.confidence < floor:
        return no(f"person confidence {person.person.confidence:.2f} < {floor:.2f}")
    for name, match in (("helmet", helmet), ("vest", vest)):
        if match is None:
            return no(f"{name} not detected")
        if match.item.confidence < floor:
            return no(f"{name} confidence {match.item.confidence:.2f} < {floor:.2f}")
    return FrameVerdict(True, "helmet and vest confirmed", 1, person, **confs)


class HoldTimer:
    """All checks must pass continuously for ``hold_s``. Any failing frame resets it."""

    def __init__(self, hold_s: float) -> None:
        self.hold_s = hold_s
        self.since: float | None = None
        self.last: FrameVerdict | None = None

    def feed(self, verdict: FrameVerdict, timestamp_s: float) -> bool:
        """True once the checks have held for ``hold_s``."""
        self.last = verdict
        if not verdict.ok:
            self.since = None
            return False
        if self.since is None:
            self.since = timestamp_s
        return timestamp_s - self.since >= self.hold_s
