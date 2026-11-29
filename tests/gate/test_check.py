"""The gate rule, frame by frame: positive confirmation only, then a 1 s hold."""

from __future__ import annotations

import pytest

from ppe.config.schema import AppConfig, GatePolicyConfig
from ppe.core.types import BBox, Detection, PersonAssessment, PPEClass
from ppe.gate.check import HoldTimer, judge_frame
from ppe.rules.association import associate

FRAME = (640, 480)
WHOLE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
LEFT_HALF = [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)]
POLICY = GatePolicyConfig(min_confidence=0.6)
MIN_PERSON = AppConfig().association.min_person_confidence


def worker(
    x: float = 280, conf: float = 0.9, helmet: float | None = 0.8, vest: float | None = 0.8
) -> list[Detection]:
    """A person 80x240 px at x, with optional helmet (head) and vest (torso) detections."""
    box = BBox(x, 120, x + 80, 360)
    found = [Detection(box, PPEClass.PERSON, conf)]
    if helmet is not None:
        found.append(Detection(BBox.from_cxcywh(x + 40, 150, 30, 22), PPEClass.HELMET, helmet))
    if vest is not None:
        found.append(Detection(BBox.from_cxcywh(x + 40, 220, 55, 70), PPEClass.VEST, vest))
    return found


def assess(*detections: Detection) -> list[PersonAssessment]:
    return associate(list(detections), AppConfig().association, FRAME)


def judge(assessments: list[PersonAssessment], zone: list[tuple[float, float]] = WHOLE) -> object:
    return judge_frame(assessments, zone, FRAME, POLICY, MIN_PERSON)


class TestOneFrame:
    def test_one_person_with_helmet_and_vest_passes(self) -> None:
        verdict = judge(assess(*worker()))
        assert verdict.ok and verdict.people == 1
        assert (verdict.helmet_conf, verdict.vest_conf) == (0.8, 0.8)

    def test_helmet_only_fails_on_the_vest(self) -> None:
        verdict = judge(assess(*worker(vest=None)))
        assert not verdict.ok and verdict.reason == "vest not detected"

    def test_no_ppe_fails(self) -> None:
        verdict = judge(assess(*worker(helmet=None, vest=None)))
        assert not verdict.ok and verdict.reason == "helmet not detected"

    def test_a_weak_detection_is_not_enough_even_though_it_raises_no_alert(self) -> None:
        """0.45 passes the 0.25 alert threshold (no violation) but not the gate's 0.6."""
        assessments = assess(*worker(vest=0.45))
        assert not assessments[0].missing  # no violation by the alert rules...
        verdict = judge(assessments)
        assert (
            not verdict.ok and verdict.reason == "vest confidence 0.45 < 0.60"
        )  # ...still no entry

    def test_an_unsure_person_fails(self) -> None:
        verdict = judge(assess(*worker(conf=0.5)))
        assert not verdict.ok and verdict.reason == "person confidence 0.50 < 0.60"

    def test_nobody_fails(self) -> None:
        verdict = judge([])
        assert (
            not verdict.ok
            and verdict.people == 0
            and verdict.reason == "no person in the gate zone"
        )

    def test_two_people_fail_even_if_both_are_compliant(self) -> None:
        verdict = judge(assess(*worker(x=100), *worker(x=400)))
        assert not verdict.ok and verdict.people == 2
        assert verdict.reason == "2 people in the gate zone (one at a time)"

    def test_a_faint_second_person_still_counts(self) -> None:
        """Counting uses the lower alert threshold: fail-secure."""
        verdict = judge(assess(*worker(x=100), *worker(x=400, conf=0.4)))
        assert verdict.people == 2 and not verdict.ok

    def test_only_people_standing_in_the_zone_count(self) -> None:
        # One compliant worker on the left (in the zone), a second on the right (outside it).
        verdict = judge(assess(*worker(x=100), *worker(x=450)), zone=LEFT_HALF)
        assert verdict.ok and verdict.people == 1

    def test_someone_cut_off_by_the_frame_edge_is_not_judged_so_fails(self) -> None:
        cut = [Detection(BBox(280, 0, 360, 240), PPEClass.PERSON, 0.9)]
        verdict = judge(assess(*cut))
        assert not verdict.ok and verdict.reason.startswith("person not fully visible")


class TestHold:
    def test_opens_only_after_a_continuous_second(self) -> None:
        hold, ok = HoldTimer(1.0), judge(assess(*worker()))
        assert [hold.feed(ok, t / 10) for t in range(11)] == [False] * 10 + [True]

    def test_one_failing_frame_resets_the_clock(self) -> None:
        hold = HoldTimer(1.0)
        ok, bad = judge(assess(*worker())), judge(assess(*worker(vest=None)))
        for t in range(9):
            assert not hold.feed(ok, t / 10)  # 0.0 - 0.8 s
        assert not hold.feed(bad, 0.9)  # the vest flickers out
        results = [hold.feed(ok, t / 10) for t in range(10, 21)]
        assert results.index(True) == 10  # a full second again, from 1.0 s: opens at 2.0 s

    @pytest.mark.parametrize("pattern", [[True, False], [True, True, False], [True] * 8 + [False]])
    def test_flickering_never_opens(self, pattern: list[bool]) -> None:
        hold = HoldTimer(1.0)
        ok, bad = judge(assess(*worker())), judge(assess(*worker(vest=None)))
        frames = (pattern * 20)[:50]
        assert not any(hold.feed(ok if good else bad, i / 10) for i, good in enumerate(frames))
