"""The event engine, tested as timelines.

Each test describes what the camera sees as segments of (seconds, state), and
replays them at 30 fps through the engine. No clock, no camera, no model:
a 70-second scenario runs in milliseconds and always gives the same events.

States:
    "ok"       judged, wearing everything
    "helmet"   judged, no helmet
    "vest"     judged, no vest
    "both"     judged, neither
    "unjudged" seen but not judged (too small, cut off, outside the zone)
    "gap"      no frames at all (stream glitch or outage)
"""

from __future__ import annotations

import sys

import pytest

from ppe.config.schema import DebounceConfig
from ppe.core.types import (
    BBox,
    Detection,
    PersonAssessment,
    PPEClass,
    ViolationEvent,
    ViolationType,
)
from ppe.rules.debounce import ViolationDebouncer

FPS = 30.0
FRAME_S = 1 / FPS


@pytest.fixture(autouse=True, params=[30.0, 5.0], ids=["30fps", "5fps"])
def detection_fps(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> float:
    """Every timeline runs twice: at stream rate, and at 5 fps detection (detection.max_fps)."""
    this_module = sys.modules[__name__]
    monkeypatch.setattr(this_module, "FPS", request.param)
    monkeypatch.setattr(this_module, "FRAME_S", 1 / request.param)
    return float(request.param)


def tick() -> float:
    """Timing resolution: one frame. At 5 fps the engine cannot be more exact than 0.2 s."""
    return 1 / FPS + 1e-9


MISSING = {
    "ok": frozenset(),
    "helmet": frozenset({PPEClass.HELMET}),
    "vest": frozenset({PPEClass.VEST}),
    "both": PPEClass.ppe_items(),
    "unjudged": PPEClass.ppe_items(),
}


def assessment(state: str, track_id: int | None = 1, conf: float = 0.9) -> PersonAssessment:
    return PersonAssessment(
        person=Detection(BBox(400, 200, 500, 500), PPEClass.PERSON, conf),
        missing=MISSING[state],
        track_id=track_id,
        evaluated=state != "unjudged",
    )


class Replay:
    """Feeds a timeline to one engine and keeps the clock running across calls."""

    def __init__(self, **config: float) -> None:
        self.engine = ViolationDebouncer(DebounceConfig(**config))
        self.frame = 0
        self.events: list[ViolationEvent] = []

    @property
    def now(self) -> float:
        # Division, not frame * (1/30): 60 * (1/30) is 1.9999999999999998.
        return self.frame / FPS

    def run(self, *segments: tuple[float, str], track_id: int | None = 1) -> list[ViolationEvent]:
        fired: list[ViolationEvent] = []
        for seconds, state in segments:
            for _ in range(round(seconds * FPS)):
                if state != "gap":
                    batch = self.engine.update(self.frame, self.now, [assessment(state, track_id)])
                    fired.extend(batch)
                self.frame += 1  # time moves on during a gap, frames just do not arrive
        self.events.extend(fired)
        return fired


def types(events: list[ViolationEvent]) -> list[ViolationType]:
    return [e.type for e in events]


class TestPersistence:
    def test_a_one_frame_miss_never_fires(self) -> None:
        assert Replay().run((FRAME_S, "helmet"), (5, "ok")) == []

    def test_missing_for_just_under_the_persistence_does_not_fire(self) -> None:
        assert Replay().run((1.9, "helmet"), (5, "ok")) == []

    def test_missing_for_the_persistence_fires_once(self) -> None:
        events = Replay().run((3, "helmet"))
        assert types(events) == [ViolationType.NO_HELMET]
        assert events[0].timestamp_s == pytest.approx(2.0, abs=tick())
        assert events[0].started_at_s == 0.0

    def test_a_long_violation_is_still_one_event(self) -> None:
        assert len(Replay().run((50, "helmet"))) == 1

    def test_persistence_is_configurable(self) -> None:
        events = Replay(persistence_s=0.5).run((1, "vest"))
        assert events[0].timestamp_s == pytest.approx(0.5, abs=tick())


class TestOneEventPerViolation:
    def test_both_missing_is_one_no_ppe_event(self) -> None:
        assert types(Replay().run((5, "both"))) == [ViolationType.NO_PPE]

    def test_items_going_missing_half_a_second_apart_still_make_one_no_ppe(self) -> None:
        """The helmet is ready at 2.0 s but the vest only at 2.5 s: wait for it."""
        events = Replay().run((0.5, "helmet"), (5, "both"))
        assert types(events) == [ViolationType.NO_PPE]
        assert events[0].timestamp_s == pytest.approx(2.5, abs=tick())
        assert events[0].started_at_s == 0.0

    def test_after_no_ppe_putting_the_vest_on_adds_no_helmet_event(self) -> None:
        """The helmet was already reported as part of no_ppe."""
        assert types(Replay().run((3, "both"), (10, "helmet"))) == [ViolationType.NO_PPE]

    def test_a_second_item_going_missing_later_is_its_own_event(self) -> None:
        events = Replay().run((5, "helmet"), (5, "both"))
        assert types(events) == [ViolationType.NO_HELMET, ViolationType.NO_VEST]
        assert events[1].timestamp_s == pytest.approx(7.0, abs=tick())


class TestSeparateTimers:
    def test_a_flickering_vest_does_not_restart_the_helmet_clock(self) -> None:
        """One frame of 'no vest' in the middle of a helmet violation."""
        events = Replay().run((1, "helmet"), (FRAME_S, "both"), (6, "helmet"))
        assert types(events) == [ViolationType.NO_HELMET]
        assert events[0].started_at_s == 0.0

    def test_different_people_are_timed_independently(self) -> None:
        replay = Replay()
        replay.run((1, "helmet"), track_id=1)
        replay.run((1, "helmet"), track_id=2)
        replay.run((1.5, "helmet"), track_id=1)
        assert [e.track_id for e in replay.events] == [1]

    def test_without_a_track_id_nothing_is_timed(self) -> None:
        assert Replay().run((5, "helmet"), track_id=None) == []


class TestGaps:
    """The allowed gap (max_gap_s, default 2 s) and why it exists."""

    def test_the_phones_1_2_second_rtsp_glitch_is_bridged(self) -> None:
        """Measured on the test phone: drops of ~1.2 s after an h264 decode error."""
        events = Replay().run((1, "helmet"), (1.2, "gap"), (3, "helmet"))
        assert types(events) == [ViolationType.NO_HELMET]
        assert events[0].started_at_s == 0.0
        # It fires on the first frame after the glitch: 2.2 s since it started.
        assert events[0].timestamp_s == pytest.approx(2.2, abs=tick())

    def test_an_outage_longer_than_the_gap_starts_a_new_violation(self) -> None:
        events = Replay().run((1.5, "helmet"), (5, "gap"), (3, "helmet"))
        assert len(events) == 1
        assert events[0].started_at_s == pytest.approx(6.5, abs=tick())

    def test_unjudged_frames_are_bridged_like_a_gap(self) -> None:
        events = Replay().run((1, "helmet"), (1, "unjudged"), (1.5, "helmet"))
        assert events[0].started_at_s == 0.0

    def test_putting_the_helmet_on_briefly_does_not_end_the_violation(self) -> None:
        events = Replay(cooldown_s=0).run((3, "helmet"), (1, "ok"), (3, "helmet"))
        assert len(events) == 1

    def test_wearing_it_for_longer_than_the_gap_does_end_the_violation(self) -> None:
        events = Replay(cooldown_s=0).run((3, "helmet"), (3, "ok"), (3, "helmet"))
        assert len(events) == 2
        assert events[1].started_at_s == pytest.approx(6.0, abs=tick())

    def test_too_short_a_gap_restarts_the_clock_at_every_glitch(self) -> None:
        """The cost of too small a max_gap_s: a real violation is never reported."""
        glitchy = [(1, "helmet"), (1.2, "gap")] * 5
        assert Replay(max_gap_s=1.0).run(*glitchy) == []
        assert len(Replay(max_gap_s=2.0).run(*glitchy)) == 1


class TestCooldown:
    def test_a_repeat_within_the_cooldown_is_held_back(self) -> None:
        events = Replay().run((3, "helmet"), (5, "ok"), (10, "helmet"))
        assert len(events) == 1

    def test_a_repeat_that_outlasts_the_cooldown_is_reported_when_it_ends(self) -> None:
        events = Replay(cooldown_s=20).run((3, "helmet"), (5, "ok"), (20, "helmet"))
        assert len(events) == 2
        assert events[1].timestamp_s == pytest.approx(22.0, abs=tick())  # 2.0 + 20 s cooldown

    def test_after_the_cooldown_a_new_violation_fires_normally(self) -> None:
        events = Replay().run((3, "helmet"), (60, "ok"), (3, "helmet"))
        assert len(events) == 2


class TestEventContents:
    def test_mean_confidence_is_measured(self) -> None:
        engine = ViolationDebouncer(DebounceConfig(persistence_s=0.15))
        fired: list[ViolationEvent] = []
        for i, conf in enumerate([0.6, 0.8, 0.7, 0.9, 0.5]):
            fired += engine.update(i, i * 0.05, [assessment("helmet", conf=conf)])
        assert len(fired) == 1
        assert fired[0].mean_person_confidence == pytest.approx(0.75)  # first four frames

    def test_event_records_frames_and_start(self) -> None:
        event = Replay().run((1, "ok"), (3, "vest"))[0]
        assert event.first_frame_index == round(1 * FPS)
        assert event.started_at_s == pytest.approx(1.0, abs=tick())
        assert event.frame_index == round(3 * FPS)

    def test_same_input_same_events(self) -> None:
        timeline = [(1, "helmet"), (1.2, "gap"), (2, "both"), (3, "ok"), (4, "vest")]
        a = [(e.track_id, e.type, e.frame_index) for e in Replay(cooldown_s=0).run(*timeline)]
        b = [(e.track_id, e.type, e.frame_index) for e in Replay(cooldown_s=0).run(*timeline)]
        assert a == b and a


class TestForgetting:
    def test_people_unseen_for_forget_after_s_are_dropped(self) -> None:
        replay = Replay(forget_after_s=10)
        replay.run((1, "helmet"))
        replay.engine.prune(12.0)
        assert replay.engine.tracked_ids == frozenset()

    def test_people_still_around_are_kept(self) -> None:
        replay = Replay(forget_after_s=10)
        replay.run((1, "helmet"))
        replay.engine.prune(5.0)
        assert replay.engine.tracked_ids == {1}


class TestViolationType:
    @pytest.mark.parametrize(
        ("missing", "expected"),
        [
            ({PPEClass.HELMET}, ViolationType.NO_HELMET),
            ({PPEClass.VEST}, ViolationType.NO_VEST),
            ({PPEClass.HELMET, PPEClass.VEST}, ViolationType.NO_PPE),
        ],
    )
    def test_from_missing(self, missing: set[PPEClass], expected: ViolationType) -> None:
        assert ViolationType.from_missing(frozenset(missing)) == expected

    def test_nothing_missing_is_not_a_violation(self) -> None:
        with pytest.raises(ValueError, match="no violation type"):
            ViolationType.from_missing(frozenset())
