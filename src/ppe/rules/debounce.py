"""The event engine: turns per-frame verdicts into events worth sending.

The detector looks at one frame at a time and flickers: a vest seen in frame
10 can be missed in frame 11 and found again in frame 12. Reporting every
frame would bury a supervisor in alerts. This module decides when "missing in
this frame" has lasted long enough, and been clear enough, to be an event.

How it works, in four rules:

1. **One timer per person per item.** Person #4's helmet and person #4's vest
   are timed separately, so a flickering vest cannot restart the helmet clock.
2. **Persistence.** An item becomes reportable once it has been missing for
   ``persistence_s`` (default 2 s).
3. **Gap tolerance.** A violation only ends once the evidence for it has gone
   quiet for longer than ``max_gap_s`` (default 2 s). "Quiet" means the item
   was seen, the person was not judged, or no frames arrived at all (a stream
   glitch). Shorter quiet spells are bridged.
4. **No spam.** Each item is reported at most once per violation, and not
   again for the same person within ``cooldown_s``. If both items are missing
   they are reported together as one ``no_ppe`` event.

It stays a pure state machine: no clock (time comes in as ``timestamp_s``),
no I/O (it returns events; something else sends them). A test can replay ten
minutes of footage in a millisecond, and the same input always gives the same
events.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from ppe.config.schema import DebounceConfig
from ppe.core.types import PersonAssessment, PPEClass, ViolationEvent


@dataclass(slots=True)
class ItemTimer:
    """The clock for one person's one item, e.g. "person #4's helmet"."""

    # When the current violation began. None means "no violation in progress".
    started_at: float | None = None
    started_frame: int = 0
    # The last moment the item was actually seen missing. The gap rule is
    # measured from here.
    last_missing_at: float = 0.0
    missing_frames: int = 0
    confidence_sum: float = 0.0
    # Already included in an event during this violation?
    reported: bool = False
    # When it was last reported. Survives the violation ending: it is what
    # the cooldown is measured from.
    last_reported_at: float | None = None

    def active(self, now: float, max_gap_s: float) -> bool:
        """Is a violation in progress (missing recently enough to still count)?"""
        return self.started_at is not None and now - self.last_missing_at <= max_gap_s

    def duration(self) -> float:
        """How long this violation has been going, first to latest missing frame."""
        return 0.0 if self.started_at is None else self.last_missing_at - self.started_at

    def in_cooldown(self, now: float, cooldown_s: float) -> bool:
        return self.last_reported_at is not None and now - self.last_reported_at < cooldown_s

    def end(self) -> None:
        """The violation is over. Keep only the cooldown clock."""
        self.started_at = None
        self.missing_frames = 0
        self.confidence_sum = 0.0
        self.reported = False


@dataclass(slots=True)
class TrackState:
    """Everything remembered about one tracked person."""

    track_id: int
    last_seen_at: float
    timers: dict[PPEClass, ItemTimer] = field(
        default_factory=lambda: {item: ItemTimer() for item in PPEClass.ppe_items()}
    )


@dataclass(slots=True)
class ViolationDebouncer:
    """Feed it every frame's assessments; it returns the events that fired."""

    config: DebounceConfig
    _states: dict[int, TrackState] = field(default_factory=dict, init=False)

    def update(
        self,
        frame_index: int,
        timestamp_s: float,
        assessments: Sequence[PersonAssessment],
    ) -> list[ViolationEvent]:
        """Advance one frame and return any events that fired on it."""
        events: list[ViolationEvent] = []
        now = timestamp_s

        for assessment in assessments:
            # Without a track id we cannot tell this person from the next one,
            # so there is nothing to time.
            if assessment.track_id is None:
                continue

            state = self._states.get(assessment.track_id)
            if state is None:
                state = TrackState(track_id=assessment.track_id, last_seen_at=now)
                self._states[assessment.track_id] = state
            state.last_seen_at = now

            # A person we could not judge (too small, cut off, outside the work
            # area) gives no evidence either way. Skip them: their timers are
            # neither extended nor reset, and the gap rule decides later.
            if not assessment.evaluated:
                continue

            for item, timer in state.timers.items():
                # Rule 3: if the evidence has been quiet too long, the previous
                # violation is over and anything from now on is a new one.
                if timer.started_at is not None and not timer.active(now, self.config.max_gap_s):
                    timer.end()

                if item in assessment.missing:
                    if timer.started_at is None:
                        timer.started_at = now
                        timer.started_frame = frame_index
                    timer.last_missing_at = now
                    timer.missing_frames += 1
                    timer.confidence_sum += assessment.person.confidence

            event = self._maybe_fire(state, assessment, frame_index, now)
            if event is not None:
                events.append(event)

        return events

    def _maybe_fire(
        self, state: TrackState, assessment: PersonAssessment, frame_index: int, now: float
    ) -> ViolationEvent | None:
        """Report this person's in-progress, not-yet-reported violations, if they are ready."""
        cfg = self.config

        # Items with a violation in progress that has not been reported yet,
        # and whose cooldown is over. Ones still in cooldown wait their turn.
        due = {
            item: timer
            for item, timer in state.timers.items()
            if timer.active(now, cfg.max_gap_s)
            and not timer.reported
            and not timer.in_cooldown(now, cfg.cooldown_s)
        }
        if not due:
            return None

        # Rule 2, applied to everything due at once: if one item is ready but
        # another is still counting up, wait for it. That is what turns "no
        # helmet" at 2.0 s plus "no vest" at 2.1 s into a single no_ppe event.
        if any(timer.duration() < cfg.persistence_s for timer in due.values()):
            return None

        frames = sum(timer.missing_frames for timer in due.values())
        started = min(timer.started_at for timer in due.values() if timer.started_at is not None)
        first_frame = min(timer.started_frame for timer in due.values())
        event = ViolationEvent(
            track_id=state.track_id,
            missing=frozenset(due),
            first_frame_index=first_frame,
            frame_index=frame_index,
            timestamp_s=now,
            started_at_s=started,
            person_box=assessment.person.box,
            streak_length=max(timer.missing_frames for timer in due.values()),
            mean_person_confidence=sum(t.confidence_sum for t in due.values()) / frames,
            zone_id=assessment.zone_id,
        )

        # Rule 4: once per violation, then the cooldown.
        for timer in due.values():
            timer.reported = True
            timer.last_reported_at = now
        return event

    def prune(self, timestamp_s: float) -> None:
        """Forget people unseen for ``forget_after_s``. Keeps memory bounded."""
        stale = [
            track_id
            for track_id, state in self._states.items()
            if timestamp_s - state.last_seen_at > self.config.forget_after_s
        ]
        for track_id in stale:
            del self._states[track_id]

    def reset(self) -> None:
        """Forget everything. Called between clips."""
        self._states.clear()

    @property
    def tracked_ids(self) -> frozenset[int]:
        """Track ids currently held in state. For tests and diagnostics."""
        return frozenset(self._states)

    def timer(self, track_id: int, item: PPEClass) -> ItemTimer:
        """One person's timer for one item. For tests and the walkthrough."""
        return self._states[track_id].timers[item]
