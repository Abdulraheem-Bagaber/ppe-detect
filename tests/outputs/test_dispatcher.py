"""The dispatcher: never blocks, retries per output, survives a restart."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pytest

from ppe.core.metrics import Metrics
from ppe.core.queues import DropOldestQueue
from ppe.outputs.dispatcher import Dispatcher
from tests.outputs.helpers import FakeOutput, fast_config, store_with, stored_event, wait_for


class TestDropOldestQueue:
    def test_when_full_the_oldest_goes_and_is_counted(self) -> None:
        queue: DropOldestQueue[int] = DropOldestQueue(3)
        results = [queue.put(i) for i in range(5)]
        assert results == [True, True, True, False, False]
        assert queue.dropped == 2
        assert [queue.get(0) for _ in range(3)] == [2, 3, 4]
        assert queue.get(0) is None

    def test_put_never_waits_even_with_no_consumer(self) -> None:
        queue: DropOldestQueue[int] = DropOldestQueue(10)
        started = time.perf_counter()
        for i in range(100_000):
            queue.put(i)
        assert time.perf_counter() - started < 2.0
        assert len(queue) == 10 and queue.dropped == 99_990


class TestDelivery:
    def test_every_output_gets_the_event_and_the_outbox_says_sent(self, tmp_path: Path) -> None:
        event = stored_event()
        store = store_with(tmp_path, [event], ["a", "b"])
        a, b = FakeOutput("a"), FakeOutput("b")
        dispatcher = Dispatcher(store, [a, b], fast_config()).start()
        try:
            # It was already pending in the outbox, so start() picked it up.
            assert dispatcher.wait_idle(5)
        finally:
            dispatcher.stop()
        assert store.deliveries(event.event_id) == {"a": ("sent", 1, None), "b": ("sent", 1, None)}
        assert a.closed and b.closed

    def test_a_failing_output_retries_with_backoff_then_succeeds(self, tmp_path: Path) -> None:
        event = stored_event()
        store = store_with(tmp_path, [event], ["flaky"])
        flaky = FakeOutput("flaky", fail=lambda n: n <= 2)  # fails twice
        metrics = Metrics()
        dispatcher = Dispatcher(store, [flaky], fast_config(), metrics).start()
        try:
            assert dispatcher.wait_idle(5)
        finally:
            dispatcher.stop()
        assert store.deliveries(event.event_id)["flaky"][:2] == ("sent", 3)
        assert metrics.get("outputs.flaky.retries") == 2

    def test_after_the_last_attempt_it_is_marked_failed_with_the_error(
        self, tmp_path: Path
    ) -> None:
        event = stored_event()
        store = store_with(tmp_path, [event], ["dead"])
        dead = FakeOutput("dead", fail=lambda _n: True)
        metrics = Metrics()
        dispatcher = Dispatcher(store, [dead], fast_config(), metrics).start()
        try:
            assert dispatcher.wait_idle(5)
        finally:
            dispatcher.stop()
        status, attempts, error = store.deliveries(event.event_id)["dead"]
        assert (status, attempts) == ("failed", 5)
        assert error is not None and "dead down (attempt 5)" in error
        assert metrics.get("outputs.dead.failed") == 1

    def test_one_dead_output_does_not_delay_the_others(self, tmp_path: Path) -> None:
        store = store_with(tmp_path, [], [])
        dead = FakeOutput("dead", fail=lambda _n: True)
        healthy = FakeOutput("healthy")
        # The dead output's retries take 4 x 3 s; the healthy one must not wait for them.
        slow_retries = fast_config(retry_delays_s=[3.0, 3.0, 3.0, 3.0])
        dispatcher = Dispatcher(store, [dead, healthy], slow_retries).start()
        try:
            for n in range(5):
                event = stored_event(n)
                store.add(event, outputs=["dead", "healthy"])
                dispatcher.submit(event)
            assert wait_for(lambda: len(healthy.delivered) == 5, timeout=2.5)
            assert dead.attempts >= 1 and dead.delivered == []  # it was failing meanwhile
        finally:
            dispatcher.stop()
        counts = store.outbox_counts()
        assert counts["sent"] == 5 and counts.get("failed", 0) == 0  # dead: still retrying

    def test_retries_do_not_hold_up_a_new_events_first_attempt(self, tmp_path: Path) -> None:
        store = store_with(tmp_path, [], [])
        first_fails = FakeOutput("o", fail=lambda n: n == 1)
        dispatcher = Dispatcher(store, [first_fails], fast_config(retry_delays_s=[3.0])).start()
        try:
            for n in (1, 2):
                event = stored_event(n)
                store.add(event, outputs=["o"])
                dispatcher.submit(event)
            # Event 2 is delivered straight away, while event 1 waits out its 3 s retry.
            assert wait_for(lambda: [e for e, _ in first_fails.delivered] == ["evt0002"], 2.5)
            assert dispatcher.wait_idle(5)
        finally:
            dispatcher.stop()
        assert [e for e, _ in first_fails.delivered] == ["evt0002", "evt0001"]


class TestRestart:
    def test_pending_deliveries_from_a_previous_run_are_sent(self, tmp_path: Path) -> None:
        events = [stored_event(n) for n in range(3)]
        store = store_with(tmp_path, events, ["webhook"])  # stored, then the process "died"
        store.record_attempt("evt0001", "webhook", status="pending", attempts=2, error="timeout")

        output = FakeOutput("webhook")
        metrics = Metrics()
        dispatcher = Dispatcher(store, [output], fast_config(), metrics).start()
        try:
            assert dispatcher.wait_idle(5)
        finally:
            dispatcher.stop()
        assert sorted(e for e, _ in output.delivered) == ["evt0000", "evt0001", "evt0002"]
        assert metrics.get("outputs.resumed") == 3
        # The attempt count carries on from where the last run left off.
        assert store.deliveries("evt0001")["webhook"][:2] == ("sent", 3)

    def test_pending_rows_for_a_disabled_output_are_left_alone(self, tmp_path: Path) -> None:
        store = store_with(tmp_path, [stored_event()], ["mqtt"])
        dispatcher = Dispatcher(store, [FakeOutput("webhook")], fast_config()).start()
        dispatcher.stop()
        assert store.deliveries("evt0001")["mqtt"][0] == "pending"

    def test_no_overflow_warning_when_nothing_is_dropped(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Regression: the warning once fired on every submit."""
        dispatcher = Dispatcher(store_with(tmp_path, [], []), [FakeOutput("o")], fast_config())
        with caplog.at_level(logging.WARNING, logger="ppe.outputs"):
            for n in range(3):
                dispatcher.submit(stored_event(n))
        assert "queue full" not in caplog.text

    def test_a_queue_overflow_loses_no_delivery_across_a_restart(self, tmp_path: Path) -> None:
        """Dropped from the in-memory queue, but still pending in the outbox."""
        store = store_with(tmp_path, [], [])
        metrics = Metrics()
        stalled = Dispatcher(store, [FakeOutput("o")], fast_config(queue_size=2), metrics)
        # Not started: nothing consumes the queue, as if the dispatcher were stuck.
        for n in range(5):
            event = stored_event(n)
            store.add(event, outputs=["o"])
            stalled.submit(event)
        assert metrics.get("outputs.queue.dropped") == 3

        output = FakeOutput("o")
        restarted = Dispatcher(store, [output], fast_config()).start()
        try:
            assert restarted.wait_idle(5)
        finally:
            restarted.stop()
        assert len(output.delivered) == 5
        assert store.outbox_counts() == {"sent": 5}
