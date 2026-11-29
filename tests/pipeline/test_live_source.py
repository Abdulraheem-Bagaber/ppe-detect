"""LiveSource: reconnect behaviour, tested without a camera.

A scripted "opener" plays the part of the network: each call either fails
(camera off) or returns a capture that serves a few frames and then drops.
A fake clock advances when the source waits, so a 30 s backoff takes no time.
"""

from __future__ import annotations

import logging
import threading

import numpy as np
import pytest

from ppe.config.schema import CameraConfig, CaptureConfig
from ppe.core.errors import VideoSourceError
from ppe.pipeline.sources import LiveSource, open_source

FRAME = np.zeros((48, 64, 3), dtype=np.uint8)
STREAM = CameraConfig(id="phone-rtsp", source="rtsp://192.168.0.203:8554/live")
CAPTURE = CaptureConfig(reconnect_initial_delay_s=1.0, reconnect_max_delay_s=8.0)
READ_TIME_S = 0.1


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.waits: list[float] = []

    def __call__(self) -> float:
        return self.now

    def wait(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds


class FakeCapture:
    """Serves `frames` good reads, then a failed one (the stream dropping)."""

    def __init__(self, frames: int, clock: FakeClock) -> None:
        self.remaining = frames
        self.clock = clock
        self.released = False

    def read(self) -> tuple[bool, np.ndarray | None]:
        self.clock.now += READ_TIME_S
        if self.remaining <= 0:
            return False, None
        self.remaining -= 1
        return True, FRAME

    def release(self) -> None:
        self.released = True


class ScriptedOpener:
    """Each entry: None = open fails, an int = connect and serve that many frames."""

    def __init__(self, script: list[int | None], clock: FakeClock) -> None:
        self.script = list(script)
        self.clock = clock
        self.calls = 0
        self.captures: list[FakeCapture] = []

    def __call__(self) -> FakeCapture:
        self.calls += 1
        if not self.script:
            raise VideoSourceError("camera gone for good")
        step = self.script.pop(0)
        if step is None:
            raise VideoSourceError("connection refused")
        capture = FakeCapture(step, self.clock)
        self.captures.append(capture)
        return capture


def make_source(
    script: list[int | None], max_attempts: int | None = None
) -> tuple[LiveSource, ScriptedOpener, FakeClock]:
    clock = FakeClock()
    opener = ScriptedOpener(script, clock)
    source = LiveSource(
        STREAM, CAPTURE, max_attempts=max_attempts, opener=opener, clock=clock, wait=clock.wait
    )
    return source, opener, clock


def take(source: LiveSource, n: int) -> list[int]:
    indexes = []
    for frame in source:
        indexes.append(frame.index)
        if len(indexes) >= n:
            source.stop()
    return indexes


class TestReconnecting:
    def test_reads_frames_from_a_healthy_stream(self) -> None:
        source, _, _ = make_source([10])
        assert take(source, 5) == [0, 1, 2, 3, 4]
        assert source.status.connected is True

    def test_a_drop_is_followed_by_a_reconnect(self, caplog: pytest.LogCaptureFixture) -> None:
        source, opener, _ = make_source([3, 3])
        with caplog.at_level(logging.INFO, logger="ppe.camera"):
            take(source, 6)
        assert opener.calls == 2
        assert source.status.reconnects == 1
        assert "stream lost after 3 frames" in caplog.text
        assert "RECONNECTED" in caplog.text

    def test_frame_index_keeps_counting_across_a_reconnect(self) -> None:
        source, _, _ = make_source([3, 3])
        assert take(source, 6) == [0, 1, 2, 3, 4, 5]

    def test_waits_double_after_each_failure_up_to_the_ceiling(self) -> None:
        # Drop, then six failed attempts, then back.
        source, _, clock = make_source([2, None, None, None, None, None, None, 2])
        take(source, 4)
        assert clock.waits == [1.0, 2.0, 4.0, 8.0, 8.0, 8.0]

    def test_the_backoff_resets_after_a_successful_connection(self) -> None:
        source, _, clock = make_source([1, None, None, 1, None, None, 1])
        take(source, 3)
        assert clock.waits == [1.0, 2.0, 1.0, 2.0]

    def test_an_outage_shows_up_as_a_jump_in_timestamps(self) -> None:
        """The event engine relies on this to end a violation at an outage."""
        source, _, _ = make_source([2, None, None, None, 2])  # waits 1 + 2 + 4 = 7 s
        stamps = []
        for frame in source:
            stamps.append(frame.timestamp_s)
            if len(stamps) == 4:
                source.stop()
        gap = stamps[2] - stamps[1]
        assert gap > 7.0

    def test_a_camera_that_is_off_at_startup_is_retried_not_fatal(self) -> None:
        source, _, _ = make_source([None, None, 3])
        assert take(source, 3) == [0, 1, 2]

    def test_the_dropped_capture_is_released(self) -> None:
        source, opener, _ = make_source([2, 2])
        take(source, 4)
        assert opener.captures[0].released is True


class TestGivingUp:
    def test_bounded_source_raises_if_it_never_connects(self) -> None:
        source, opener, _ = make_source([None, None, None], max_attempts=2)
        with pytest.raises(VideoSourceError, match="could not connect"):
            list(source)
        assert opener.calls == 2

    def test_bounded_source_ends_quietly_after_it_has_served_frames(self) -> None:
        source, _, _ = make_source([2, None, None], max_attempts=2)
        assert [f.index for f in source] == [0, 1]


class TestStopping:
    def test_stop_from_another_thread_ends_a_real_backoff_wait(self) -> None:
        """No injected wait here: the real Event.wait must be interruptible."""
        clock = FakeClock()
        opener = ScriptedOpener([None] * 100, clock)
        slow = CaptureConfig(reconnect_initial_delay_s=30.0, reconnect_max_delay_s=30.0)
        source = LiveSource(STREAM, slow, opener=opener, clock=clock)

        finished = threading.Event()
        worker = threading.Thread(target=lambda: (list(source), finished.set()))
        worker.start()
        source.stop()
        worker.join(timeout=5)
        assert finished.is_set(), "stop() did not interrupt a 30 s backoff"

    def test_close_releases_the_capture(self) -> None:
        source, opener, _ = make_source([10])
        iterator = iter(source)
        next(iterator)
        source.close()
        assert opener.captures[0].released is True


class TestMeasuredRate:
    def test_fps_is_measured_from_frame_times(self) -> None:
        source, _, _ = make_source([20])
        take(source, 11)
        assert source.fps == pytest.approx(1 / READ_TIME_S)

    def test_frame_size_comes_from_the_frames(self) -> None:
        source, _, _ = make_source([3])
        take(source, 1)
        assert source.frame_size == (64, 48)

    def test_before_any_frame_fps_falls_back_to_a_default(self) -> None:
        source, _, _ = make_source([3])
        assert source.fps > 0


class TestOpenSource:
    def test_a_file_camera_gets_a_file_source(self) -> None:
        camera = CameraConfig(id="clip", source="does/not/exist.mp4")
        with pytest.raises(VideoSourceError, match="not found"):
            open_source(camera, CAPTURE)

    def test_stream_and_webcam_cameras_get_a_live_source(self) -> None:
        for source in ("rtsp://h/p", "http://h:8081/video", "0"):
            camera = CameraConfig(id="c", source=source)
            assert isinstance(open_source(camera, CAPTURE), LiveSource)

    def test_live_source_refuses_a_file(self) -> None:
        with pytest.raises(VideoSourceError, match="not a live source"):
            LiveSource(CameraConfig(id="c", source="clip.mp4"), CAPTURE)
