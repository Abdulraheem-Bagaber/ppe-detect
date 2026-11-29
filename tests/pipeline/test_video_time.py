"""Video files are timed by the video, never by the wall clock.

``timestamp_s = frame_index / fps``, so the same file always produces the same
events at the same video times, and processing runs as fast as the hardware
allows rather than at playback speed. That is what makes offline evaluation
(Phase 5) deterministic.

These tests make any clock read fatal while a real video file is decoded,
tracked with real ByteTrack and run through the event engine.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from ppe.config.schema import AppConfig, DebounceConfig
from ppe.pipeline.runner import Pipeline
from ppe.pipeline.sources import VideoFileSource
from tests.pipeline.test_runner import WORKER, ScriptedDetector, person, vest

FILE_FPS = 10.0
FILE_FRAMES = 40  # 4 seconds of video
CLOCKS = ("time", "monotonic", "perf_counter", "time_ns", "monotonic_ns", "perf_counter_ns")


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("clip") / "ten_fps.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FILE_FPS, (640, 480))
    for i in range(FILE_FRAMES):
        frame = np.full((480, 640, 3), i * 5 % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def no_clocks(monkeypatch: pytest.MonkeyPatch, clip: Path) -> None:
    """Any call to a Python clock during the test raises.

    The pipeline is run once first: ByteTrack's first use lazily imports a
    numpy submodule that reads the clock at *import* time. That is not frame
    timing, so it is allowed to happen before the clocks are switched off.
    """
    _events_for(clip)

    def forbidden(*_: object) -> float:
        msg = "a video file must be timed by its frames, not the wall clock"
        raise AssertionError(msg)

    for name in CLOCKS:
        monkeypatch.setattr(time, name, forbidden)


def test_timestamps_are_frame_index_over_fps(clip: Path, no_clocks: None) -> None:
    with VideoFileSource(clip) as source:
        frames = list(source)
    assert len(frames) == FILE_FRAMES
    assert [f.timestamp_s for f in frames] == [i / FILE_FPS for i in range(FILE_FRAMES)]


def test_stride_skips_frames_but_keeps_their_true_times(clip: Path, no_clocks: None) -> None:
    with VideoFileSource(clip, stride=3) as source:
        stamps = [f.timestamp_s for f in source]
    assert stamps == [i / FILE_FPS for i in range(0, FILE_FRAMES, 3)]


def _events_for(clip: Path) -> list[tuple[int, str, float, float | None]]:
    """Full pipeline -- real decoding, real ByteTrack, real event engine."""
    config = AppConfig(debounce=DebounceConfig(persistence_s=2.0))
    detector = ScriptedDetector([[person(*WORKER), vest(320.0, 220.0)]])  # no helmet
    pipeline = Pipeline(config, detector)
    with VideoFileSource(clip) as source:
        return [
            (e.frame_index, e.type.value, e.timestamp_s, e.started_at_s)
            for result in pipeline.run(source)
            for e in result.events
        ]


def test_events_fire_at_video_time_not_processing_time(clip: Path, no_clocks: None) -> None:
    events = _events_for(clip)
    # Missing from frame 0; 2.0 s of *video* is frame 20 at 10 fps, however
    # long or short the processing actually took.
    assert events == [(20, "no_helmet", 2.0, 0.0)]


def test_the_same_file_gives_the_same_events_every_time(clip: Path, no_clocks: None) -> None:
    assert _events_for(clip) == _events_for(clip)
