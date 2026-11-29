"""One camera, watched on its own thread.

    source --(newest frame only)--> pipeline (shared detector) --> EventServices

Each camera has its own tracker and event engine (people on different
cameras are different people) but shares the one detector and the one set
of event services.

Status, as shown by GET /cameras:
    online        frames are arriving
    reconnecting  started, but the stream is down (or not up yet); retrying
    offline       not running (stopped, never started, or a file that ended)
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from datetime import UTC, datetime

from ppe.config.schema import AppConfig, CameraConfig
from ppe.config.secrets import mask_url
from ppe.core.protocols import Detector, SourceFrame
from ppe.core.types import Frame
from ppe.monitor.services import EventServices
from ppe.pipeline.runner import FrameResult, Pipeline
from ppe.pipeline.sources import LiveSource, VideoFileSource, open_source

log = logging.getLogger("ppe.monitor")

FPS_WINDOW = 30  # processed frames the fps figure is averaged over
STALE_AFTER_S = 2.0  # no frame for this long: fps reads 0

SourceFactory = Callable[[CameraConfig, AppConfig], VideoFileSource | LiveSource]


def default_source(camera: CameraConfig, config: AppConfig) -> VideoFileSource | LiveSource:
    return open_source(camera, config.capture)


class NewestFrame:
    """Reads a live source on its own thread and keeps only the newest frame.

    If inference is slower than the stream, a plain loop falls further and
    further behind real time. This hands the consumer whatever is newest and
    counts the frames it skipped. Timestamps travel with the frames, so the
    event engine's timing stays correct when frames are skipped.
    """

    def __init__(self, source: LiveSource) -> None:
        self.source = source
        self.skipped = 0
        self._latest: SourceFrame | None = None
        self._ended = False
        self._ready = threading.Condition()
        self._thread = threading.Thread(target=self._read, name="ppe-grab", daemon=True)

    def _read(self) -> None:
        try:
            for frame in self.source:
                with self._ready:
                    if self._latest is not None:
                        self.skipped += 1
                    self._latest = frame
                    self._ready.notify()
        finally:
            with self._ready:
                self._ended = True
                self._ready.notify()

    def __iter__(self) -> Iterator[SourceFrame]:
        self._thread.start()
        while True:
            with self._ready:
                while self._latest is None and not self._ended:
                    self._ready.wait()
                if self._latest is None:
                    return
                frame, self._latest = self._latest, None
            yield frame


class CameraWorker:
    def __init__(
        self,
        camera: CameraConfig,
        config: AppConfig,
        detector: Detector,
        services: EventServices,
        source_factory: SourceFactory = default_source,
    ) -> None:
        self.camera = camera
        self.config = config
        self.detector = detector
        self.services = services
        self.source_factory = source_factory
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._source: VideoFileSource | LiveSource | None = None
        self._grabber: NewestFrame | None = None
        self._file_skipped = 0
        self._times: deque[float] = deque(maxlen=FPS_WINDOW)
        self.frames = 0
        self.events = 0
        self.last_frame_at: datetime | None = None
        self.error: str | None = None
        # The newest annotated-ready frame, for the dashboard's live view.
        self.latest: tuple[Frame, FrameResult] | None = None

    # --- control ---------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        """Start watching. False if it was already running."""
        if self.running:
            return False
        self._stop.clear()
        self.error = None
        self._thread = threading.Thread(
            target=self._run, name=f"ppe-cam-{self.camera.id}", daemon=True
        )
        self._thread.start()
        return True

    def stop(self, timeout_s: float = 10.0) -> bool:
        """Stop watching. False if it was not running."""
        if not self.running:
            return False
        self._stop.set()
        if isinstance(self._source, LiveSource):
            self._source.stop()  # also cuts a reconnect wait short
        assert self._thread is not None
        self._thread.join(timeout_s)
        return True

    # --- the loop --------------------------------------------------------

    def _frames(self, source: VideoFileSource | LiveSource) -> Iterator[SourceFrame]:
        if isinstance(source, LiveSource):
            self._grabber = NewestFrame(source)
            return iter(self._grabber)
        return self._paced(source)

    def _paced(self, source: VideoFileSource) -> Iterator[SourceFrame]:
        """A video file played at its own speed, as a camera would deliver it.

        Frames that are already late are skipped rather than rushed through:
        a real camera does not hand over a backlog after a slow moment, it
        just moves on. Without this, a slow start (GPU warm-up) made a 30 fps
        file "camera" process at 50 fps while it caught up.
        """
        started = time.monotonic()
        late_after = 1.0 / source.fps
        for frame in source:
            ahead = frame.timestamp_s - (time.monotonic() - started)
            if ahead < -late_after:
                self._file_skipped += 1
                continue
            if ahead > 0 and self._stop.wait(ahead):
                return
            yield frame

    def _run(self) -> None:
        try:
            self._source = self.source_factory(self.camera, self.config)
            pipeline = Pipeline(self.config, self.detector)
            recorder = self.services.recorder(self.camera.id)
            log.info("camera %s: started", self.camera.id)
            for frame in self._frames(self._source):
                if self._stop.is_set():
                    break
                result = pipeline.process_frame(frame.image, frame.index, frame.timestamp_s)
                self.services.submit(recorder, frame.image, result)
                self._count(frame.image, result)
        except Exception as exc:  # a broken camera must not take the app down
            self.error = f"{type(exc).__name__}: {mask_url(str(exc))}"
            log.exception("camera %s stopped with an error", self.camera.id)
        finally:
            if self._source is not None:
                self._source.close()
            log.info("camera %s: stopped", self.camera.id)

    def _count(self, image: Frame, result: FrameResult) -> None:
        self._times.append(time.monotonic())
        self.frames += 1
        self.events += len(result.events)
        self.last_frame_at = datetime.now(UTC)
        self.latest = (image, result)

    # --- reporting -------------------------------------------------------

    @property
    def fps(self) -> float:
        """Frames actually processed per second, over the last FPS_WINDOW frames."""
        times = list(self._times)
        if len(times) < 2 or time.monotonic() - times[-1] > STALE_AFTER_S:
            return 0.0
        # Windows' monotonic clock ticks every ~15 ms, so two quick frames can
        # share a timestamp: a zero span means "too soon to tell", not a crash.
        span = times[-1] - times[0]
        return (len(times) - 1) / span if span > 0 else 0.0

    @property
    def state(self) -> str:
        if not self.running:
            return "offline"
        if isinstance(self._source, LiveSource) and not self._source.status.connected:
            return "reconnecting"
        if self._source is None:
            return "reconnecting"  # still opening
        return "online"

    def status(self) -> dict[str, object]:
        live = self._source if isinstance(self._source, LiveSource) else None
        return {
            "id": self.camera.id,
            "kind": self.camera.kind,
            "source": live.display if live else mask_url(self.camera.source),
            "enabled": self.camera.enabled,
            "status": self.state,
            "fps": round(self.fps, 1),
            "source_fps": round(live.fps, 1) if live and live.status.frames > 1 else None,
            "last_frame_at": self.last_frame_at.isoformat() if self.last_frame_at else None,
            "frames": self.frames,
            "frames_skipped": self._grabber.skipped if self._grabber else self._file_skipped,
            "events_since_start": self.events,
            "reconnects": live.status.reconnects if live else 0,
            "error": self.error,
        }
