"""Frame sources. ``cv2`` lives here and in ``ppe.privacy``, nowhere else.

Every camera in ``configs/default.yaml`` goes through :func:`open_source`,
which picks the right class from the camera's ``source`` string:

- a file path      -> :class:`VideoFileSource`
- rtsp:// http://  -> :class:`LiveSource` (reconnects on drop)
- "0", "1", ...    -> :class:`LiveSource` reading a local webcam
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from ppe.config.loader import unresolved
from ppe.config.schema import CameraConfig, CaptureConfig
from ppe.config.secrets import camera_url, mask_url
from ppe.core.errors import VideoSourceError
from ppe.core.protocols import SourceFrame

DEFAULT_FPS = 30.0

log = logging.getLogger("ppe.camera")


class VideoFileSource:
    """Frames from a video file on disk."""

    def __init__(self, path: str | Path, stride: int = 1) -> None:
        if stride < 1:
            msg = f"stride must be at least 1, got {stride}"
            raise VideoSourceError(msg)
        self._path = Path(path)
        self._stride = stride
        if not self._path.exists():
            msg = f"video file not found: {self._path}"
            raise VideoSourceError(msg)
        self._capture = self._open()

    def _open(self) -> object:
        import cv2

        capture = cv2.VideoCapture(str(self._path))
        if not capture.isOpened():
            msg = f"could not open video: {self._path}"
            raise VideoSourceError(msg)
        return capture

    @property
    def fps(self) -> float:
        import cv2

        reported = float(self._capture.get(cv2.CAP_PROP_FPS))  # type: ignore[attr-defined]
        # A malformed container reports 0 or nan; a wrong frame rate silently
        # corrupts every timestamp and therefore the cooldown maths.
        return reported if reported and np.isfinite(reported) and reported > 0 else DEFAULT_FPS

    @property
    def frame_size(self) -> tuple[int, int]:
        import cv2

        width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))  # type: ignore[attr-defined]
        height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))  # type: ignore[attr-defined]
        return width, height

    def __iter__(self) -> Iterator[SourceFrame]:
        fps = self.fps
        index = 0
        while True:
            ok, image = self._capture.read()  # type: ignore[attr-defined]
            if not ok:
                break
            if index % self._stride == 0:
                yield SourceFrame(index=index, timestamp_s=index / fps, image=image)
            index += 1

    def close(self) -> None:
        self._capture.release()  # type: ignore[attr-defined]

    def __enter__(self) -> VideoFileSource:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class Capture(Protocol):
    """The slice of ``cv2.VideoCapture`` that LiveSource uses."""

    def read(self) -> tuple[bool, np.ndarray | None]: ...

    def release(self) -> None: ...


@dataclass
class SourceStatus:
    """Live health of a camera, for the logs now and the dashboard later."""

    connected: bool = False
    frames: int = 0
    reconnects: int = 0
    lost_at: float | None = None  # clock time of the last drop; None while connected
    last_error: str | None = None  # why the latest connection attempt failed
    started_at: float | None = None  # clock time of the first frame
    last_frame_at: float | None = None
    frame_size: tuple[int, int] = (0, 0)  # (width, height) of the latest frame


class LiveSource:
    """Frames from a live camera: RTSP, HTTP/MJPEG, or a local webcam.

    Built to run all day. When the stream drops it does not give up: it logs
    the drop, waits, and tries again, doubling the wait after each failure up
    to a ceiling (1s, 2s, 4s ... 30s). A successful connection resets that.

    Three properties the rest of the system relies on:

    - It opens lazily, inside ``__iter__``. A camera that is off when the app
      starts is "not connected yet", not a crash.
    - ``SourceFrame.index`` keeps counting across reconnects, and timestamps
      are wall-clock seconds since the source started. A 20 s outage shows up
      downstream as a 20 s jump in time, which is what lets the event engine
      end a violation instead of stitching both sides of the outage together.
    - ``stop()`` is safe from another thread and cuts a reconnect wait short,
      so shutting the app down never hangs on a 30 s backoff.

    ``opener``, ``clock`` and ``wait`` are injectable so the reconnect logic can be
    tested without a camera.
    """

    def __init__(
        self,
        camera: CameraConfig,
        capture: CaptureConfig,
        *,
        max_attempts: int | None = None,
        opener: Callable[[], Capture] | None = None,
        clock: Callable[[], float] = time.monotonic,
        wait: Callable[[float], object] | None = None,
    ) -> None:
        if camera.kind not in {"stream", "webcam"}:
            msg = f"camera {camera.id!r} is a {camera.kind}, not a live source"
            raise VideoSourceError(msg)
        self.camera = camera
        # The URL we open may carry credentials from the environment. It is
        # used for opening only; everything shown to a human uses `display`.
        self._url = camera_url(camera)
        self.display = mask_url(self._url)
        self._config = capture
        # None = retry forever (monitoring). A number = give up (bounded API calls).
        self._max_attempts = max_attempts
        self._opener = opener or self._open_with_opencv
        self._clock = clock
        self._stop = threading.Event()
        # Event.wait rather than time.sleep so stop() cuts a backoff short.
        self._wait = wait or self._stop.wait
        self._capture: Capture | None = None
        self.status = SourceStatus()

    @property
    def fps(self) -> float:
        """Measured, not reported: a phone stream's advertised rate is often fiction."""
        status = self.status
        if status.started_at is None or status.last_frame_at is None or status.frames < 2:
            return DEFAULT_FPS
        elapsed = status.last_frame_at - status.started_at
        return (status.frames - 1) / elapsed if elapsed > 0 else DEFAULT_FPS

    @property
    def frame_size(self) -> tuple[int, int]:
        return self.status.frame_size

    # --- opening ---------------------------------------------------------

    def _open_with_opencv(self) -> Capture:
        import cv2

        missing = unresolved(self.camera.source)
        if missing:
            msg = f"{', '.join(missing)} not set (add it to .env)"
            raise VideoSourceError(msg)

        if self.camera.kind == "webcam":
            # DirectShow opens in about a second on Windows; the default
            # backend (Media Foundation) can take ten.
            backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
            capture = cv2.VideoCapture(int(self.camera.source), backend)
        else:
            if self._url.lower().startswith(("rtsp://", "rtsps://")):
                # Read by OpenCV's FFmpeg backend at open time. setdefault so a
                # value the user exported deliberately still wins.
                os.environ.setdefault(
                    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
                    f"rtsp_transport;{self._config.rtsp_transport}",
                )
            timeouts = [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                int(self._config.open_timeout_s * 1000),
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                int(self._config.read_timeout_s * 1000),
            ]
            capture = cv2.VideoCapture(self._url, cv2.CAP_FFMPEG, timeouts)

        if not capture.isOpened():
            capture.release()
            msg = f"could not open {self.display}"
            raise VideoSourceError(msg)
        # Keep the buffer shallow so we get the newest frame, not a stale one.
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return capture

    def _connect(self) -> bool:
        """Try until connected. False if stopped or out of attempts."""
        attempt = 0
        delay = self._config.reconnect_initial_delay_s
        while not self._stop.is_set():
            attempt += 1
            try:
                self._capture = self._opener()
            except VideoSourceError as exc:
                self.status.last_error = str(exc)
                if self._max_attempts is not None and attempt >= self._max_attempts:
                    log.error(
                        "camera %s: giving up after %d attempts: %s", self.camera.id, attempt, exc
                    )
                    return False
                log.warning(
                    "camera %s: attempt %d failed (%s); next try in %.1fs",
                    self.camera.id,
                    attempt,
                    exc,
                    delay,
                )
                self._wait(delay)
                delay = min(delay * 2, self._config.reconnect_max_delay_s)
                continue

            if self.status.lost_at is None:
                log.info("camera %s: connected to %s", self.camera.id, self.display)
            else:
                self.status.reconnects += 1
                log.info(
                    "camera %s: RECONNECTED after %.1fs offline (attempt %d, reconnect #%d)",
                    self.camera.id,
                    self._clock() - self.status.lost_at,
                    attempt,
                    self.status.reconnects,
                )
            self.status.connected = True
            self.status.lost_at = None
            return True
        return False

    def _release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    # --- reading ---------------------------------------------------------

    def __iter__(self) -> Iterator[SourceFrame]:
        start = self._clock()
        index = 0
        try:
            while not self._stop.is_set():
                if self._capture is None and not self._connect():
                    if self._max_attempts is not None and self.status.frames == 0:
                        msg = (
                            f"camera {self.camera.id}: could not connect to {self.display}: "
                            f"{self.status.last_error}"
                        )
                        raise VideoSourceError(msg)
                    return

                assert self._capture is not None
                ok, image = self._capture.read()
                if not ok or image is None:
                    # A failed read is how every backend reports a dropped
                    # stream, including a read that hit read_timeout_s.
                    self.status.connected = False
                    self.status.lost_at = self._clock()
                    log.warning(
                        "camera %s: stream lost after %d frames; reconnecting",
                        self.camera.id,
                        self.status.frames,
                    )
                    self._release()
                    continue

                now = self._clock()
                self.status.frames += 1
                self.status.last_frame_at = now
                if self.status.started_at is None:
                    self.status.started_at = now
                self.status.frame_size = (image.shape[1], image.shape[0])
                yield SourceFrame(index=index, timestamp_s=now - start, image=image)
                index += 1
        finally:
            self._release()

    def stop(self) -> None:
        """Ask the source to finish. Safe to call from any thread."""
        self._stop.set()

    def close(self) -> None:
        self.stop()
        self._release()

    def __enter__(self) -> LiveSource:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def open_source(
    camera: CameraConfig, capture: CaptureConfig, *, max_attempts: int | None = None
) -> VideoFileSource | LiveSource:
    """The one place that turns a camera's config line into a frame source."""
    if camera.kind == "file":
        return VideoFileSource(camera.source)
    return LiveSource(camera, capture, max_attempts=max_attempts)


class ArraySource:
    """Frames from an in-memory list. For tests and the evaluation harness.

    Lets the whole pipeline be exercised without a video file, which keeps the
    Phase 5 harness reproducible and the tests fast.
    """

    def __init__(self, frames: list[np.ndarray], fps: float = DEFAULT_FPS) -> None:
        if fps <= 0:
            msg = f"fps must be positive, got {fps}"
            raise VideoSourceError(msg)
        self._frames = frames
        self._fps = fps

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        if not self._frames:
            return (0, 0)
        height, width = self._frames[0].shape[:2]
        return width, height

    def __iter__(self) -> Iterator[SourceFrame]:
        for index, image in enumerate(self._frames):
            yield SourceFrame(index=index, timestamp_s=index / self._fps, image=image)

    def close(self) -> None:
        """Nothing to release."""
