"""Small, blurred JPEG previews of a camera, for the dashboard.

Built from the camera thread's newest (frame, result) pair: the boxes are the
ones the monitor already computed, so a preview never runs detection again.
Each new frame is drawn, blurred (``annotate`` blurs first), downscaled and
encoded once, and the bytes are shared by however many browsers are watching.
"""

from __future__ import annotations

import threading

import cv2

from ppe.api.render import annotate
from ppe.config.schema import AppConfig
from ppe.core.types import Frame
from ppe.pipeline.runner import FrameResult


class Preview:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._key: object = None
        self._jpeg: bytes | None = None

    def jpeg(self, latest: tuple[Frame, FrameResult] | None) -> bytes | None:
        """The preview for this (frame, result) pair, encoded at most once."""
        if latest is None:
            return None
        with self._lock:
            if latest is self._key:
                return self._jpeg
            image, result = latest
            drawn = annotate(image, result, self.config)
            height, width = drawn.shape[:2]
            limit = self.config.dashboard.stream_max_width
            if width > limit:
                drawn = cv2.resize(
                    drawn, (limit, round(height * limit / width)), interpolation=cv2.INTER_AREA
                )
            ok, buffer = cv2.imencode(
                ".jpg",
                drawn,
                [int(cv2.IMWRITE_JPEG_QUALITY), self.config.dashboard.stream_jpeg_quality],
            )
            self._key = latest
            self._jpeg = buffer.tobytes() if ok else None
            return self._jpeg
