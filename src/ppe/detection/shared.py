"""One detector, shared safely by several camera threads.

The 6 GB GPU holds one copy of the model, not one per camera. Ultralytics
models are not safe to call from two threads at once, so inference is
serialised with a lock: cameras take turns on the GPU. With two cameras each
gets roughly half the throughput -- measured, not assumed, in the README.
"""

from __future__ import annotations

import threading

from ppe.core.protocols import Detector, DetectorMetadata
from ppe.core.types import Detection, Frame


class SharedDetector:
    def __init__(self, detector: Detector) -> None:
        self.inner = detector
        self._lock = threading.Lock()

    @property
    def metadata(self) -> DetectorMetadata:
        return self.inner.metadata

    def predict(self, frame: Frame) -> list[Detection]:
        with self._lock:
            return self.inner.predict(frame)
