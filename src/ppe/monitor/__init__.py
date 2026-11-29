"""Long-running camera monitoring: one thread per camera, shared detector and services."""

from __future__ import annotations

import logging

from ppe.config.schema import AppConfig
from ppe.core.protocols import Detector
from ppe.monitor.camera import CameraWorker, SourceFactory, default_source
from ppe.monitor.services import EventServices

log = logging.getLogger("ppe.monitor")

__all__ = ["CameraMonitor", "CameraWorker", "EventServices"]


class CameraMonitor:
    """All configured cameras. Enabled ones start with the app; any can be started later."""

    def __init__(
        self,
        config: AppConfig,
        detector: Detector,
        services: EventServices,
        source_factory: SourceFactory = default_source,
    ) -> None:
        self.workers = {
            camera.id: CameraWorker(camera, config, detector, services, source_factory)
            for camera in config.cameras
        }

    def start_enabled(self) -> list[str]:
        started = [cid for cid, w in self.workers.items() if w.camera.enabled and w.start()]
        if started:
            log.info("cameras started: %s", ", ".join(started))
        return started

    def stop_all(self, timeout_s: float) -> None:
        for worker in self.workers.values():
            worker.stop(timeout_s)

    def statuses(self) -> list[dict[str, object]]:
        return [w.status() for w in self.workers.values()]
