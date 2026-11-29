"""FastAPI application factory.

Takes config as an argument rather than reading a global, so tests can build
an app with any settings they like and the privacy posture can be asserted
directly.

Startup (the lifespan):
1. load ONE detector, wrapped so camera threads can share it safely;
2. start the event services (storage, delivery, retention);
3. start every enabled camera on its own thread.

Shutdown reverses it: stop cameras, store what is queued, give deliveries
``api.shutdown_timeout_s`` to finish. Undelivered events stay `pending` in
the outbox and are retried at the next start, so a restart loses nothing.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from ppe.config import load_config
from ppe.config.schema import AppConfig
from ppe.config.secrets import install_log_masking, load_env_file
from ppe.core.errors import PPEError
from ppe.core.protocols import Detector
from ppe.monitor.camera import SourceFactory, default_source
from ppe.outputs import Output

log = logging.getLogger("ppe.api")

API_KEY_ENV = "PPE_API_KEY"


def create_app(
    config: AppConfig | None = None,
    *,
    detector: Detector | None = None,
    outputs: Sequence[Output] | None = None,
    source_factory: SourceFactory = default_source,
    gate_client: Any = None,
    gate_secret: str | None = None,
) -> FastAPI:
    """Build the ASGI app.

    ``detector``, ``outputs``, ``source_factory``, ``gate_client`` and
    ``gate_secret`` exist for tests: a stub detector instead of loading
    weights, fake outputs, fake cameras, an in-process gate controller.
    """
    if config is None:
        # Camera credentials and the API key live in .env, never in the config.
        load_env_file()
    settings = config if config is not None else load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        from ppe.detection.shared import SharedDetector
        from ppe.monitor import CameraMonitor, EventServices

        install_log_masking()
        app.state.config = settings
        app.state.api_key = os.environ.get(API_KEY_ENV, "")
        app.state.detector = None
        app.state.detector_error = None
        # Set first thing on shutdown: open preview and live-feed streams watch
        # it, so they end within a second instead of holding threads open.
        app.state.closing = threading.Event()
        try:
            if detector is not None:
                loaded = detector
            else:
                from ppe.detection.factory import build_detector

                loaded = build_detector(settings.model)
            app.state.detector = SharedDetector(loaded)
        except PPEError as exc:
            # A missing model must not stop the service from starting: /health
            # needs to come up and say what is wrong. Analysis endpoints then
            # fail loudly per request rather than silently returning nothing.
            app.state.detector_error = str(exc)

        services = EventServices(settings, outputs).start()
        app.state.services = services
        app.state.monitor = None
        if app.state.detector is not None:
            app.state.monitor = CameraMonitor(
                settings, app.state.detector, services, source_factory
            )
            app.state.monitor.start_enabled()
        elif settings.cameras:
            log.error("no detector, so no cameras started: %s", app.state.detector_error)
        app.state.gates = None
        if app.state.monitor is not None and settings.gates:
            from ppe.gate.service import GateService

            app.state.gates = GateService(
                settings,
                services.store,
                app.state.monitor,
                publish=services.broadcaster.publish,
                client=gate_client,
                secret=gate_secret,
            )
        try:
            yield
        finally:
            app.state.closing.set()
            if app.state.gates is not None:
                app.state.gates.close()
            if app.state.monitor is not None:
                app.state.monitor.stop_all(settings.api.shutdown_timeout_s)
            services.shutdown(settings.api.shutdown_timeout_s)

    app = FastAPI(
        title="ppe-detect",
        description=(
            "PPE compliance detection. Faces are blurred before any frame leaves this service."
        ),
        version=_version(),
        lifespan=lifespan,
    )

    from ppe.api.gate_routes import router as gate_router
    from ppe.api.monitor_routes import router as monitor_router
    from ppe.api.routes import router

    app.include_router(router)
    app.include_router(monitor_router)
    app.include_router(gate_router)
    return app


def _version() -> str:
    from ppe import __version__

    return __version__
