"""Command-line entry point."""

from __future__ import annotations

import logging
import signal
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

import typer

if TYPE_CHECKING:
    from ppe.config.schema import AppConfig, CameraConfig
    from ppe.pipeline.sources import LiveSource, VideoFileSource
    from ppe.storage.events_db import StoredEvent

app = typer.Typer(
    add_completion=False,
    help="PPE compliance detection: detect, associate, and report violations.",
)

DEFAULT_CONFIG = "configs/default.yaml"
PROBE_REPORT_EVERY_S = 5.0
OUTPUT_DRAIN_S = 30.0
LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


@app.command()
def version() -> None:
    """Print the package version."""
    from ppe import __version__

    typer.echo(__version__)


@app.command()
def check_config(path: str = DEFAULT_CONFIG) -> None:
    """Validate a config file and print the resolved values."""
    from ppe.config import load_config

    typer.echo(load_config(path).model_dump_json(indent=2))


@app.command()
def cameras(config_path: str = typer.Option(DEFAULT_CONFIG, "--config")) -> None:
    """List the cameras in the config and what kind each one is. Passwords show as ***."""
    from ppe.config import load_config
    from ppe.config.secrets import camera_url, env_names, load_env_file, mask_url

    load_env_file()
    config = load_config(config_path)
    if not config.cameras:
        typer.echo("no cameras configured (add them under `cameras:` in the config)")
        return
    for camera in config.cameras:
        state = "enabled " if camera.enabled else "disabled"
        url = mask_url(camera_url(camera))
        typer.echo(f"{camera.id:<16} {state} {camera.kind:<7} {url}")
    if any(c.kind == "stream" for c in config.cameras):
        user_var, password_var = env_names(config.cameras[0].id)
        typer.echo("")
        typer.echo(f"credentials: set e.g. {user_var} / {password_var} in .env (see .env.example)")


def _open_camera(
    camera_id: str, config_path: str, seconds: float
) -> tuple[AppConfig, CameraConfig, VideoFileSource | LiveSource, threading.Event]:
    """Shared by probe and watch: logging, .env, config, the source, and stopping.

    Returns an Event that is set on Ctrl+C or after ``seconds``; a live source
    is also told to stop, which cuts any reconnect wait short.
    """
    from ppe.config import load_config
    from ppe.config.schema import CameraConfig
    from ppe.config.secrets import install_log_masking, load_env_file
    from ppe.pipeline.sources import LiveSource, open_source

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt="%H:%M:%S")
    install_log_masking()
    load_env_file()

    config = load_config(config_path)
    try:
        camera = config.camera(camera_id)
    except KeyError as exc:
        # Not a configured camera: accept a video file path directly, named
        # after the file, so recorded clips need no config entry.
        if not Path(camera_id).is_file():
            raise typer.BadParameter(str(exc.args[0])) from exc
        camera = CameraConfig(id=Path(camera_id).stem, source=camera_id)

    source = open_source(camera, config.capture)
    stopping = threading.Event()

    def _stop(*_: object) -> None:
        stopping.set()
        if isinstance(source, LiveSource):
            source.stop()

    signal.signal(signal.SIGINT, _stop)
    if seconds > 0:
        timer = threading.Timer(seconds, _stop)
        timer.daemon = True
        timer.start()
    return config, camera, source, stopping


@app.command()
def probe(
    camera_id: str,
    seconds: float = typer.Option(0.0, help="Stop after this long. 0 = until Ctrl+C."),
    config_path: str = typer.Option(DEFAULT_CONFIG, "--config"),
) -> None:
    """Read frames from one camera and log its health. No model needed.

    Use it to check a camera works, and to watch it reconnect: start this,
    stop the stream on the phone, start it again, and look for RECONNECTED.
    """
    from ppe.pipeline.sources import LiveSource

    log = logging.getLogger("ppe.probe")
    _config, camera, source, stopping = _open_camera(camera_id, config_path, seconds)

    shown = source.display if isinstance(source, LiveSource) else camera.source
    log.info("probing %s (%s): %s; Ctrl+C to stop", camera.id, camera.kind, shown)
    started = time.monotonic()
    last_report = started
    frames_since_report = 0
    for frame in source:
        frames_since_report += 1
        now = time.monotonic()
        if now - last_report >= PROBE_REPORT_EVERY_S:
            height, width = frame.image.shape[:2]
            log.info(
                "%s: %.1f fps, %dx%d, frame #%d, t=%.1fs",
                camera.id,
                frames_since_report / (now - last_report),
                width,
                height,
                frame.index,
                frame.timestamp_s,
            )
            last_report, frames_since_report = now, 0
        if stopping.is_set():
            break

    if isinstance(source, LiveSource):
        status = source.status
        log.info(
            "done: %d frames, %d reconnects, %.0fs",
            status.frames,
            status.reconnects,
            time.monotonic() - started,
        )


@app.command()
def watch(
    camera_id: str,
    seconds: float = typer.Option(0.0, help="Stop after this long. 0 = until Ctrl+C or file end."),
    config_path: str = typer.Option(DEFAULT_CONFIG, "--config"),
) -> None:
    """Run detection on one camera (live or file), record events and send them out.

    The frame loop only hands events over. Snapshots, the database write and
    delivery to webhook / MQTT all run on background threads, so a slow disk
    or a dead receiver never costs a frame.
    """
    from ppe.core.metrics import Metrics
    from ppe.detection.factory import build_detector
    from ppe.outputs import build_outputs
    from ppe.outputs.dispatcher import Dispatcher
    from ppe.pipeline.runner import Pipeline
    from ppe.storage import EventRecorder, EventStore
    from ppe.storage.retention import RetentionWorker
    from ppe.storage.worker import RecordingWorker

    log = logging.getLogger("ppe.watch")
    config, camera, source, stopping = _open_camera(camera_id, config_path, seconds)
    metrics = Metrics()
    store = EventStore(config.storage.db_path)
    retention = RetentionWorker(
        store, config.storage.snapshot_dir, config.storage.retention_days
    ).start()
    dispatcher = Dispatcher(store, build_outputs(config.outputs), config.outputs, metrics).start()
    recorder = EventRecorder(camera.id, store, config, outputs=dispatcher.output_names)

    def stored(event: StoredEvent) -> None:
        log.info(
            "EVENT %s track #%d conf %.2f  snapshot: %s",
            event.type,
            event.track_id,
            event.confidence,
            event.snapshot_path,
        )
        dispatcher.submit(event)

    recording = RecordingWorker(recorder, config.storage.queue_size, stored, metrics).start()
    pipeline = Pipeline(config, build_detector(config.model))
    log.info(
        "watching %s; events -> %s; outputs: %s",
        camera.id,
        config.storage.db_path,
        ", ".join(dispatcher.output_names) or "none",
    )

    frames = 0
    for frame in source:
        result = pipeline.process_frame(frame.image, frame.index, frame.timestamp_s)
        recording.submit(frame.image, result)  # returns immediately
        frames += 1
        if stopping.is_set():
            break

    # Let the background work finish before exiting (a file run ends abruptly).
    recording.stop()
    if not dispatcher.wait_idle(timeout=OUTPUT_DRAIN_S):
        log.warning(
            "outputs still busy after %.0fs; the rest stay pending in the outbox", OUTPUT_DRAIN_S
        )
    dispatcher.stop()
    retention.stop()
    log.info(
        "done: %d frames | metrics %s | outbox %s",
        frames,
        metrics.snapshot(),
        store.outbox_counts(),
    )


@app.command()
def events(
    limit: int = typer.Option(10, help="How many of the newest events to show."),
    camera: str | None = typer.Option(None, help="Only this camera."),
    config_path: str = typer.Option(DEFAULT_CONFIG, "--config"),
) -> None:
    """Show the newest stored events, and counts per camera and type."""
    from ppe.config import load_config
    from ppe.storage import EventStore

    config = load_config(config_path)
    store = EventStore(config.storage.db_path)
    rows = store.latest(limit, camera_id=camera)
    if not rows:
        typer.echo(f"no events in {config.storage.db_path}")
        return
    for e in rows:
        typer.echo(
            f"{e.timestamp}  {e.camera_id:<12} {e.type:<10} #{e.track_id:<4} "
            f"conf {e.confidence:.2f}  {e.snapshot_path or '(no snapshot)'}"
        )
    typer.echo("")
    typer.echo(f"per camera: {store.counts_by('camera_id', camera_id=camera)}")
    typer.echo(f"per type:   {store.counts_by('type', camera_id=camera)}")


if __name__ == "__main__":
    app()
