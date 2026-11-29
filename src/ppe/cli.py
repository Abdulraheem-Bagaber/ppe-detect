"""Command-line entry point."""

from __future__ import annotations

import logging
import signal
import threading
import time

import typer

app = typer.Typer(
    add_completion=False,
    help="PPE compliance detection: detect, associate, and report violations.",
)

DEFAULT_CONFIG = "configs/default.yaml"
PROBE_REPORT_EVERY_S = 5.0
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
    from ppe.config import load_config
    from ppe.config.secrets import install_log_masking, load_env_file
    from ppe.pipeline.sources import LiveSource, open_source

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt="%H:%M:%S")
    install_log_masking()
    log = logging.getLogger("ppe.probe")
    load_env_file()

    config = load_config(config_path)
    try:
        camera = config.camera(camera_id)
    except KeyError as exc:
        raise typer.BadParameter(str(exc.args[0])) from exc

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


if __name__ == "__main__":
    app()
