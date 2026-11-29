"""LiveSource against real OpenCV and a real (local) MJPEG camera.

The scripted tests in test_live_source.py prove the reconnect *logic*. This
one proves OpenCV actually reports a dropped HTTP/MJPEG stream as a failed
read, and that a fresh open picks the stream back up -- the behaviour the
phone test relies on. The "camera" is a tiny HTTP server in this process,
serving the same multipart/x-mixed-replace format as IP Camera Lite.
"""

from __future__ import annotations

import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from ppe.config.schema import CameraConfig, CaptureConfig
from ppe.pipeline.sources import LiveSource

BOUNDARY = "frame"
FRAME_INTERVAL_S = 0.05


def _jpeg() -> bytes:
    image = np.full((120, 160, 3), 90, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


class FakeMjpegCamera:
    """Start, stop and restart an MJPEG server on a fixed port."""

    def __init__(self, port: int) -> None:
        self.port = port
        self._server: ThreadingHTTPServer | None = None
        self._live = threading.Event()

    def start(self) -> None:
        live, jpeg = self._live, _jpeg()

        class Handler(BaseHTTPRequestHandler):
            def stream(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
                self.end_headers()
                try:
                    while live.is_set():
                        self.wfile.write(
                            f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                            f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                            + jpeg
                            + b"\r\n"
                        )
                        time.sleep(FRAME_INTERVAL_S)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

            def log_message(self, *_: object) -> None:
                pass

        # http.server dispatches GET to a method named do_GET; set it by name so
        # the naming linters (which disagree across ruff versions) stay quiet.
        setattr(Handler, "do_GET", Handler.stream)  # noqa: B010
        self._live.set()
        ThreadingHTTPServer.allow_reuse_address = True
        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        """Like turning the phone app off: open streams end, new ones are refused."""
        self._live.clear()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.slow
def test_opencv_stream_drops_and_reconnects() -> None:
    port = _free_port()
    camera = FakeMjpegCamera(port)
    camera.start()

    source = LiveSource(
        CameraConfig(id="fake-mjpeg", source=f"http://127.0.0.1:{port}/video"),
        CaptureConfig(
            open_timeout_s=2.0,
            read_timeout_s=2.0,
            reconnect_initial_delay_s=0.5,
            reconnect_max_delay_s=1.0,
        ),
    )

    outage_s = 3.0
    frames_after_restart = 0
    dropped = False
    deadline = time.monotonic() + 40

    for frame in source:
        assert frame.image.shape == (120, 160, 3)
        if not dropped and source.status.frames >= 10:
            camera.stop()
            threading.Timer(outage_s, camera.start).start()
            dropped = True
        elif dropped and source.status.reconnects >= 1:
            frames_after_restart += 1
            if frames_after_restart >= 10:
                source.stop()
        if time.monotonic() > deadline:
            source.stop()
            pytest.fail(f"no reconnect within 40 s; status={source.status}")

    camera.stop()
    assert source.status.reconnects == 1
    assert frames_after_restart >= 10
