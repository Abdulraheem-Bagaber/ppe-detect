"""Camera monitor inside FastAPI: start/stop, status, events, snapshots, metrics, shutdown."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ppe.api.app import create_app
from ppe.config.schema import (
    AppConfig,
    CameraConfig,
    CaptureConfig,
    DebounceConfig,
    OutputsConfig,
)
from ppe.core.errors import VideoSourceError
from ppe.core.protocols import DetectorMetadata
from ppe.core.types import BBox, Detection, Frame, PPEClass
from ppe.detection.shared import SharedDetector
from ppe.monitor.camera import NewestFrame
from ppe.pipeline.sources import LiveSource
from ppe.storage.events_db import EventStore
from tests.conftest import isolated
from tests.outputs.helpers import FakeOutput, stored_event, wait_for

KEY = "test-api-key"
FRAME = np.zeros((240, 320, 3), dtype=np.uint8)
PERSON = BBox(100, 20, 180, 230)


class BareHeaded:
    """Always sees one person with no helmet and no vest."""

    metadata = DetectorMetadata(
        name="stub",
        weights="none",
        weights_sha256="0" * 64,
        imgsz=320,
        conf_threshold=0.0,
        iou_threshold=0.0,
        device="cpu",
        class_map={},
    )

    def predict(self, frame: Frame) -> list[Detection]:
        return [Detection(PERSON, PPEClass.PERSON, 0.9)]


class SwitchableCamera:
    """A fake network camera that can be unplugged and plugged back in."""

    def __init__(self, fps: float = 60.0) -> None:
        self.up = threading.Event()
        self.up.set()
        self.interval = 1 / fps

    def opener(self) -> object:
        if not self.up.is_set():
            raise VideoSourceError("connection refused")
        camera = self

        class Capture:
            def read(self) -> tuple[bool, np.ndarray | None]:
                time.sleep(camera.interval)
                return (True, FRAME) if camera.up.is_set() else (False, None)

            def release(self) -> None:
                pass

        return Capture()

    def factory(self, camera: CameraConfig, config: AppConfig) -> LiveSource:
        return LiveSource(camera, config.capture, opener=self.opener)  # type: ignore[arg-type]


def config_with(*cameras: CameraConfig, **overrides: object) -> AppConfig:
    base: dict[str, object] = {
        "cameras": list(cameras),
        "capture": CaptureConfig(reconnect_initial_delay_s=0.1, reconnect_max_delay_s=0.2),
        "debounce": DebounceConfig(persistence_s=0.3, cooldown_s=600),
        "outputs": OutputsConfig(retry_delays_s=[0.05, 0.1]),
    }
    base.update(overrides)
    return isolated(AppConfig(**base))  # type: ignore[arg-type]


CAM = CameraConfig(id="cam-1", source="rtsp://fake/1")


@pytest.fixture
def camera() -> SwitchableCamera:
    return SwitchableCamera()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, camera: SwitchableCamera) -> Iterator[TestClient]:
    monkeypatch.setenv("PPE_API_KEY", KEY)
    app = create_app(
        config_with(CAM, CameraConfig(id="cam-2", source="rtsp://fake/2", enabled=False)),
        detector=BareHeaded(),
        outputs=[],
        source_factory=camera.factory,
    )
    with TestClient(app) as test_client:
        yield test_client


def status(client: TestClient, camera_id: str) -> dict[str, object]:
    return next(c for c in client.get("/cameras").json() if c["id"] == camera_id)


AUTH = {"X-API-Key": KEY}


class TestCameras:
    def test_enabled_cameras_start_with_the_app_and_disabled_ones_do_not(
        self, client: TestClient
    ) -> None:
        assert wait_for(lambda: status(client, "cam-1")["status"] == "online")
        assert status(client, "cam-2")["status"] == "offline"

    def test_status_reports_fps_last_frame_and_event_count(self, client: TestClient) -> None:
        assert wait_for(lambda: status(client, "cam-1")["events_total"] >= 1, 5)
        cam = status(client, "cam-1")
        assert cam["fps"] > 0
        assert datetime.fromisoformat(cam["last_frame_at"]) > datetime.now(UTC) - timedelta(
            seconds=5
        )
        assert cam["source"] == "rtsp://fake/1"

    def test_start_and_stop(self, client: TestClient) -> None:
        response = client.post("/cameras/cam-2/start", headers=AUTH)
        assert response.status_code == 200 and response.json()["started"] is True
        assert wait_for(lambda: status(client, "cam-2")["status"] == "online")
        assert client.post("/cameras/cam-2/start", headers=AUTH).json()["started"] is False

        stopped = client.post("/cameras/cam-2/stop", headers=AUTH).json()
        assert stopped == {"id": "cam-2", "stopped": True, "status": "offline"}
        assert status(client, "cam-2")["status"] == "offline"

    def test_a_camera_going_offline_shows_reconnecting_then_online(
        self, client: TestClient, camera: SwitchableCamera
    ) -> None:
        assert wait_for(lambda: status(client, "cam-1")["status"] == "online")
        camera.up.clear()  # unplug
        assert wait_for(lambda: status(client, "cam-1")["status"] == "reconnecting")
        camera.up.set()  # plug back in
        assert wait_for(lambda: status(client, "cam-1")["status"] == "online")
        assert status(client, "cam-1")["reconnects"] >= 1

    def test_unknown_camera_is_404(self, client: TestClient) -> None:
        assert client.post("/cameras/nope/start", headers=AUTH).status_code == 404


class TestApiKey:
    @pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": ""}])
    def test_start_and_stop_need_the_right_key(
        self, client: TestClient, headers: dict[str, str]
    ) -> None:
        assert client.post("/cameras/cam-2/start", headers=headers).status_code == 401
        assert client.post("/cameras/cam-1/stop", headers=headers).status_code == 401
        assert status(client, "cam-2")["status"] == "offline"

    def test_without_a_configured_key_control_is_disabled(
        self, monkeypatch: pytest.MonkeyPatch, camera: SwitchableCamera
    ) -> None:
        monkeypatch.delenv("PPE_API_KEY", raising=False)
        app = create_app(
            config_with(), detector=BareHeaded(), outputs=[], source_factory=camera.factory
        )
        with TestClient(app) as c:
            assert c.post("/cameras/cam-1/start", headers=AUTH).status_code == 503

    def test_reading_needs_no_key(self, client: TestClient) -> None:
        for path in ("/cameras", "/events", "/metrics"):
            assert client.get(path).status_code == 200


class TestEvents:
    @pytest.fixture
    def filled(self, client: TestClient) -> TestClient:
        client.post("/cameras/cam-1/stop", headers=AUTH)  # keep the database quiet
        store: EventStore = client.app.state.services.store  # type: ignore[attr-defined]
        for n, (cam, kind, minutes) in enumerate(
            [("gate-1", "no_helmet", 0), ("gate-1", "no_vest", 10), ("gate-2", "no_helmet", 20)]
        ):
            at = datetime(2026, 11, 29, 9, tzinfo=UTC) + timedelta(minutes=minutes)
            store.add(replace(stored_event(100 + n, cam), type=kind, timestamp=at.isoformat()))
        return client

    def test_filter_by_camera_type_and_time(self, filled: TestClient) -> None:
        def ids(**params: str) -> list[str]:
            return [
                e["event_id"]
                for e in filled.get("/events", params=params).json()
                if e["camera_id"] != "cam-1"
            ]

        assert ids(camera="gate-1") == ["evt0101", "evt0100"]
        assert ids(type="no_helmet") == ["evt0102", "evt0100"]
        # 12:05-12:25 in Riyadh is 09:05-09:25 UTC.
        assert ids(since="2026-11-29T12:05:00+03:00", until="2026-11-29T12:25:00+03:00") == [
            "evt0102",
            "evt0101",
        ]

    def test_bad_filters_are_rejected(self, filled: TestClient) -> None:
        assert filled.get("/events", params={"type": "no_gloves"}).status_code == 422
        assert filled.get("/events", params={"since": "2026-11-29T09:00:00"}).status_code == 422
        assert filled.get("/events", params={"limit": 0}).status_code == 422


class TestSnapshots:
    def test_a_real_event_snapshot_is_served(self, client: TestClient) -> None:
        assert wait_for(lambda: any(e["snapshot_url"] for e in client.get("/events").json()), 5)
        event = next(e for e in client.get("/events").json() if e["snapshot_url"])
        response = client.get(event["snapshot_url"])
        assert response.status_code == 200 and response.headers["content-type"] == "image/jpeg"
        assert cv2.imdecode(np.frombuffer(response.content, np.uint8), 1) is not None

    @pytest.mark.parametrize(
        "event_id",
        ["..%2F..%2Fpyproject.toml", "..", "..%5C..%5Cetc", "evt%00", "a" * 65, "x/../../y"],
    )
    def test_path_tricks_in_the_id_are_refused(self, client: TestClient, event_id: str) -> None:
        assert client.get(f"/events/{event_id}/snapshot").status_code == 404

    def test_a_stored_path_outside_the_snapshot_folder_is_refused(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        """Even a tampered database row cannot be used to read another file."""
        outside = tmp_path / "not-a-snapshot.jpg"
        cv2.imwrite(str(outside), FRAME)
        store: EventStore = client.app.state.services.store  # type: ignore[attr-defined]
        for n, path in enumerate([outside, Path("pyproject.toml").resolve()]):
            event = stored_event(900 + n)
            store.add(replace(event, snapshot_path=str(path)))
            assert client.get(f"/events/{event.event_id}/snapshot").status_code == 404

    def test_an_unknown_event_is_404(self, client: TestClient) -> None:
        assert client.get("/events/does-not-exist/snapshot").status_code == 404


def test_metrics_report_queues_drops_and_deliveries(
    monkeypatch: pytest.MonkeyPatch, camera: SwitchableCamera
) -> None:
    output = FakeOutput("webhook")
    app = create_app(
        config_with(CAM), detector=BareHeaded(), outputs=[output], source_factory=camera.factory
    )
    with TestClient(app) as c:
        # Wait on the metric itself: the fake output records a delivery a moment
        # before the dispatcher counts it.
        assert wait_for(
            lambda: c.get("/metrics").json()["outputs"]["by_output"]["webhook"]["sent"] >= 1, 5
        )
        body = c.get("/metrics").json()
    assert set(body) == {"storage", "outputs", "cameras"}
    assert {"queue_depth", "dropped", "stored", "errors"} <= set(body["storage"])
    assert {"queue_depth", "dropped", "by_output"} <= set(body["outputs"])
    webhook = body["outputs"]["by_output"]["webhook"]
    assert webhook["sent"] >= 1 and webhook["failed"] == 0
    assert body["cameras"]["cam-1"]["status"] == "online"


def test_shutdown_with_pending_events_loses_nothing(camera: SwitchableCamera) -> None:
    """Output down at shutdown: every event is stored and still pending; the next start sends it."""
    # Slow retries, so deliveries are mid-retry (pending, not yet given up) at shutdown.
    config = config_with(CAM, outputs=OutputsConfig(retry_delays_s=[30.0, 30.0]))
    quick_exit = config.api.model_copy(update={"shutdown_timeout_s": 0.5})
    dead = FakeOutput("webhook", fail=lambda _n: True)
    app = create_app(
        config.model_copy(update={"api": quick_exit}),
        detector=BareHeaded(),
        outputs=[dead],
        source_factory=camera.factory,
    )
    with TestClient(app) as c:
        assert wait_for(lambda: status(c, "cam-1")["events_since_start"] >= 1, 5)
    # After shutdown: count what the camera fired against what was stored.
    worker = app.state.monitor.workers["cam-1"]
    fired = worker.events
    store = EventStore(config.storage.db_path)
    assert store.count(camera_id="cam-1") == fired
    assert store.outbox_counts() == {"pending": fired}

    healthy = FakeOutput("webhook")
    camera.up.clear()  # no new events in the second run
    again = create_app(
        config, detector=BareHeaded(), outputs=[healthy], source_factory=camera.factory
    )
    with TestClient(again):
        assert wait_for(lambda: len(healthy.delivered) == fired, 5)
    assert store.outbox_counts() == {"sent": fired}


def test_uploads_are_stored_like_camera_events(tmp_path: Path) -> None:
    clip = tmp_path / "upload.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(20):
        writer.write(FRAME)
    writer.release()

    output = FakeOutput("webhook")
    app = create_app(config_with(), detector=BareHeaded(), outputs=[output])
    with TestClient(app) as c, clip.open("rb") as handle:
        body = c.post("/review/upload", files={"file": ("upload.mp4", handle, "video/mp4")}).json()
        assert body["events"]
        assert wait_for(lambda: c.get("/events", params={"camera": "upload"}).json() != [], 5)
        stored = c.get("/events", params={"camera": "upload"}).json()
        assert wait_for(lambda: len(output.delivered) == len(stored), 5)
    assert stored[0]["snapshot_url"]


def test_fps_survives_two_frames_with_the_same_timestamp(camera: SwitchableCamera) -> None:
    """Regression: Windows' ~15 ms clock gave two frames one timestamp -> ZeroDivisionError."""
    from ppe.monitor.camera import CameraWorker

    worker = CameraWorker(CAM, AppConfig(), BareHeaded(), services=None)  # type: ignore[arg-type]
    now = time.monotonic()
    worker._times.extend([now, now])
    assert worker.fps == 0.0


def test_a_file_camera_never_runs_faster_than_its_frame_rate(tmp_path: Path) -> None:
    """Regression: after a slow start it used to race (50 fps from a 30 fps file)."""
    from ppe.monitor.camera import CameraWorker
    from ppe.pipeline.sources import VideoFileSource

    clip = tmp_path / "ten_fps.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for _ in range(30):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()

    worker = CameraWorker(CameraConfig(id="f", source=str(clip)), AppConfig(), BareHeaded(), None)  # type: ignore[arg-type]
    started = time.monotonic()
    with VideoFileSource(clip) as source:
        frames = list(worker._paced(source))
    elapsed = time.monotonic() - started
    assert len(frames) == 30 and elapsed >= 2.8  # 30 frames at 10 fps take ~3 s

    # A stall at the start: the late frames are skipped, not rushed.
    with VideoFileSource(clip) as source:
        paced = worker._paced(source)
        next(paced)
        time.sleep(1.0)  # ten frames' worth of "slow GPU"
        rest = list(paced)
    assert worker._file_skipped >= 8
    assert len(rest) <= 21


def test_detection_runs_at_max_fps_and_frames_between_reuse_the_result(
    camera: SwitchableCamera,
) -> None:
    """60 fps camera, detection capped at 5 fps: all frames shown, ~1 in 12 detected, one event."""
    calls = []

    class Counting(BareHeaded):
        def predict(self, frame: Frame) -> list[Detection]:
            calls.append(time.monotonic())
            return super().predict(frame)

    cam = CAM.model_copy(update={"max_fps": 5.0})
    app = create_app(
        config_with(cam), detector=Counting(), outputs=[], source_factory=camera.factory
    )
    with TestClient(app) as c:
        assert wait_for(lambda: status(c, "cam-1")["events_since_start"] >= 1, 5)
        time.sleep(2.0)
        cam_status = status(c, "cam-1")
    assert cam_status["detect_fps_target"] == 5.0
    assert 3.5 <= cam_status["detect_fps"] <= 6.0
    assert cam_status["fps"] > 3 * cam_status["detect_fps"]  # frames still shown in between
    worker_latest = app.state.monitor.workers["cam-1"].latest
    assert worker_latest is not None and worker_latest[1].assessments  # boxes carried over
    # One person, cooldown 600 s: exactly one event however many frames reused the result.
    assert cam_status["events_since_start"] == 1


def test_per_camera_max_fps_overrides_the_global_one() -> None:
    config = AppConfig(
        cameras=[CameraConfig(id="a", source="0", max_fps=2), CameraConfig(id="b", source="1")]
    )
    assert config.detection_fps(config.camera("a")) == 2
    assert config.detection_fps(config.camera("b")) == 10


class TestSharedDetector:
    def test_one_detector_is_shared_by_every_camera(self, client: TestClient) -> None:
        workers = client.app.state.monitor.workers.values()  # type: ignore[attr-defined]
        assert len({id(w.detector) for w in workers}) == 1
        assert isinstance(next(iter(workers)).detector, SharedDetector)

    def test_two_threads_never_run_inference_at_the_same_time(self) -> None:
        inside = []
        overlaps = []

        class Slow(BareHeaded):
            def predict(self, frame: Frame) -> list[Detection]:
                inside.append(1)
                if len(inside) > 1:
                    overlaps.append(1)
                time.sleep(0.01)
                inside.pop()
                return []

        shared = SharedDetector(Slow())
        threads = [
            threading.Thread(target=lambda: [shared.predict(FRAME) for _ in range(20)])
            for _ in range(3)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert overlaps == []


def test_newest_frame_skips_stale_frames_instead_of_falling_behind() -> None:
    fast = SwitchableCamera(fps=500)
    source = fast.factory(CAM, AppConfig())
    grabber = NewestFrame(source)
    seen = []
    for frame in grabber:
        seen.append(frame.index)
        time.sleep(0.02)  # a slow consumer: 50 fps against a 500 fps stream
        if len(seen) == 10:
            source.stop()
    assert grabber.skipped > 0
    assert seen == sorted(seen) and len(set(seen)) == len(seen)


def test_bound_to_localhost_by_default() -> None:
    root = Path(__file__).resolve().parents[2]
    assert AppConfig().api.host == "127.0.0.1"
    for name in ("make.ps1", "Makefile", "docker/docker-compose.yml"):
        text = (root / name).read_text(encoding="utf-8")
        assert "0.0.0.0" not in text, f"{name} binds to every interface"
