"""Badge swipe end to end: real app, fake camera, stub detector, in-process door controller."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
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
    GateConfig,
    GateControllerConfig,
    GatePolicyConfig,
    OutputsConfig,
)
from ppe.core.errors import VideoSourceError
from ppe.core.protocols import DetectorMetadata
from ppe.core.types import Detection, Frame
from ppe.gate.controller import create_gate_app
from ppe.pipeline.sources import LiveSource
from tests.conftest import isolated
from tests.gate.test_check import worker
from tests.outputs.helpers import wait_for

KEY, SECRET = "gate-api-key", "gate-secret"
AUTH = {"X-API-Key": KEY}
FRAME = np.full((480, 640, 3), 90, dtype=np.uint8)
CAM = CameraConfig(id="cam-1", source="rtsp://fake/1", max_fps=30)


@dataclass
class Scene:
    """What the stub detector 'sees'. Tests change it while a check runs."""

    people: list[list[Detection]] = field(default_factory=lambda: [worker()])
    flicker_every: int = 0  # 0 = steady; n = drop the vest on every n-th frame
    frames: int = 0

    def detections(self) -> list[Detection]:
        self.frames += 1
        found = [d for person in self.people for d in person]
        if self.flicker_every and self.frames % self.flicker_every == 0:
            found = [d for d in found if d.label.value != "vest"]
        return found


class SceneDetector:
    metadata = DetectorMetadata(
        name="scene",
        weights="none",
        weights_sha256="0" * 64,
        imgsz=640,
        conf_threshold=0.0,
        iou_threshold=0.0,
        device="cpu",
        class_map={},
    )

    def __init__(self, scene: Scene) -> None:
        self.scene = scene

    def predict(self, frame: Frame) -> list[Detection]:
        return self.scene.detections()


class Camera:
    """A 30 fps fake network camera that can be unplugged."""

    def __init__(self) -> None:
        self.up = threading.Event()
        self.up.set()

    def factory(self, camera: CameraConfig, config: AppConfig) -> LiveSource:
        def opener() -> object:
            if not self.up.is_set():
                raise VideoSourceError("connection refused")
            outer = self

            class Capture:
                def read(self) -> tuple[bool, np.ndarray | None]:
                    time.sleep(1 / 30)
                    return (True, FRAME) if outer.up.is_set() else (False, None)

                def release(self) -> None:
                    pass

            return Capture()

        return LiveSource(camera, config.capture, opener=opener)  # type: ignore[arg-type]


class CountingController:
    """Wraps the real controller app, counting the commands it receives."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.app = create_gate_app(GateControllerConfig(gate_id="gate-1", relock_s=3.0), SECRET)
        self.client = TestClient(self.app)
        self.commands = 0
        self.delay_s = delay_s

    def post(self, url: str, **kwargs: object) -> object:
        self.commands += 1
        if self.delay_s:
            import httpx

            time.sleep(min(self.delay_s, float(kwargs.get("timeout", 1))))  # type: ignore[arg-type]
            raise httpx.ReadTimeout("no ack in time")
        kwargs.pop("timeout", None)  # the in-process TestClient ignores timeouts and warns
        return self.client.post("/command", **kwargs)  # type: ignore[arg-type]

    def get(self, url: str, **kwargs: object) -> object:
        return self.client.get("/state")

    def close(self) -> None:
        self.client.close()


POLICY = GatePolicyConfig(min_confidence=0.6, hold_s=0.5, decision_timeout_s=2.0, command_ttl_s=2.0)


def make_app(
    scene: Scene,
    camera: Camera,
    controller: object,
    policy: GatePolicyConfig = POLICY,
    controller_url: str = "http://controller.test",
) -> object:
    config = isolated(
        AppConfig(
            cameras=[CAM],
            gates=[GateConfig(id="gate-1", camera_id="cam-1", controller_url=controller_url)],
            gate_policy=policy,
            capture=CaptureConfig(reconnect_initial_delay_s=0.1, reconnect_max_delay_s=0.2),
            outputs=OutputsConfig(),
        )
    )
    return create_app(
        config,
        detector=SceneDetector(scene),
        outputs=[],
        source_factory=camera.factory,
        gate_client=controller,
        gate_secret=SECRET,
    )


@pytest.fixture
def scene() -> Scene:
    return Scene()


@pytest.fixture
def camera() -> Camera:
    return Camera()


@pytest.fixture
def controller() -> CountingController:
    return CountingController()


@pytest.fixture
def api(
    monkeypatch: pytest.MonkeyPatch, scene: Scene, camera: Camera, controller: CountingController
) -> Iterator[TestClient]:
    monkeypatch.setenv("PPE_API_KEY", KEY)
    with TestClient(make_app(scene, camera, controller)) as client:  # type: ignore[arg-type]
        assert wait_for(lambda: client.get("/gates").json()[0]["camera_status"] == "online", 5)
        yield client


def swipe(api: TestClient) -> dict[str, object]:
    response = api.post("/gates/gate-1/swipe", headers=AUTH, json={"badge_id": "B-17"})
    assert response.status_code == 200, response.text
    return response.json()


class TestDecisions:
    def test_compliant_worker_opens_the_door(
        self, api: TestClient, controller: CountingController
    ) -> None:
        decision = swipe(api)
        assert decision["decision"] == "OPEN", decision["reason"]
        assert (
            "helmet and vest confirmed" in decision["reason"]
            and "acknowledged" in decision["reason"]
        )
        assert decision["duration_ms"] >= 500  # the 0.5 s hold, at least
        assert (decision["helmet_conf"], decision["vest_conf"]) == (0.8, 0.8)
        assert controller.commands == 1
        assert api.get("/gates").json()[0]["controller"]["state"] == "open"

    def test_helmet_only_is_denied(
        self, api: TestClient, scene: Scene, controller: CountingController
    ) -> None:
        scene.people = [worker(vest=None)]
        decision = swipe(api)
        assert decision["decision"] == "DENY"
        assert decision["reason"] == "no decision within 2 s: vest not detected"
        assert controller.commands == 0  # nothing was ever sent to the door

    def test_two_people_are_denied_at_once(self, api: TestClient, scene: Scene) -> None:
        scene.people = [worker(x=100), worker(x=400)]
        started = time.monotonic()
        decision = swipe(api)
        assert decision["decision"] == "DENY"
        assert decision["reason"] == "2 people in the gate zone (one at a time)"
        assert time.monotonic() - started < 1.0  # no need to wait out the timeout

    def test_nobody_there_times_out_into_deny(self, api: TestClient, scene: Scene) -> None:
        scene.people = []
        decision = swipe(api)
        assert decision["decision"] == "DENY"
        assert decision["reason"] == "no decision within 2 s: no person in the gate zone"

    def test_a_flickering_vest_resets_the_check_and_never_opens(
        self, api: TestClient, scene: Scene, controller: CountingController
    ) -> None:
        scene.flicker_every = 5  # vest missing on every 5th frame (~6 times a second)
        decision = swipe(api)
        assert decision["decision"] == "DENY" and "vest not detected" in decision["reason"]
        assert controller.commands == 0

    def test_a_weak_vest_is_not_enough(self, api: TestClient, scene: Scene) -> None:
        scene.people = [worker(vest=0.45)]
        decision = swipe(api)
        assert (
            decision["decision"] == "DENY" and "vest confidence 0.45 < 0.60" in decision["reason"]
        )


class TestFailSecure:
    def test_camera_offline_is_denied_without_waiting(
        self, api: TestClient, camera: Camera
    ) -> None:
        camera.up.clear()
        assert wait_for(lambda: api.get("/gates").json()[0]["camera_status"] == "reconnecting", 5)
        started = time.monotonic()
        decision = swipe(api)
        assert (
            decision["decision"] == "DENY" and decision["reason"] == "camera cam-1 is reconnecting"
        )
        assert time.monotonic() - started < 0.5

    def test_camera_dropping_during_the_check_is_denied(
        self, api: TestClient, camera: Camera, scene: Scene
    ) -> None:
        scene.people = []  # nothing to approve, so the check is still running...
        threading.Timer(0.3, camera.up.clear).start()  # ...when the camera drops
        decision = swipe(api)
        assert decision["decision"] == "DENY"
        assert decision["reason"] == "camera cam-1 went reconnecting during the check"

    def test_gate_controller_down_is_denied(
        self, monkeypatch: pytest.MonkeyPatch, scene: Scene, camera: Camera
    ) -> None:
        import httpx

        monkeypatch.setenv("PPE_API_KEY", KEY)
        # A real HTTP client and an address where nothing listens.
        app = make_app(scene, camera, httpx.Client(), controller_url="http://127.0.0.1:1")
        with TestClient(app) as client:  # type: ignore[arg-type]
            assert wait_for(lambda: client.get("/gates").json()[0]["camera_status"] == "online", 5)
            assert client.get("/gates").json()[0]["controller"]["state"] == "unreachable"
            decision = swipe(client)
        assert decision["decision"] == "DENY"
        # Linux refuses at once; Windows retries a closed port, so it can time out instead.
        assert decision["reason"].startswith(
            ("gate did not acknowledge: ConnectError", "gate did not acknowledge: ConnectTimeout")
        )

    def test_no_ack_in_time_is_denied_and_never_retried(
        self, monkeypatch: pytest.MonkeyPatch, scene: Scene, camera: Camera
    ) -> None:
        monkeypatch.setenv("PPE_API_KEY", KEY)
        silent = CountingController(delay_s=5)  # swallows the command, never answers in time
        with TestClient(make_app(scene, camera, silent)) as client:  # type: ignore[arg-type]
            assert wait_for(lambda: client.get("/gates").json()[0]["camera_status"] == "online", 5)
            decision = swipe(client)
            time.sleep(2.5)  # past the command's 2 s TTL: a retry would show up now
        assert decision["decision"] == "DENY"
        assert decision["reason"].startswith("gate did not acknowledge: ReadTimeout")
        assert silent.commands == 1

    def test_without_the_gate_secret_nothing_opens(
        self,
        monkeypatch: pytest.MonkeyPatch,
        scene: Scene,
        camera: Camera,
        controller: CountingController,
    ) -> None:
        monkeypatch.setenv("PPE_API_KEY", KEY)
        monkeypatch.delenv("PPE_GATE_SECRET", raising=False)
        app = make_app(scene, camera, controller)
        with TestClient(app) as client:  # type: ignore[arg-type]
            client.app.state.gates._secret = ""  # type: ignore[attr-defined]
            assert wait_for(lambda: client.get("/gates").json()[0]["camera_status"] == "online", 5)
            decision = swipe(client)
        assert decision["decision"] == "DENY" and "gate secret not configured" in decision["reason"]


class TestRecordAndApi:
    def test_every_decision_is_stored_with_a_blurred_snapshot(
        self, api: TestClient, scene: Scene
    ) -> None:
        opened = swipe(api)
        scene.people = [worker(vest=None)]
        denied = swipe(api)
        listed = api.get("/gates/decisions").json()
        assert [d["decision_id"] for d in listed] == [denied["decision_id"], opened["decision_id"]]
        assert listed[0]["badge_id"] == "B-17"
        for d in listed:
            image = api.get(d["snapshot_url"])
            assert image.status_code == 200 and image.headers["content-type"] == "image/jpeg"
            assert cv2.imdecode(np.frombuffer(image.content, np.uint8), 1) is not None
        swiped = datetime.fromisoformat(listed[0]["swiped_at"])
        assert datetime.fromisoformat(listed[0]["decided_at"]) >= swiped
        assert swiped.tzinfo == UTC or swiped.utcoffset().total_seconds() == 0

    def test_decisions_reach_the_dashboard_feed(self, api: TestClient) -> None:
        from tests.monitor.test_dashboard import read_sse

        result: dict[str, object] = {}
        thread = threading.Thread(target=lambda: result.update(swipe(api)))

        def start_when_listening() -> None:
            assert wait_for(lambda: api.app.state.services.broadcaster.listeners >= 1, 5)  # type: ignore[attr-defined]
            thread.start()

        threading.Thread(target=start_when_listening, daemon=True).start()
        with api.stream(
            "GET", "/events/stream", params={"limit": 1, "camera": "cam-1"}
        ) as response:
            messages = read_sse(response, 1)
        thread.join(10)
        assert messages[0]["event"] == "gate"
        assert messages[0]["id"] == result["decision_id"]

    def test_swiping_needs_the_api_key(self, api: TestClient) -> None:
        assert api.post("/gates/gate-1/swipe").status_code == 401
        assert api.post("/gates/gate-1/swipe", headers={"X-API-Key": "nope"}).status_code == 401

    def test_unknown_gate_is_404(self, api: TestClient) -> None:
        assert api.post("/gates/gate-9/swipe", headers=AUTH).status_code == 404

    def test_one_check_at_a_time_per_gate(self, api: TestClient, scene: Scene) -> None:
        scene.people = []  # keeps the first check running for its full 2 s
        first = threading.Thread(target=lambda: swipe(api))
        first.start()
        assert wait_for(lambda: api.get("/gates").json()[0]["checking"], 2)
        assert api.post("/gates/gate-1/swipe", headers=AUTH).status_code == 409
        first.join(5)

    def test_snapshot_path_tricks_are_refused(self, api: TestClient) -> None:
        for bad in ("..%2F..%2Fpyproject.toml", "nope", "a" * 65):
            assert api.get(f"/gates/decisions/{bad}/snapshot").status_code == 404


def test_a_gate_must_watch_a_configured_camera() -> None:
    with pytest.raises(ValueError, match="not configured"):
        AppConfig(cameras=[CAM], gates=[GateConfig(id="g", camera_id="cam-9")])


def test_zone_points_must_be_fractions() -> None:
    with pytest.raises(ValueError, match="fractions"):
        GateConfig(id="g", camera_id="c", zone=[(0, 0), (640, 0), (640, 480)])


def test_readme_says_egress_must_not_depend_on_this() -> None:
    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8").lower()
    assert "emergency egress" in readme
