"""Dashboard backend: Server-Sent Events, preview streams, today's stats, the page."""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import ppe.api.monitor_routes as monitor_routes
from ppe.api.app import create_app
from ppe.monitor.broadcast import SUBSCRIBER_QUEUE, EventBroadcaster
from ppe.monitor.preview import Preview
from tests.monitor.test_monitor_api import (
    AUTH,
    CAM,
    KEY,
    BareHeaded,
    SwitchableCamera,
    config_with,
    status,
)
from tests.outputs.helpers import stored_event, wait_for
from tests.privacy.test_no_unblurred_frame_on_disk import assert_head_blurred, canary


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("PPE_API_KEY", KEY)
    app = create_app(
        config_with(CAM),
        detector=BareHeaded(),
        outputs=[],
        source_factory=SwitchableCamera().factory,
    )
    with TestClient(app) as c:
        yield c


def read_sse(response: object, wanted: int) -> list[dict[str, str]]:
    """Parse Server-Sent Events from a streaming response until `wanted` events arrive."""
    events, current = [], {}
    for line in response.iter_lines():  # type: ignore[attr-defined]
        if line == "":
            if "data" in current:
                events.append(current)
                if len(events) == wanted:
                    break
            current = {}
            continue
        field, _, value = line.partition(": ")
        current[field] = value
    return events


def publish_when_listening(client: TestClient, *events: object) -> threading.Thread:
    services = client.app.state.services  # type: ignore[attr-defined]

    def go() -> None:
        assert wait_for(lambda: services.broadcaster.listeners >= 1, 5)
        for event in events:
            services.broadcaster.publish(event)

    thread = threading.Thread(target=go, daemon=True)
    thread.start()
    return thread


class TestServerSentEvents:
    def test_events_arrive_in_sse_format(self, client: TestClient) -> None:
        client.post("/cameras/cam-1/stop", headers=AUTH)
        first, second = stored_event(1, "gate-1"), stored_event(2, "gate-2")
        publish_when_listening(client, first, second)
        with client.stream("GET", "/events/stream", params={"limit": 2}) as response:
            assert response.headers["content-type"].startswith("text/event-stream")
            messages = read_sse(response, 2)
        assert [m["event"] for m in messages] == ["violation", "violation"]
        assert [m["id"] for m in messages] == ["evt0001", "evt0002"]
        payload = json.loads(messages[0]["data"])
        assert payload["camera_id"] == "gate-1" and payload["type"] == "no_helmet"
        assert "snapshot_url" in payload

    def test_filters_by_camera_and_type(self, client: TestClient) -> None:
        client.post("/cameras/cam-1/stop", headers=AUTH)
        events = [
            stored_event(1, "gate-1"),
            replace(stored_event(2, "gate-2"), type="no_vest"),
            replace(stored_event(3, "gate-2"), type="no_ppe"),
            stored_event(4, "gate-2"),
        ]
        publish_when_listening(client, *events)
        params = {"camera": "gate-2", "type": "no_helmet", "limit": 1}
        with client.stream("GET", "/events/stream", params=params) as response:
            [message] = read_sse(response, 1)
        assert message["id"] == "evt0004"

    def test_a_camera_event_reaches_the_live_feed_end_to_end(self, client: TestClient) -> None:
        with client.stream(
            "GET", "/events/stream", params={"limit": 1, "camera": "cam-1"}
        ) as response:
            [message] = read_sse(response, 1)
        event = json.loads(message["data"])
        assert event["camera_id"] == "cam-1" and event["type"] == "no_ppe"
        assert client.get(event["snapshot_url"]).status_code == 200

    def test_keep_alive_comments_while_idle(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client.post("/cameras/cam-1/stop", headers=AUTH)
        monkeypatch.setattr(monitor_routes, "SSE_HEARTBEAT_S", 0.05)
        publish_when_listening(client)  # nothing to send
        seen = []
        thread = threading.Thread(
            target=lambda: (
                time.sleep(0.5),
                client.app.state.services.broadcaster.publish(stored_event(9)),
            ),  # type: ignore[attr-defined]
            daemon=True,
        )
        thread.start()
        with client.stream("GET", "/events/stream", params={"limit": 1}) as response:
            for line in response.iter_lines():
                seen.append(line)
                if line.startswith("data:"):
                    break
        assert ": keep-alive" in seen

    def test_a_listener_is_removed_when_its_stream_ends(self, client: TestClient) -> None:
        client.post("/cameras/cam-1/stop", headers=AUTH)
        broadcaster = client.app.state.services.broadcaster  # type: ignore[attr-defined]
        publish_when_listening(client, stored_event(1))
        with client.stream("GET", "/events/stream", params={"limit": 1}) as response:
            read_sse(response, 1)
        assert wait_for(lambda: broadcaster.listeners == 0, 2)

    def test_a_slow_listener_drops_its_oldest_and_never_blocks_publishing(self) -> None:
        broadcaster = EventBroadcaster()
        inbox = broadcaster.subscribe()
        started = time.perf_counter()
        for n in range(SUBSCRIBER_QUEUE + 50):
            broadcaster.publish(stored_event(n))
        assert time.perf_counter() - started < 1.0
        assert inbox.qsize() == SUBSCRIBER_QUEUE
        assert inbox.get_nowait().event_id == "evt0050"  # the first 50 were dropped


class TestPreviewStream:
    def test_mjpeg_frames_are_downscaled_jpegs(self, client: TestClient) -> None:
        assert wait_for(lambda: status(client, "cam-1")["status"] == "online")
        body = client.get("/cameras/cam-1/stream", params={"frames": 2}).content
        jpegs = re.findall(rb"\xff\xd8.*?\xff\xd9", body, re.DOTALL)
        assert len(jpegs) == 2
        image = cv2.imdecode(np.frombuffer(jpegs[0], np.uint8), 1)
        assert image is not None and image.shape[1] <= 640

    def test_the_stream_never_runs_detection(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[int] = []

        class Counting(BareHeaded):
            def predict(self, frame: np.ndarray) -> list:  # type: ignore[override]
                calls.append(1)
                return super().predict(frame)

        monkeypatch.setenv("PPE_API_KEY", KEY)
        app = create_app(
            config_with(CAM),
            detector=Counting(),
            outputs=[],
            source_factory=SwitchableCamera().factory,
        )
        with TestClient(app) as c:
            assert wait_for(lambda: len(calls) >= 3)
            c.post("/cameras/cam-1/stop", headers=AUTH)  # no more detection from the camera
            before = len(calls)
            body = c.get("/cameras/cam-1/stream", params={"frames": 1}).content
        assert body.count(b"\xff\xd8") == 1
        assert len(calls) == before

    def test_one_encode_per_frame_however_many_viewers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.storage.test_recorder import frame_with_event

        encodes = []
        real = cv2.imencode
        monkeypatch.setattr(cv2, "imencode", lambda *a, **k: (encodes.append(1), real(*a, **k))[1])
        preview = Preview(config_with())
        frame, result, _ = frame_with_event()
        latest = (frame, result)
        jpegs = [preview.jpeg(latest) for _ in range(5)]
        assert len(encodes) == 1 and len({id(j) for j in jpegs}) == 1

    def test_unknown_camera_is_404(self, client: TestClient) -> None:
        assert client.get("/cameras/nope/stream").status_code == 404

    def test_the_preview_is_blurred(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Same canary check as for files on disk, applied to the live preview."""
        from tests.privacy.test_no_unblurred_frame_on_disk import OnePersonNoHelmet

        class CanaryCamera(SwitchableCamera):
            def opener(self) -> object:
                class Capture:
                    n = 0

                    def read(self) -> tuple[bool, np.ndarray]:
                        time.sleep(1 / 60)
                        Capture.n += 1
                        return True, canary(Capture.n)

                    def release(self) -> None:
                        pass

                return Capture()

        cfg = config_with(CAM)
        app = create_app(
            cfg, detector=OnePersonNoHelmet(), outputs=[], source_factory=CanaryCamera().factory
        )
        with TestClient(app) as c:
            assert wait_for(lambda: status(c, "cam-1")["status"] == "online")
            body = c.get("/cameras/cam-1/stream", params={"frames": 3}).content
        for i, jpeg in enumerate(re.findall(rb"\xff\xd8.*?\xff\xd9", body, re.DOTALL)):
            assert_head_blurred(
                cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1), f"preview frame {i}"
            )


class TestStats:
    def test_today_counts_per_camera_and_type(self, client: TestClient) -> None:
        client.post("/cameras/cam-1/stop", headers=AUTH)
        store = client.app.state.services.store  # type: ignore[attr-defined]
        now = datetime.now(UTC)
        store.add(replace(stored_event(1, "gate-1"), timestamp=now.isoformat()))
        store.add(replace(stored_event(2, "gate-1"), type="no_vest", timestamp=now.isoformat()))
        old = (now - timedelta(days=3)).isoformat()
        store.add(replace(stored_event(3, "gate-2"), timestamp=old))  # not today
        body = client.get("/stats").json()
        assert body["by_camera"]["gate-1"] == 2 and "gate-2" not in body["by_camera"]
        assert body["by_type"]["no_vest"] == 1
        assert body["since"].endswith("T00:00:00+03:00")  # midnight Riyadh

    def test_naive_times_are_rejected(self, client: TestClient) -> None:
        assert client.get("/stats", params={"since": "2026-11-29T00:00:00"}).status_code == 422


class TestPage:
    def test_served_as_plain_html_with_no_external_resources(self, client: TestClient) -> None:
        response = client.get("/dashboard")
        assert response.status_code == 200 and "text/html" in response.headers["content-type"]
        html = response.text
        assert "EventSource" in html and "/events/stream" in html
        assert not re.search(r"""(src|href)=["']https?://""", html), "no CDN or remote assets"

    def test_server_values_are_inserted_as_text_not_html(self, client: TestClient) -> None:
        """Camera ids and event fields come from config and the database: never innerHTML."""
        html = client.get("/dashboard").text
        assert not re.search(
            r"\.(innerHTML|outerHTML)\s*=|insertAdjacentHTML|document\.write", html
        )


class TestShutdownWithOpenStreams:
    """An open dashboard must not keep threads alive, or the server up, after shutdown."""

    def _ends_soon_after_closing(self, client: TestClient, path: str) -> float:
        finished = threading.Event()

        def watch() -> None:
            with client.stream("GET", path) as response:
                for _ in response.iter_bytes():
                    pass
            finished.set()

        threading.Thread(target=watch, daemon=True).start()
        time.sleep(0.5)  # stream is open and idle
        assert not finished.is_set()
        closed_at = time.monotonic()
        client.app.state.closing.set()  # type: ignore[attr-defined]
        assert finished.wait(5), f"{path} kept running after shutdown began"
        return time.monotonic() - closed_at

    def test_the_live_feed_ends_within_a_second(self, client: TestClient) -> None:
        client.post("/cameras/cam-1/stop", headers=AUTH)
        assert self._ends_soon_after_closing(client, "/events/stream") < 2.0
        broadcaster = client.app.state.services.broadcaster  # type: ignore[attr-defined]
        assert wait_for(lambda: broadcaster.listeners == 0, 2)

    def test_a_stopped_cameras_preview_ends_too(self, client: TestClient) -> None:
        """It used to wait forever for a frame that a stopped camera never produces."""
        assert wait_for(lambda: status(client, "cam-1")["status"] == "online")
        client.post("/cameras/cam-1/stop", headers=AUTH)
        assert self._ends_soon_after_closing(client, "/cameras/cam-1/stream") < 2.0


@pytest.mark.slow
def test_a_real_server_shuts_down_promptly_with_a_dashboard_stream_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket

    import httpx
    import uvicorn

    monkeypatch.setenv("PPE_API_KEY", KEY)
    app = create_app(config_with(), detector=BareHeaded(), outputs=[])
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=5
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    assert wait_for(lambda: server.started, 20)

    def listen() -> None:
        try:
            with httpx.stream("GET", f"http://127.0.0.1:{port}/events/stream", timeout=None) as r:
                for _ in r.iter_lines():
                    pass
        except httpx.HTTPError:
            pass

    threading.Thread(target=listen, daemon=True).start()
    broadcaster = app.state.services.broadcaster
    assert wait_for(lambda: broadcaster.listeners == 1, 5)

    started = time.monotonic()
    server.should_exit = True
    thread.join(timeout=20)
    assert not thread.is_alive(), "server still running with a dashboard open"
    assert time.monotonic() - started < 10
    assert wait_for(lambda: broadcaster.listeners == 0, 3), "live-feed thread left behind"
