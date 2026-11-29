"""MQTT: unit tests with a fake client, and one against the real broker in Docker."""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from ppe.config.schema import MqttConfig
from ppe.config.secrets import load_env_file
from ppe.outputs import DeliveryError
from ppe.outputs.dispatcher import Dispatcher
from ppe.outputs.mqtt import PASSWORD_ENV, USER_ENV, MqttOutput, topic_for
from tests.outputs.helpers import fast_config, store_with, stored_event, wait_for

REPO = Path(__file__).resolve().parents[2]
CONTAINER = "ppe-mosquitto"


class FakeInfo:
    def __init__(self, acked: bool) -> None:
        self.acked = acked

    def wait_for_publish(self, timeout: float) -> None:
        pass

    def is_published(self) -> bool:
        return self.acked


class FakeClient:
    def __init__(self) -> None:
        self.connected = True
        self.acked = True
        self.published: list[tuple[str, bytes, int, bool]] = []
        self.calls: list[str] = []

    def username_pw_set(self, user: str, password: str) -> None:
        self.calls.append(f"login {user}")

    def reconnect_delay_set(self, low: int, high: int) -> None:
        self.calls.append(f"reconnect {low}-{high}")

    def connect_async(self, host: str, port: int) -> None:
        self.calls.append(f"connect_async {host}:{port}")

    def loop_start(self) -> None:
        self.calls.append("loop_start")

    def loop_stop(self) -> None:
        self.calls.append("loop_stop")

    def disconnect(self) -> None:
        self.calls.append("disconnect")

    def is_connected(self) -> bool:
        return self.connected

    def publish(self, topic: str, payload: bytes, qos: int, retain: bool) -> FakeInfo:
        self.published.append((topic, payload, qos, retain))
        return FakeInfo(self.acked)


def fake_output(**config: Any) -> tuple[MqttOutput, FakeClient]:
    client = FakeClient()
    return MqttOutput(MqttConfig(**config), "ppe", "pw", client_factory=lambda: client), client


class TestWithAFakeClient:
    def test_topic_qos_retain_and_payload(self) -> None:
        output, client = fake_output()
        output.deliver(stored_event(camera_id="phone-rtsp"))
        [(topic, payload, qos, retain)] = client.published
        assert topic == "ppe/phone-rtsp/events" == topic_for("ppe", "phone-rtsp")
        assert (qos, retain) == (1, False)
        assert json.loads(payload)["event_id"] == "evt0001"

    def test_it_connects_in_the_background_and_reconnects_by_itself(self) -> None:
        _, client = fake_output(host="broker", port=1884)
        assert client.calls == [
            "login ppe",
            "reconnect 1-10",
            "connect_async broker:1884",
            "loop_start",
        ]

    def test_publishing_while_disconnected_fails_instead_of_queueing(self) -> None:
        output, client = fake_output()
        client.connected = False
        with pytest.raises(DeliveryError, match="not connected"):
            output.deliver(stored_event())
        assert client.published == []

    def test_no_broker_ack_is_a_failed_delivery(self) -> None:
        output, client = fake_output()
        client.acked = False
        with pytest.raises(DeliveryError, match="no broker ack"):
            output.deliver(stored_event())

    def test_a_deliberate_disconnect_is_not_reported_as_a_drop(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        output, _ = fake_output()
        with caplog.at_level(logging.INFO, logger="ppe.outputs.mqtt"):
            output._on_disconnect(None, None, None, "Unexpected disconnection")
            output.close()
            output._on_disconnect(None, None, None, "Normal disconnection")
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1 and "Unexpected" in warnings[0].getMessage()

    def test_close_stops_the_network_thread(self) -> None:
        output, client = fake_output()
        output.close()
        assert client.calls[-2:] == ["loop_stop", "disconnect"]


# --- the real broker ------------------------------------------------------


def _broker_up() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 1883), timeout=1):
            return True
    except OSError:
        return False


def _docker(*args: str) -> None:
    subprocess.run(["docker", *args], check=True, capture_output=True, timeout=60)


requires_broker = pytest.mark.skipif(
    shutil.which("docker") is None or not _broker_up(),
    reason="needs the Mosquitto container: .\\make.ps1 broker",
)


@pytest.mark.docker
@pytest.mark.slow
@requires_broker
def test_broker_down_then_back_up(tmp_path: Path) -> None:
    """Stop the real broker mid-run: deliveries wait and retry, then all arrive."""
    import paho.mqtt.client as mqtt
    from paho.mqtt.enums import CallbackAPIVersion

    load_env_file(REPO / ".env")
    user, password = os.environ[USER_ENV], os.environ[PASSWORD_ENV]

    received: list[str] = []
    subscribed = threading.Event()
    listener = mqtt.Client(CallbackAPIVersion.VERSION2)
    listener.username_pw_set(user, password)
    listener.on_connect = lambda c, *_: (c.subscribe("ppe-test/+/events", qos=1), subscribed.set())
    listener.on_message = lambda _c, _u, m: received.append(json.loads(m.payload)["event_id"])
    listener.reconnect_delay_set(1, 2)
    listener.connect_async("127.0.0.1", 1883)
    listener.loop_start()

    output = MqttOutput(MqttConfig(topic_prefix="ppe-test", ack_timeout_s=1.0), user, password)
    store = store_with(tmp_path, [], [])
    # Enough patience for a broker restart: 1, 2, 4, 8 s.
    dispatcher = Dispatcher(store, [output], fast_config(retry_delays_s=[1, 2, 4, 8])).start()
    try:
        assert subscribed.wait(10) and wait_for(output._client.is_connected, 10)

        first = stored_event(1)
        store.add(first, outputs=["mqtt"])
        dispatcher.submit(first)
        assert wait_for(lambda: "evt0001" in received, 10)

        subscribed.clear()
        _docker("stop", CONTAINER)
        second = stored_event(2)
        store.add(second, outputs=["mqtt"])
        dispatcher.submit(second)
        assert wait_for(lambda: store.deliveries("evt0002")["mqtt"][1] >= 1, 5)
        assert store.deliveries("evt0002")["mqtt"][0] == "pending"  # retrying, not lost

        time.sleep(2)
        _docker("start", CONTAINER)
        # "sent" means the restarted broker acknowledged it (QoS 1 PUBACK).
        assert wait_for(lambda: store.deliveries("evt0002")["mqtt"][0] == "sent", 30)

        # The listener reconnects on its own schedule and may have missed
        # event 2 (not retained, by design). Once it is back, a new event
        # proves the whole reconnected path end to end.
        assert subscribed.wait(15)
        third = stored_event(3)
        store.add(third, outputs=["mqtt"])
        dispatcher.submit(third)
        assert wait_for(lambda: "evt0003" in received, 10)
    finally:
        dispatcher.stop()
        listener.loop_stop()
        if not _broker_up():
            _docker("start", CONTAINER)
    assert store.deliveries("evt0002")["mqtt"][1] >= 2  # it really did have to retry
