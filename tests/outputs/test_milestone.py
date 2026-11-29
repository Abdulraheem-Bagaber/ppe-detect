"""Milestone XProtect generic-event sender, against a local TCP server standing in for XProtect."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from ppe.config import load_config
from ppe.config.schema import MilestoneConfig, OutputsConfig
from ppe.outputs import DeliveryError, build_outputs
from ppe.outputs.dispatcher import Dispatcher
from ppe.outputs.milestone import MilestoneOutput, check_template, render
from tests.outputs.helpers import fast_config, store_with, stored_event, wait_for

REPO = Path(__file__).resolve().parents[2]


class FakeEventServer:
    """Accepts connections and keeps everything each one sent, like XProtect's port 1234."""

    def __init__(self) -> None:
        self.messages: list[bytes] = []
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen()
        self.port = int(self.sock.getsockname()[1])
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while True:
            try:
                connection, _ = self.sock.accept()
            except OSError:
                return
            with connection:
                chunks = []
                while data := connection.recv(4096):
                    chunks.append(data)
                self.messages.append(b"".join(chunks))

    def close(self) -> None:
        self.sock.close()


@pytest.fixture
def xprotect() -> Iterator[FakeEventServer]:
    server = FakeEventServer()
    yield server
    server.close()


def test_one_line_per_event_in_the_configured_format(xprotect: FakeEventServer) -> None:
    output = MilestoneOutput(MilestoneConfig(port=xprotect.port))
    output.deliver(stored_event(7, camera_id="gate-1"))
    assert wait_for(lambda: len(xprotect.messages) == 1)
    assert xprotect.messages[0] == b"PPE no_helmet camera=gate-1 track=7 event=evt0007\r\n"


def test_the_template_can_be_reshaped_for_an_xprotect_rule(xprotect: FakeEventServer) -> None:
    config = MilestoneConfig(
        port=xprotect.port, template="{camera_id};{type};{confidence}", terminator="\n"
    )
    MilestoneOutput(config).deliver(stored_event())
    assert wait_for(lambda: xprotect.messages == [b"gate-1;no_helmet;0.9\n"])


def test_a_template_with_an_unknown_field_is_refused_at_startup() -> None:
    with pytest.raises(ValueError, match=r"unknown field \{worker_name\}"):
        MilestoneOutput(MilestoneConfig(template="PPE {worker_name}"))


def test_every_documented_field_renders() -> None:
    template = " ".join(
        f"{{{f}}}"
        for f in (
            "event_id",
            "camera_id",
            "type",
            "track_id",
            "confidence",
            "timestamp",
            "snapshot_path",
        )
    )
    check_template(template)
    assert "evt0001" in render(template, stored_event())


def test_nothing_listening_is_a_failed_delivery() -> None:
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    # Linux refuses at once; Windows retries a closed port for ~2 s, so the timeout fires first.
    with pytest.raises(DeliveryError, match=r"ConnectionRefused|Timeout"):
        MilestoneOutput(MilestoneConfig(port=port, timeout_s=1.0)).deliver(stored_event())


def test_an_unreachable_host_times_out_within_the_limit() -> None:
    output = MilestoneOutput(MilestoneConfig(host="10.255.255.1", timeout_s=0.5))
    started = time.monotonic()
    with pytest.raises(DeliveryError):
        output.deliver(stored_event())
    assert time.monotonic() - started < 3.0


def test_retried_through_the_dispatcher_until_xprotect_is_up(tmp_path: Path) -> None:
    """XProtect down at first; the outbox keeps retrying, then the event lands."""
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = int(probe.getsockname()[1])
    probe.close()

    event = stored_event()
    store = store_with(tmp_path, [event], ["milestone"])
    output = MilestoneOutput(MilestoneConfig(port=port, timeout_s=0.5))
    dispatcher = Dispatcher(
        store, [output], fast_config(retry_delays_s=[0.3, 0.3, 0.5, 1.0])
    ).start()
    server = None
    try:
        assert wait_for(lambda: store.deliveries(event.event_id)["milestone"][1] >= 1)
        server = socket.socket()
        server.bind(("127.0.0.1", port))
        server.listen()
        received: list[bytes] = []

        def accept() -> None:
            connection, _ = server.accept()  # type: ignore[union-attr]
            with connection:
                received.append(connection.recv(4096))

        threading.Thread(target=accept, daemon=True).start()
        assert dispatcher.wait_idle(10)
    finally:
        dispatcher.stop()
        if server is not None:
            server.close()
    status, attempts, _ = store.deliveries(event.event_id)["milestone"]
    assert status == "sent" and attempts >= 2
    assert received and received[0].startswith(b"PPE no_helmet")


def test_off_by_default_and_built_when_enabled() -> None:
    config = load_config(REPO / "configs" / "default.yaml").outputs
    assert config.milestone.enabled is False
    on = OutputsConfig(milestone=MilestoneConfig(enabled=True))
    assert [o.name for o in build_outputs(on, environ={})] == ["milestone"]
