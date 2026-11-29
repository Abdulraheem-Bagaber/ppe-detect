"""The mock door controller: signed, unexpired, single-use OPEN commands; relocks itself."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from ppe.config.schema import GateControllerConfig
from ppe.gate.controller import create_gate_app
from ppe.gate.protocol import SIGNATURE_HEADER, GateCommand, sign

SECRET = "gate-test-secret"
T0 = datetime(2026, 11, 29, 9, 0, tzinfo=UTC)


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def gate(clock: Clock) -> TestClient:
    return TestClient(
        create_gate_app(GateControllerConfig(gate_id="gate-1", relock_s=3.0), SECRET, clock)
    )


def send(gate: TestClient, command: GateCommand, secret: str = SECRET) -> object:
    payload = command.body()
    return gate.post(
        "/command", content=payload, headers={SIGNATURE_HEADER: sign(command.body(), secret)}
    )


def open_cmd(
    decision_id: str = "d1", issued: datetime = T0, ttl: float = 2.0, gate_id: str = "gate-1"
) -> GateCommand:
    return GateCommand.open(decision_id, gate_id, ttl, now=issued)


def test_starts_locked(gate: TestClient) -> None:
    assert gate.get("/state").json()["state"] == "locked"


def test_a_valid_open_is_acked_and_opens_the_door(gate: TestClient) -> None:
    response = send(gate, open_cmd())
    assert response.status_code == 200
    ack = response.json()
    assert ack["ack"] is True and ack["decision_id"] == "d1" and ack["state"] == "open"
    assert gate.get("/state").json()["state"] == "open"


def test_the_door_relocks_after_three_seconds(gate: TestClient, clock: Clock) -> None:
    send(gate, open_cmd())
    clock.advance(2.9)
    assert gate.get("/state").json()["state"] == "open"
    clock.advance(0.2)
    assert gate.get("/state").json()["state"] == "locked"


def test_an_expired_command_is_rejected_and_the_door_stays_locked(
    gate: TestClient, clock: Clock
) -> None:
    command = open_cmd(ttl=2.0)
    clock.advance(2.0)  # arrives exactly at expiry
    response = send(gate, command)
    assert response.status_code == 409 and response.json()["detail"] == "expired"
    assert gate.get("/state").json()["state"] == "locked"


def test_a_replayed_command_is_rejected(gate: TestClient, clock: Clock) -> None:
    command = open_cmd()
    assert send(gate, command).status_code == 200
    clock.advance(0.5)  # same command again, still well inside its 2 s TTL
    response = send(gate, command)
    assert response.status_code == 409 and response.json()["detail"] == "replayed"


def test_a_replay_after_the_door_relocked_does_not_reopen_it(
    gate: TestClient, clock: Clock
) -> None:
    command = open_cmd(ttl=60)  # long TTL so only the replay check can stop it
    send(gate, command)
    clock.advance(4)
    assert send(gate, command).status_code == 409
    assert gate.get("/state").json()["state"] == "locked"


def test_a_wrong_signature_is_rejected(gate: TestClient) -> None:
    response = send(gate, open_cmd(), secret="not-the-secret")
    assert response.status_code == 401
    assert gate.get("/state").json()["state"] == "locked"


def test_a_tampered_command_is_rejected(gate: TestClient) -> None:
    """A genuine signature on a command whose expiry was stretched afterwards."""
    genuine = open_cmd(ttl=2.0)
    stretched = open_cmd(ttl=3600)  # same decision, an hour of life
    response = gate.post(
        "/command",
        content=stretched.body(),
        headers={SIGNATURE_HEADER: sign(genuine.body(), SECRET)},
    )
    assert response.status_code == 401
    assert gate.get("/state").json()["state"] == "locked"


def test_a_missing_signature_is_rejected(gate: TestClient) -> None:
    assert gate.post("/command", content=open_cmd().body()).status_code == 401


def test_a_command_for_another_gate_is_rejected(gate: TestClient) -> None:
    response = send(gate, open_cmd(gate_id="gate-9"))
    assert response.status_code == 400
    assert gate.get("/state").json()["state"] == "locked"


def test_every_outcome_is_in_the_history(gate: TestClient, clock: Clock) -> None:
    send(gate, open_cmd("ok"))
    send(gate, open_cmd("ok"))
    send(gate, open_cmd("bad"), secret="wrong")
    outcomes = [
        (h["decision_id"], h["outcome"], h["reason"]) for h in gate.get("/state").json()["history"]
    ]
    assert outcomes == [
        (None, "rejected", "bad signature"),
        ("ok", "rejected", "replayed"),
        ("ok", "opened", None),
    ]


def test_it_will_not_start_without_a_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PPE_GATE_SECRET", raising=False)
    with pytest.raises(RuntimeError, match="PPE_GATE_SECRET"):
        create_gate_app(GateControllerConfig(), secret="")
