"""Webhook: signed POSTs, a receiver that rejects bad signatures, retries through a flaky server."""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from scripts.webhook_receiver import Receiver, serve

from ppe.config.schema import WebhookConfig
from ppe.outputs import DeliveryError, build_outputs
from ppe.outputs.base import event_body
from ppe.outputs.dispatcher import Dispatcher
from ppe.outputs.webhook import (
    EVENT_ID_HEADER,
    SIGNATURE_HEADER,
    WebhookOutput,
    sign,
    verify_signature,
)
from tests.outputs.helpers import fast_config, store_with, stored_event

SECRET = "test-secret-not-real"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class FlakyServer:
    """Answers 500 to the first `failures` requests, then 200. Records what it got."""

    def __init__(self, failures: int = 0, delay_s: float = 0.0) -> None:
        self.failures = failures
        self.delay_s = delay_s
        self.requests: list[tuple[bytes, dict[str, str]]] = []
        self.port = free_port()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def post(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                server.requests.append((body, dict(self.headers)))
                time.sleep(server.delay_s)
                ok = len(server.requests) > server.failures
                self.send_response(200 if ok else 500)
                self.end_headers()

            def log_message(self, *_: object) -> None:
                pass

        setattr(Handler, "do_POST", Handler.post)  # noqa: B010 - http.server's naming
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/events"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def flaky() -> Iterator[FlakyServer]:
    server = FlakyServer(failures=2)
    yield server
    server.close()


class TestSignature:
    def test_sign_and_verify(self) -> None:
        body = b'{"a":1}'
        assert verify_signature(body, sign(body, SECRET), SECRET)

    @pytest.mark.parametrize(
        "header",
        [None, "", "sha256=00", sign(b'{"a":1}', "other-secret"), sign(b'{"a":2}', SECRET)],
    )
    def test_anything_else_is_rejected(self, header: str | None) -> None:
        assert not verify_signature(b'{"a":1}', header, SECRET)

    def test_a_webhook_without_a_secret_is_refused(self) -> None:
        with pytest.raises(ValueError, match="PPE_WEBHOOK_SECRET"):
            WebhookOutput(WebhookConfig(), "")

    def test_enabled_but_no_secret_means_no_webhook(self) -> None:
        config = fast_config(webhook=WebhookConfig(enabled=True))
        assert build_outputs(config, environ={}) == []


class TestPosting:
    def test_body_headers_and_signature(self, flaky: FlakyServer) -> None:
        flaky.failures = 0
        event = stored_event()
        output = WebhookOutput(WebhookConfig(url=flaky.url), SECRET)
        output.deliver(event)
        output.close()
        body, headers = flaky.requests[0]
        assert json.loads(body) == event.to_json()
        assert body == event_body(event)
        assert headers[SIGNATURE_HEADER] == sign(body, SECRET)
        assert headers[EVENT_ID_HEADER] == event.event_id

    def test_a_server_error_is_a_failed_delivery(self, flaky: FlakyServer) -> None:
        output = WebhookOutput(WebhookConfig(url=flaky.url), SECRET)
        with pytest.raises(DeliveryError, match="HTTP 500"):
            output.deliver(stored_event())

    def test_the_timeout_is_enforced(self) -> None:
        slow = FlakyServer(delay_s=2.0)
        try:
            output = WebhookOutput(WebhookConfig(url=slow.url, timeout_s=0.3), SECRET)
            started = time.monotonic()
            with pytest.raises(DeliveryError, match="Timeout"):
                output.deliver(stored_event())
            assert time.monotonic() - started < 1.5
        finally:
            slow.close()

    def test_nothing_listening_is_a_failed_delivery(self) -> None:
        output = WebhookOutput(WebhookConfig(url=f"http://127.0.0.1:{free_port()}/x"), SECRET)
        with pytest.raises(DeliveryError, match="ConnectError"):
            output.deliver(stored_event())

    def test_fails_twice_then_succeeds_through_the_dispatcher(
        self, flaky: FlakyServer, tmp_path: Path
    ) -> None:
        event = stored_event()
        store = store_with(tmp_path, [event], ["webhook"])
        output = WebhookOutput(WebhookConfig(url=flaky.url), SECRET)
        dispatcher = Dispatcher(store, [output], fast_config()).start()
        try:
            assert dispatcher.wait_idle(5)
        finally:
            dispatcher.stop()
        status, attempts, _ = store.deliveries(event.event_id)["webhook"]
        assert (status, attempts) == ("sent", 3)
        # Same event, same id, same signature on every attempt: safe to retry.
        assert len({(body, h[EVENT_ID_HEADER]) for body, h in flaky.requests}) == 1


class TestReceiverScript:
    @pytest.fixture
    def receiver(self) -> Iterator[tuple[Receiver, str]]:
        receiver = Receiver(SECRET, quiet=True)
        port = free_port()
        server = serve(receiver, port)
        yield receiver, f"http://127.0.0.1:{port}/events"
        server.shutdown()

    def test_a_correctly_signed_event_is_accepted(self, receiver: tuple[Receiver, str]) -> None:
        rx, url = receiver
        body = event_body(stored_event())
        response = httpx.post(url, content=body, headers={SIGNATURE_HEADER: sign(body, SECRET)})
        assert response.status_code == 200
        assert "evt0001" in rx.accepted

    def test_a_wrong_signature_is_rejected_with_401(self, receiver: tuple[Receiver, str]) -> None:
        rx, url = receiver
        body = event_body(stored_event())
        forged = sign(body, "attacker-guess")
        response = httpx.post(url, content=body, headers={SIGNATURE_HEADER: forged})
        assert response.status_code == 401
        assert rx.accepted == {} and rx.rejected == 1

    def test_a_tampered_body_is_rejected(self, receiver: tuple[Receiver, str]) -> None:
        rx, url = receiver
        body = event_body(stored_event())
        signature = sign(body, SECRET)
        tampered = body.replace(b"no_helmet", b"no_vest__")
        response = httpx.post(url, content=tampered, headers={SIGNATURE_HEADER: signature})
        assert response.status_code == 401
        assert rx.rejected == 1 and rx.accepted == {}

    def test_a_retried_event_is_only_counted_once(self, receiver: tuple[Receiver, str]) -> None:
        rx, url = receiver
        body = event_body(stored_event())
        for _ in range(3):
            httpx.post(url, content=body, headers={SIGNATURE_HEADER: sign(body, SECRET)})
        assert len(rx.accepted) == 1 and rx.duplicates == 2
