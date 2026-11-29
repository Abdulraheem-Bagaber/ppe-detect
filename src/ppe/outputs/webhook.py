"""POST each event as JSON, signed with HMAC-SHA256.

Headers sent with every request:

- ``X-PPE-Signature: sha256=<hex>`` -- HMAC-SHA256 of the exact body bytes,
  keyed with the shared secret (``PPE_WEBHOOK_SECRET``). The receiver
  recomputes it; a mismatch means the body was altered or did not come from
  us, and the request must be rejected.
- ``X-PPE-Event-Id`` -- the idempotency key. Retries resend the same event
  with the same id, so a receiver that already has it can ignore the repeat.
"""

from __future__ import annotations

import hashlib
import hmac

import httpx

from ppe.config.schema import WebhookConfig
from ppe.outputs.base import DeliveryError, event_body
from ppe.storage.events_db import StoredEvent

SIGNATURE_HEADER = "X-PPE-Signature"
EVENT_ID_HEADER = "X-PPE-Event-Id"
SECRET_ENV = "PPE_WEBHOOK_SECRET"


def sign(body: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def verify_signature(body: bytes, header: str | None, secret: str) -> bool:
    """For receivers. Constant-time comparison, so timing reveals nothing."""
    return header is not None and hmac.compare_digest(sign(body, secret), header)


class WebhookOutput:
    name = "webhook"

    def __init__(self, config: WebhookConfig, secret: str) -> None:
        if not secret:
            msg = f"webhook needs a signing secret in {SECRET_ENV}"
            raise ValueError(msg)
        self.config = config
        self._secret = secret
        self._client = httpx.Client(timeout=config.timeout_s)

    def deliver(self, event: StoredEvent) -> None:
        body = event_body(event)
        headers = {
            "Content-Type": "application/json",
            SIGNATURE_HEADER: sign(body, self._secret),
            EVENT_ID_HEADER: event.event_id,
        }
        try:
            response = self._client.post(self.config.url, content=body, headers=headers)
        except httpx.HTTPError as exc:  # timeout, refused, DNS ...
            raise DeliveryError(f"{type(exc).__name__}: {exc}") from exc
        if not response.is_success:
            raise DeliveryError(f"HTTP {response.status_code}")

    def close(self) -> None:
        self._client.close()
