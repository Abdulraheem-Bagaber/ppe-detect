"""What every output (webhook, MQTT, Milestone) has to provide."""

from __future__ import annotations

import json
from typing import Protocol

from ppe.core.errors import PPEError
from ppe.storage.events_db import StoredEvent


class DeliveryError(PPEError):
    """One delivery attempt failed. The dispatcher decides whether to retry."""


class Output(Protocol):
    name: str

    def deliver(self, event: StoredEvent) -> None:
        """Send one event. Return on success; raise DeliveryError (or anything) on failure."""
        ...

    def close(self) -> None: ...


def event_body(event: StoredEvent) -> bytes:
    """The exact bytes sent. Compact and key-sorted, so a signature is reproducible."""
    return json.dumps(event.to_json(), separators=(",", ":"), sort_keys=True).encode()
