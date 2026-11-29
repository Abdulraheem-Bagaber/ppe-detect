"""The OPEN command sent to a door controller, and how it is signed.

Same scheme as the webhook: HMAC-SHA256 of the exact body bytes in the
``X-PPE-Signature`` header, keyed with a shared secret (``PPE_GATE_SECRET``).

A command is only good once and only briefly:
- ``decision_id`` is unique; the controller refuses one it has seen (replay);
- ``expires_at`` is ``command_ttl_s`` (2 s) after it was issued; the
  controller refuses it after that. The sender never retries an expired
  OPEN: the person it was meant for may have walked away.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta

from ppe.outputs.webhook import SIGNATURE_HEADER, sign, verify_signature

SECRET_ENV = "PPE_GATE_SECRET"
OPEN = "OPEN"

__all__ = ["OPEN", "SECRET_ENV", "SIGNATURE_HEADER", "GateCommand", "sign", "verify_signature"]


@dataclass(frozen=True, slots=True)
class GateCommand:
    decision_id: str
    gate_id: str
    action: str
    issued_at: str  # ISO 8601 UTC
    expires_at: str  # ISO 8601 UTC

    @classmethod
    def open(
        cls, decision_id: str, gate_id: str, ttl_s: float, now: datetime | None = None
    ) -> GateCommand:
        issued = now or datetime.now(UTC)
        return cls(
            decision_id=decision_id,
            gate_id=gate_id,
            action=OPEN,
            issued_at=issued.isoformat(),
            expires_at=(issued + timedelta(seconds=ttl_s)).isoformat(),
        )

    def body(self) -> bytes:
        """Compact, key-sorted JSON: the exact bytes that are signed and sent."""
        return json.dumps(asdict(self), separators=(",", ":"), sort_keys=True).encode()

    @classmethod
    def parse(cls, body: bytes) -> GateCommand:
        data = json.loads(body)
        return cls(**{field: str(data[field]) for field in cls.__dataclass_fields__})

    def expired(self, now: datetime) -> bool:
        return now >= datetime.fromisoformat(self.expires_at)
