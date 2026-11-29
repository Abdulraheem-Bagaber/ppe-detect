"""Milestone XProtect "generic event" sender (stub; not yet tested against XProtect).

XProtect's Event Server accepts generic events as a plain text string over
TCP (default port 1234). An XProtect rule then matches the text -- e.g.
"contains PPE no_helmet" -- and can trigger recording, a bookmark or an
alarm in the VMS. This sender opens a connection, writes one formatted line,
and closes it.

The message comes from a template in config, so it can be shaped to match
whatever expression is configured in the XProtect Management Client. The
fields available to the template are the event JSON's keys.

Retries and the outbox are handled by the dispatcher, like every output.
"""

from __future__ import annotations

import socket
from string import Formatter

from ppe.config.schema import MilestoneConfig
from ppe.outputs.base import DeliveryError
from ppe.storage.events_db import StoredEvent


def render(template: str, event: StoredEvent) -> str:
    """Fill the template from the event JSON. Unknown fields fail loudly, at startup."""
    return template.format(**event.to_json())


def check_template(template: str) -> None:
    """Reject a template that names a field the event does not have."""
    known = set(StoredEvent.__dataclass_fields__)
    for _, field, _, _ in Formatter().parse(template):
        if field is not None and field not in known:
            msg = f"milestone template uses unknown field {{{field}}}; known: {sorted(known)}"
            raise ValueError(msg)


class MilestoneOutput:
    name = "milestone"

    def __init__(self, config: MilestoneConfig) -> None:
        check_template(config.template)
        self.config = config

    def deliver(self, event: StoredEvent) -> None:
        message = render(self.config.template, event) + self.config.terminator
        try:
            with socket.create_connection(
                (self.config.host, self.config.port), timeout=self.config.timeout_s
            ) as connection:
                connection.sendall(message.encode(self.config.encoding))
        except OSError as exc:  # refused, unreachable, timed out
            raise DeliveryError(f"{type(exc).__name__}: {exc}") from exc

    def close(self) -> None:
        """Nothing held open between events."""
