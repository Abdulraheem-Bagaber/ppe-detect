"""Publish each event to ``<prefix>/<camera_id>/events`` (QoS 1, not retained).

paho-mqtt runs its own network thread (``loop_start``) and reconnects by
itself when the broker goes away. ``deliver`` only counts as a success once
the broker has acknowledged the message (PUBACK for QoS 1); anything else
raises, and the dispatcher retries.

QoS 1 means "at least once": a message can occasionally arrive twice (for
example, if the ack is lost on a reconnect). The payload carries
``event_id``, so a subscriber can drop a repeat.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

from ppe.config.schema import MqttConfig
from ppe.outputs.base import DeliveryError, event_body
from ppe.storage.events_db import StoredEvent

log = logging.getLogger("ppe.outputs.mqtt")

USER_ENV = "PPE_MQTT_USER"
PASSWORD_ENV = "PPE_MQTT_PASSWORD"
RECONNECT_MIN_S, RECONNECT_MAX_S = 1, 10


def topic_for(prefix: str, camera_id: str) -> str:
    return f"{prefix}/{camera_id}/events"


class MqttOutput:
    name = "mqtt"

    def __init__(
        self,
        config: MqttConfig,
        username: str = "",
        password: str = "",
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.config = config
        self._closing = False
        self._client = (client_factory or _new_client)()
        if username:
            self._client.username_pw_set(username, password)
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._client.reconnect_delay_set(RECONNECT_MIN_S, RECONNECT_MAX_S)
        # connect_async: a broker that is down at startup is not an error;
        # the network thread keeps trying in the background.
        self._client.connect_async(config.host, config.port)
        self._client.loop_start()

    def _on_connect(self, _c: Any, _u: Any, _f: Any, reason: Any, _p: Any = None) -> None:
        if getattr(reason, "is_failure", False):
            log.error("mqtt: broker refused the connection: %s", reason)
        else:
            log.info("mqtt: connected to %s:%d", self.config.host, self.config.port)

    def _on_disconnect(self, _c: Any, _u: Any, _f: Any, reason: Any, _p: Any = None) -> None:
        if self._closing:
            log.info("mqtt: disconnected")
        else:
            log.warning("mqtt: disconnected (%s); reconnecting in the background", reason)

    def deliver(self, event: StoredEvent) -> None:
        if not self._client.is_connected():
            # Refuse rather than let paho queue it silently: the outbox, not
            # paho's memory, is what survives a restart.
            raise DeliveryError("broker not connected")
        info = self._client.publish(
            topic_for(self.config.topic_prefix, event.camera_id),
            event_body(event),
            qos=self.config.qos,
            retain=self.config.retain,
        )
        try:
            info.wait_for_publish(timeout=self.config.ack_timeout_s)
        except (RuntimeError, ValueError) as exc:  # paho raises these when the link drops
            raise DeliveryError(f"publish failed: {exc}") from exc
        if not info.is_published():
            raise DeliveryError(f"no broker ack within {self.config.ack_timeout_s}s")

    def close(self) -> None:
        self._closing = True
        self._client.loop_stop()
        self._client.disconnect()


def _new_client() -> mqtt.Client:
    return mqtt.Client(CallbackAPIVersion.VERSION2, client_id="", protocol=mqtt.MQTTv311)
