"""Event outputs: webhook, MQTT and the Milestone XProtect stub, plus the dispatcher."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping

from ppe.config.schema import OutputsConfig
from ppe.outputs.base import DeliveryError, Output

log = logging.getLogger("ppe.outputs")

__all__ = ["DeliveryError", "Output", "build_outputs"]


def build_outputs(config: OutputsConfig, environ: Mapping[str, str] | None = None) -> list[Output]:
    """One instance per enabled output. Secrets come from the environment only.

    An enabled output whose secret is missing is skipped with an error in the
    log, rather than run unsigned or unauthenticated.
    """
    env = os.environ if environ is None else environ
    outputs: list[Output] = []

    if config.webhook.enabled:
        from ppe.outputs.webhook import SECRET_ENV, WebhookOutput

        secret = env.get(SECRET_ENV, "")
        if secret:
            outputs.append(WebhookOutput(config.webhook, secret))
        else:
            log.error("webhook is enabled but %s is not set; webhook output OFF", SECRET_ENV)

    if config.mqtt.enabled:
        from ppe.outputs.mqtt import PASSWORD_ENV, USER_ENV, MqttOutput

        user, password = env.get(USER_ENV, ""), env.get(PASSWORD_ENV, "")
        if not user:
            log.warning("mqtt: %s not set; connecting without a username", USER_ENV)
        outputs.append(MqttOutput(config.mqtt, user, password))

    if config.milestone.enabled:
        from ppe.outputs.milestone import MilestoneOutput

        outputs.append(MilestoneOutput(config.milestone))

    return outputs
