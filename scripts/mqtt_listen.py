"""Subscribe to ppe/+/events and print each event as it arrives, with its latency.

    uv run python scripts/mqtt_listen.py
    .\\make.ps1 mqtt-listen

Logs in with PPE_MQTT_USER / PPE_MQTT_PASSWORD from .env. QoS 1 can deliver a
message twice; repeats of an event_id are shown as duplicates and not counted.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
from datetime import UTC, datetime
from typing import Any

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

from ppe.config import load_config
from ppe.config.secrets import load_env_file
from ppe.outputs.mqtt import PASSWORD_ENV, USER_ENV


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--topic", default=None, help="Default: <topic_prefix>/+/events")
    args = parser.parse_args()

    load_env_file()
    cfg = load_config().outputs.mqtt
    topic = args.topic or f"{cfg.topic_prefix}/+/events"
    seen: set[str] = set()
    latencies: list[float] = []

    def on_connect(client: Any, _u: Any, _f: Any, reason: Any, _p: Any = None) -> None:
        if reason.is_failure:
            print(f"broker refused the login: {reason}", flush=True)
            return
        client.subscribe(topic, qos=1)
        print(f"listening on {topic} at {cfg.host}:{cfg.port}; Ctrl+C to stop", flush=True)

    def on_message(_c: Any, _u: Any, message: Any) -> None:
        received = datetime.now(UTC)
        event = json.loads(message.payload)
        if event["event_id"] in seen:
            print(f"duplicate {event['event_id'][:8]} (QoS 1 redelivery) ignored", flush=True)
            return
        seen.add(event["event_id"])
        latency = ""
        if event.get("detected_at"):
            ms = (received - datetime.fromisoformat(event["detected_at"])).total_seconds() * 1000
            latencies.append(ms)
            latency = f"latency {ms:7.1f} ms"
        print(
            f"{received:%H:%M:%S.%f}"[:-3] + f"  {message.topic:<28} {event['type']:<10} "
            f"track #{event['track_id']:<4} {latency}  id {event['event_id'][:8]}",
            flush=True,
        )

    client = mqtt.Client(CallbackAPIVersion.VERSION2)
    client.username_pw_set(os.environ.get(USER_ENV, ""), os.environ.get(PASSWORD_ENV, ""))
    client.on_connect = on_connect
    client.on_message = on_message
    client.reconnect_delay_set(1, 10)
    client.connect_async(cfg.host, cfg.port)
    client.loop_start()
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        client.loop_stop()
        if latencies:
            ms = sorted(latencies)
            print(f"\n{len(ms)} events | median {ms[len(ms) // 2]:.1f} ms, max {ms[-1]:.1f} ms")


if __name__ == "__main__":
    main()
