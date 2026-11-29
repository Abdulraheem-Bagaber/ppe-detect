"""A tiny webhook receiver, to watch events arrive. Stand-in for "the other system".

    uv run python scripts/webhook_receiver.py            # listens on 127.0.0.1:9000
    .\\make.ps1 webhook-receiver

For every POST it:
1. checks X-PPE-Signature against PPE_WEBHOOK_SECRET (from .env), and answers
   401 if it does not match -- an unsigned or altered event is refused;
2. ignores a repeat of an event_id it has already accepted (retries are safe);
3. prints the event and the delay from detection to arrival.

Also importable: tests start it in a thread with ``serve()``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ppe.config.secrets import load_env_file
from ppe.outputs.webhook import EVENT_ID_HEADER, SECRET_ENV, SIGNATURE_HEADER, verify_signature

DEFAULT_PORT = 9000


class Receiver:
    """Accepted events and their latencies, shared with the request handler."""

    def __init__(self, secret: str, quiet: bool = False) -> None:
        self.secret = secret
        self.quiet = quiet
        self.accepted: dict[str, dict[str, object]] = {}
        self.latencies_ms: list[float] = []
        self.rejected = 0
        self.duplicates = 0
        self.lock = threading.Lock()

    def handle(self, body: bytes, signature: str | None) -> int:
        if not verify_signature(body, signature, self.secret):
            with self.lock:
                self.rejected += 1
            self._say("REJECTED: bad or missing signature")
            return 401
        event = json.loads(body)
        received = datetime.now(UTC)
        with self.lock:
            if event["event_id"] in self.accepted:
                self.duplicates += 1
                self._say(f"duplicate {event['event_id']} ignored")
                return 200
            self.accepted[event["event_id"]] = event
            latency = None
            if event.get("detected_at"):
                detected = datetime.fromisoformat(event["detected_at"])
                latency = (received - detected).total_seconds() * 1000
                self.latencies_ms.append(latency)
        shown = f"{latency:7.1f} ms" if latency is not None else "      ?"
        self._say(
            f"{received:%H:%M:%S.%f}"[:-3] + f"  {event['type']:<10} {event['camera_id']:<12} "
            f"track #{event['track_id']:<4} latency {shown}  id {event['event_id'][:8]}"
        )
        return 200

    def _say(self, line: str) -> None:
        if not self.quiet:
            print(line, flush=True)


def serve(receiver: Receiver, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def post(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            status = receiver.handle(body, self.headers.get(SIGNATURE_HEADER))
            self.send_response(status)
            self.end_headers()

        def log_message(self, *_: object) -> None:
            pass

    # http.server dispatches POST to a method named do_POST.
    setattr(Handler, "do_POST", Handler.post)  # noqa: B010
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    load_env_file()
    secret = os.environ.get(SECRET_ENV, "")
    if not secret:
        sys.exit(f"{SECRET_ENV} is not set (put it in .env)")
    receiver = Receiver(secret)
    server = serve(receiver, args.port)
    print(
        f"webhook receiver on http://127.0.0.1:{args.port}/events "
        f"(checks {SIGNATURE_HEADER}, dedups by {EVENT_ID_HEADER}); Ctrl+C to stop",
        flush=True,
    )
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        if receiver.latencies_ms:
            ms = sorted(receiver.latencies_ms)
            print(
                f"\n{len(ms)} events | latency median {ms[len(ms) // 2]:.1f} ms, "
                f"max {ms[-1]:.1f} ms | {receiver.rejected} rejected, "
                f"{receiver.duplicates} duplicates"
            )


if __name__ == "__main__":
    main()
