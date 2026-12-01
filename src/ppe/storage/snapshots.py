"""Snapshot images: the frame an event fired on, with boxes drawn and faces blurred.

Uses the same renderer as the viewer, so a snapshot looks exactly like what a
person watching the stream would have seen at that moment -- including the
privacy blur, which ``annotate`` applies before drawing anything.
"""

from __future__ import annotations

import logging
from pathlib import Path

from ppe.config.schema import AppConfig
from ppe.core.types import Frame, ViolationEvent
from ppe.pipeline.runner import FrameResult

log = logging.getLogger("ppe.storage")


def snapshot_path(root: str | Path, camera_id: str, day: str, event_id: str) -> Path:
    """``<root>/<camera>/<YYYY-MM-DD>/<event_id>.jpg``: one folder per camera per day."""
    return Path(root) / _safe(camera_id) / day / f"{event_id}.jpg"


def save_snapshot(
    frame: Frame,
    result: FrameResult,
    event: ViolationEvent,
    camera_id: str,
    day: str,
    config: AppConfig,
) -> Path | None:
    """Write the annotated JPEG. Returns its path, or None if it could not be saved.

    Never raises: losing a snapshot must not lose the event. If blurring fails
    in strict mode, the snapshot is skipped rather than written unblurred.
    """
    import cv2

    from ppe.api.render import annotate

    path = snapshot_path(config.storage.snapshot_dir, camera_id, day, event.event_id)
    try:
        image = annotate(frame, result, config)
        path.parent.mkdir(parents=True, exist_ok=True)
        params = [cv2.IMWRITE_JPEG_QUALITY, config.storage.jpeg_quality]
        if not cv2.imwrite(str(path), image, params):
            log.error("snapshot for event %s could not be written to %s", event.event_id, path)
            return None
    except Exception:
        log.exception("snapshot for event %s failed; storing the event without one", event.event_id)
        return None
    return path


def _safe(name: str) -> str:
    """Camera ids become folder names; keep them to characters every OS accepts."""
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name) or "camera"
