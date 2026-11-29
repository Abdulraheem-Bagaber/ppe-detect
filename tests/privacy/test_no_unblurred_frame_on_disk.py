"""No frame with an unblurred face is ever written to disk (or streamed out).

Two complementary checks:

1. **Behaviour.** Every input frame is a "canary": blocky random noise with a
   lot of fine detail. A person stands at a known place, so we know where
   their head is. Each output path is driven through the real code -- event
   snapshots, the review video, the review contact sheet, the live MJPEG
   stream -- and then the bytes that actually landed on disk (or went out on
   the stream) are decoded. In every one, the head region must have lost its
   detail (blurred), while the body region keeps it (so the test is not
   passing on a black or broken image).

2. **Structure.** Only known modules contain code that writes or encodes
   images. A new image-writing call anywhere else fails the test, so it
   cannot be added without someone checking it goes through the blur.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ppe.api.app import create_app
from ppe.config.schema import AppConfig, StorageConfig
from ppe.core.protocols import DetectorMetadata
from ppe.core.types import BBox, Detection, Frame, PPEClass
from ppe.pipeline.runner import Pipeline
from ppe.storage import EventRecorder, EventStore
from ppe.tracking.bytetrack import NullTracker
from tests.conftest import isolated

SRC = Path(__file__).resolve().parents[2] / "src" / "ppe"
W, H = 320, 320
PERSON = BBox(100, 40, 220, 300)  # head band (top 25%) is y 40..105
HEAD = (slice(60, 100), slice(130, 190))  # inside the head, clear of labels and box lines
BODY = (slice(180, 280), slice(120, 200))  # torso and legs: never blurred
BLURRED_RATIO = 0.35  # head edge detail must drop below 35% of the original


def canary(seed: int = 0) -> Frame:
    """8x8 blocks of random grey: survives video compression, dies under blur."""
    blocks = np.random.default_rng(seed).integers(0, 256, (H // 8, W // 8), dtype=np.uint8)
    image = np.kron(blocks, np.ones((8, 8), dtype=np.uint8))
    return np.dstack([image] * 3)


def detail(image: np.ndarray) -> float:
    """Edge energy: mean absolute Laplacian. High for sharp detail, near zero after a blur.

    Not standard deviation: a blur keeps large light and dark patches (so the
    std can stay high) but erases edges. The first version of this test used
    std and failed on a frame that was correctly blurred.
    """
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(np.abs(cv2.Laplacian(grey, cv2.CV_32F)).mean())


ORIGINAL_HEAD_DETAIL = detail(canary()[HEAD])


def assert_head_blurred(image: np.ndarray, where: str) -> None:
    assert image is not None, f"{where}: nothing decoded"
    image = image[:H, :W]
    head, body = detail(image[HEAD]), detail(image[BODY])
    assert head < ORIGINAL_HEAD_DETAIL * BLURRED_RATIO, (
        f"{where}: head region still sharp (detail {head:.1f} vs original "
        f"{ORIGINAL_HEAD_DETAIL:.1f}) -- an unblurred face would have been written"
    )
    assert body > ORIGINAL_HEAD_DETAIL * 0.5, f"{where}: body blurred too -- image is broken"


class OnePersonNoHelmet:
    """A detector that always sees the same bare-headed person."""

    metadata = DetectorMetadata(
        name="stub",
        weights="none",
        weights_sha256="0" * 64,
        imgsz=W,
        conf_threshold=0.0,
        iou_threshold=0.0,
        device="cpu",
        class_map={},
    )

    def predict(self, frame: Frame) -> list[Detection]:
        return [Detection(PERSON, PPEClass.PERSON, 0.95)]


def canary_video(path: Path, frames: int = 75, fps: float = 25.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for i in range(frames):  # 3 s: long enough for the 2 s event engine to fire
        writer.write(canary(i))
    writer.release()
    return path


# --- 1. behaviour --------------------------------------------------------


def test_the_canary_itself_is_sharp() -> None:
    """Guard: if the input were already smooth, the checks below would prove nothing."""
    with pytest.raises(AssertionError, match="still sharp"):
        assert_head_blurred(canary(), "raw input")


def test_event_snapshots_on_disk_are_blurred(tmp_path: Path) -> None:
    config = AppConfig(
        storage=StorageConfig(db_path=str(tmp_path / "e.db"), snapshot_dir=str(tmp_path / "snaps"))
    )
    pipeline = Pipeline(config, OnePersonNoHelmet(), _StickyTracker())
    recorder = EventRecorder(
        "gate-1", EventStore(config.storage.db_path), config, datetime(2026, 11, 29, tzinfo=UTC)
    )
    stored = []
    for i in range(75):
        frame = canary(i)
        stored += recorder.record(frame, pipeline.process_frame(frame, i, i / 25))
    assert stored, "no event fired, so no snapshot was tested"
    written = list((tmp_path / "snaps").rglob("*.jpg"))
    assert len(written) == len(stored)
    for path in written:
        assert_head_blurred(cv2.imread(str(path)), f"snapshot {path.name}")


@pytest.fixture
def api() -> Iterator[TestClient]:
    with TestClient(create_app(isolated(), detector=OnePersonNoHelmet())) as client:
        client.app.state.detector = OnePersonNoHelmet()  # type: ignore[attr-defined]
        client.app.state.detector_error = None  # type: ignore[attr-defined]
        yield client


def test_review_video_and_contact_sheet_on_disk_are_blurred(
    api: TestClient, tmp_path: Path
) -> None:
    clip = canary_video(tmp_path / "canary.mp4")
    with clip.open("rb") as handle:
        body = api.post(
            "/review/upload", files={"file": ("canary.mp4", handle, "video/mp4")}
        ).json()

    video = tmp_path / "annotated.mp4"
    video.write_bytes(api.get(body["video_url"]).content)
    capture = cv2.VideoCapture(str(video))
    checked = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        assert_head_blurred(frame, f"review video frame {checked}")
        checked += 1
    capture.release()
    assert checked > 0, "the review video had no frames"

    assert body["contact_sheet_url"], "no event fired, so no contact sheet was tested"
    sheet = cv2.imdecode(np.frombuffer(api.get(body["contact_sheet_url"]).content, np.uint8), 1)
    assert_head_blurred(sheet, "contact sheet (first tile)")


def test_the_live_mjpeg_stream_is_blurred(api: TestClient, tmp_path: Path) -> None:
    clip = canary_video(tmp_path / "canary.mp4", frames=10)
    with clip.open("rb") as handle:
        review = api.post("/review/prepare", files={"file": ("c.mp4", handle, "video/mp4")}).json()
    stream = api.get(f"/review/{review['review_id']}/live").content
    jpegs = stream.split(b"\xff\xd8")[1:]  # each JPEG starts with the bytes FF D8
    assert jpegs, "no frames streamed"
    for i, part in enumerate(jpegs):
        frame = cv2.imdecode(np.frombuffer(b"\xff\xd8" + part, np.uint8), 1)
        assert_head_blurred(frame, f"live stream frame {i}")


class _StickyTracker(NullTracker):
    """Gives the one person a stable id, so the event engine can fire."""

    def update(self, detections, frame_index):  # type: ignore[no-untyped-def]
        from ppe.core.types import Track

        return [
            Track(track_id=1, detection=d, frames_seen=1)
            for d in detections
            if d.label is PPEClass.PERSON
        ]


# --- 2. structure --------------------------------------------------------

IMAGE_WRITERS = {"imwrite", "imencode", "VideoWriter", "from_ndarray"}
# module -> the image-writing calls it is allowed to contain. Every one of
# these modules renders through ppe.api.render.annotate, which blurs first.
ALLOWED = {
    "api/render.py": {"from_ndarray"},  # write_video: frames come from annotate()
    "api/routes.py": {"imwrite", "imencode"},  # contact sheet + live stream, via annotate()
    "storage/snapshots.py": {"imwrite"},  # event snapshots, via annotate()
    "monitor/preview.py": {"imencode"},  # dashboard previews, via annotate()
}


def _writer_calls(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            if name in IMAGE_WRITERS:
                found.add(name)
    return found


def test_only_known_modules_write_images() -> None:
    actual = {}
    for path in SRC.rglob("*.py"):
        calls = _writer_calls(path)
        if calls:
            actual[path.relative_to(SRC).as_posix()] = calls
    assert actual == ALLOWED, (
        "image-writing code changed. Make sure the new path blurs faces "
        "(render through ppe.api.render.annotate), then update ALLOWED."
    )


def test_every_allowed_module_renders_through_annotate() -> None:
    for module in ALLOWED:
        source = (SRC / module).read_text(encoding="utf-8")
        assert "annotate(" in source, f"{module} writes images but never calls annotate()"
