"""Camera config: one `source` string decides the kind, ids are unique."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from ppe.config import AppConfig, load_config
from ppe.config.schema import CameraConfig, CaptureConfig

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestCameraKind:
    @pytest.mark.parametrize(
        ("source", "kind"),
        [
            ("rtsp://192.168.0.203:8554/live", "stream"),
            ("RTSP://host/path", "stream"),
            ("rtsps://host/path", "stream"),
            ("http://192.168.0.203:8081/video", "stream"),
            ("https://cam.example/video", "stream"),
            ("0", "webcam"),
            ("1", "webcam"),
            (" 2 ", "webcam"),
            ("data/clips/site.mp4", "file"),
            (r"C:\videos\site.mp4", "file"),
        ],
    )
    def test_kind_is_inferred_from_source(self, source: str, kind: str) -> None:
        assert CameraConfig(id="c", source=source).kind == kind

    def test_empty_id_or_source_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            CameraConfig(id="", source="0")
        with pytest.raises(ValidationError):
            CameraConfig(id="c", source="")

    def test_cameras_are_enabled_unless_said_otherwise(self) -> None:
        assert CameraConfig(id="c", source="0").enabled is True


class TestCameraList:
    def test_duplicate_ids_are_rejected(self) -> None:
        with pytest.raises(ValidationError, match="unique"):
            AppConfig(cameras=[{"id": "a", "source": "0"}, {"id": "a", "source": "1"}])

    def test_lookup_by_id(self) -> None:
        config = AppConfig(cameras=[{"id": "gate-1", "source": "0"}])
        assert config.camera("gate-1").source == "0"

    def test_unknown_id_lists_the_known_ones(self) -> None:
        config = AppConfig(cameras=[{"id": "gate-1", "source": "0"}])
        with pytest.raises(KeyError, match="gate-1"):
            config.camera("nope")


class TestCaptureConfig:
    def test_max_delay_below_initial_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            CaptureConfig(reconnect_initial_delay_s=10, reconnect_max_delay_s=1)

    def test_unknown_rtsp_transport_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            CaptureConfig(rtsp_transport="carrier-pigeon")


class TestCommittedCameras:
    """The cameras the project is actually tested with."""

    def test_the_three_cameras_and_their_kinds(self) -> None:
        config = load_config(REPO_ROOT / "configs" / "default.yaml")
        found = {c.id: (c.kind, c.enabled) for c in config.cameras}
        assert found == {
            "phone-rtsp": ("stream", True),
            "phone-mjpeg": ("stream", True),
            "laptop-1": ("webcam", False),
        }
