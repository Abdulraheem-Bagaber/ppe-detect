"""Camera credentials: injected at runtime, never shown.

The leak tests use a distinctive password and check for it -- and for its
percent-encoded form -- in everything a human could see: Python log records,
CLI output, and the raw stdout/stderr of a real `ppe probe` process, which
includes whatever OpenCV and FFmpeg print natively.
"""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ppe.cli import app as cli_app
from ppe.config.schema import CameraConfig, CaptureConfig
from ppe.config.secrets import (
    MASK,
    MaskSecretsFilter,
    camera_url,
    env_names,
    load_env_file,
    mask_url,
)
from ppe.core.errors import VideoSourceError
from ppe.pipeline.sources import LiveSource

PASSWORD = "s3cr3t-P@ss"
ENCODED_PASSWORD = "s3cr3t-P%40ss"
RTSP = CameraConfig(id="phone-rtsp", source="rtsp://192.0.2.10:8554/live")
CREDS = {"PPE_CAMERA_PHONE_RTSP_USER": "admin", "PPE_CAMERA_PHONE_RTSP_PASSWORD": PASSWORD}


def assert_no_password(text: str) -> None:
    assert PASSWORD not in text, "plain password leaked"
    assert ENCODED_PASSWORD not in text, "percent-encoded password leaked"


class TestEnvNames:
    def test_named_after_the_camera_id(self) -> None:
        assert env_names("phone-rtsp") == (
            "PPE_CAMERA_PHONE_RTSP_USER",
            "PPE_CAMERA_PHONE_RTSP_PASSWORD",
        )

    def test_any_non_alphanumeric_becomes_underscore(self) -> None:
        assert env_names("gate.1 north")[0] == "PPE_CAMERA_GATE_1_NORTH_USER"


class TestCameraUrl:
    def test_credentials_are_injected(self) -> None:
        url = camera_url(
            RTSP,
            {
                "PPE_CAMERA_PHONE_RTSP_USER": "admin",
                "PPE_CAMERA_PHONE_RTSP_PASSWORD": "test-password",
            },
        )
        assert url == "rtsp://admin:test-password@192.0.2.10:8554/live"

    def test_special_characters_are_percent_encoded(self) -> None:
        assert camera_url(RTSP, CREDS) == (f"rtsp://admin:{ENCODED_PASSWORD}@192.0.2.10:8554/live")

    def test_user_without_password(self) -> None:
        url = camera_url(RTSP, {"PPE_CAMERA_PHONE_RTSP_USER": "viewer"})
        assert url == "rtsp://viewer@192.0.2.10:8554/live"

    def test_no_credentials_leaves_the_url_alone(self) -> None:
        assert camera_url(RTSP, {}) == RTSP.source

    def test_credentials_already_in_the_url_win(self) -> None:
        camera = CameraConfig(id="phone-rtsp", source="rtsp://other:pw@host/live")
        assert camera_url(camera, CREDS) == "rtsp://other:pw@host/live"

    def test_query_string_survives(self) -> None:
        camera = CameraConfig(id="phone-rtsp", source="http://host:8081/video?res=hd")
        assert camera_url(camera, CREDS).endswith("@host:8081/video?res=hd")

    def test_webcams_and_files_are_untouched(self) -> None:
        for source in ("0", "clip.mp4"):
            camera = CameraConfig(id="phone-rtsp", source=source)
            assert camera_url(camera, CREDS) == source


class TestMaskUrl:
    @pytest.mark.parametrize(
        ("raw", "shown"),
        [
            (
                "rtsp://admin:test-password@192.0.2.10:8554/live",
                "rtsp://admin:***@192.0.2.10:8554/live",
            ),
            (f"http://admin:{ENCODED_PASSWORD}@h:8081/video", "http://admin:***@h:8081/video"),
            ("rtsp://admin:p@ss@host/live", "rtsp://admin:***@host/live"),
            (
                "could not open rtsp://u:pw@h/x and http://v:pw2@g/y",
                "could not open rtsp://u:***@h/x and http://v:***@g/y",
            ),
        ],
    )
    def test_passwords_are_masked(self, raw: str, shown: str) -> None:
        assert mask_url(raw) == shown

    @pytest.mark.parametrize(
        "text",
        [
            "rtsp://192.0.2.10:8554/live",
            "http://host:8081/video",
            "rtsp://admin@host/live",
            "camera phone-rtsp: 12.0 fps, 1280x720",
        ],
    )
    def test_text_without_a_password_is_unchanged(self, text: str) -> None:
        assert mask_url(text) == text

    def test_the_filter_masks_formatted_log_args(self) -> None:
        record = logging.LogRecord(
            "t", logging.INFO, __file__, 1, "open %s", (f"rtsp://a:{PASSWORD}@h/x",), None
        )
        MaskSecretsFilter().filter(record)
        assert record.getMessage() == f"open rtsp://a:{MASK}@h/x"


class TestEnvFile:
    def test_loads_values_without_overriding_real_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = tmp_path / ".env"
        env.write_text("PPE_CAMERA_X_USER=from-file\nPPE_CAMERA_X_PASSWORD=file-pw\n")
        monkeypatch.setenv("PPE_CAMERA_X_USER", "from-shell")
        monkeypatch.delenv("PPE_CAMERA_X_PASSWORD", raising=False)
        assert load_env_file(env) is True
        assert os.environ["PPE_CAMERA_X_USER"] == "from-shell"
        assert os.environ["PPE_CAMERA_X_PASSWORD"] == "file-pw"
        monkeypatch.delenv("PPE_CAMERA_X_PASSWORD")

    def test_a_missing_file_is_fine(self, tmp_path: Path) -> None:
        assert load_env_file(tmp_path / "nope.env") is False

    def test_dot_env_is_ignored_by_git_and_docker(self) -> None:
        root = Path(__file__).resolve().parents[2]
        for ignore_file in (".gitignore", ".dockerignore"):
            lines = (root / ignore_file).read_text(encoding="utf-8").splitlines()
            assert ".env" in lines, f".env missing from {ignore_file}"

    def test_the_example_file_has_placeholders_only(self) -> None:
        root = Path(__file__).resolve().parents[2]
        example = (root / ".env.example").read_text(encoding="utf-8")
        values = [
            line.split("=", 1)[1]
            for line in example.splitlines()
            if line and not line.startswith("#")
        ]
        assert values and all(v == "change-me" for v in values)


# --- the leak tests ------------------------------------------------------


def _refused_port() -> int:
    """A local port with nothing listening, so connections fail fast."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestPasswordNeverReachesTheLogs:
    def test_live_source_logs_and_errors(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        for name, value in CREDS.items():
            monkeypatch.setenv(name, value)

        def refuse() -> object:
            raise VideoSourceError(f"could not open {source.display}")

        source = LiveSource(
            RTSP,
            CaptureConfig(),
            max_attempts=3,
            opener=refuse,  # type: ignore[arg-type]
            wait=lambda _s: None,
        )
        with caplog.at_level(logging.DEBUG), pytest.raises(VideoSourceError) as error:
            list(source)

        assert "admin:***@" in caplog.text  # the URL is shown, just masked
        assert_no_password(caplog.text)
        assert_no_password(str(error.value))
        assert_no_password(source.display)

    def test_cameras_command_output(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name, value in CREDS.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setenv("PPE_PHONE_HOST", "192.0.2.10")  # wins over the developer's .env
        result = CliRunner().invoke(cli_app, ["cameras"])
        assert result.exit_code == 0, result.output
        assert "rtsp://admin:***@192.0.2.10:8554/live" in result.output
        assert_no_password(result.output)

    @pytest.mark.slow
    def test_a_real_probe_process_including_opencv_native_output(self, tmp_path: Path) -> None:
        """Everything the process prints, Python or C++, must be clean."""
        port = _refused_port()
        config = tmp_path / "cams.yaml"
        config.write_text(
            "cameras:\n"
            f"  - id: phone-rtsp\n    source: rtsp://127.0.0.1:{port}/live\n"
            f"  - id: phone-mjpeg\n    source: http://127.0.0.1:{port}/video\n"
            "capture:\n  open_timeout_s: 1.0\n  read_timeout_s: 1.0\n"
            "  reconnect_initial_delay_s: 0.2\n  reconnect_max_delay_s: 0.4\n"
        )
        env = {k: v for k, v in os.environ.items() if not k.startswith("PPE_")}
        env.update(CREDS)
        env["PPE_CAMERA_PHONE_MJPEG_USER"] = "admin"
        env["PPE_CAMERA_PHONE_MJPEG_PASSWORD"] = PASSWORD
        env["OPENCV_LOG_LEVEL"] = "DEBUG"  # make OpenCV as chatty as it can be

        for camera_id in ("phone-rtsp", "phone-mjpeg"):
            done = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ppe.cli",
                    "probe",
                    camera_id,
                    "--seconds",
                    "3",
                    "--config",
                    str(config),
                ],
                cwd=tmp_path,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            output = done.stdout + done.stderr
            assert "attempt" in output, output  # it really did try and fail
            assert_no_password(output)
