"""The app's port is written in several non-Python files. Keep them in step.

Port 8000 clashes with other local services on the development machine, so
the app moved to 8001. A stale 8000 left in any one of these files would
start the server on the wrong port or point a healthcheck at nothing.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from ppe.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
FILES_THAT_NAME_THE_PORT = [
    "make.ps1",
    "Makefile",
    "docker/Dockerfile",
    "docker/docker-compose.yml",
    "README.md",
]


def test_config_default_port_is_8001() -> None:
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    assert config.api.port == 8001


@pytest.mark.parametrize("name", FILES_THAT_NAME_THE_PORT)
def test_file_names_the_configured_port_and_not_the_old_one(name: str) -> None:
    text = (REPO_ROOT / name).read_text(encoding="utf-8")
    port = load_config(REPO_ROOT / "configs" / "default.yaml").api.port
    assert str(port) in text
    # Word boundaries so ids or hashes that happen to contain "8000" are fine.
    assert not re.search(r"(?<![\w.])8000(?![\w])", text), f"stale port 8000 in {name}"


def test_default_weights_path_is_where_training_writes() -> None:
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    assert config.model.weights == "runs/train/baseline/weights/best.pt"
