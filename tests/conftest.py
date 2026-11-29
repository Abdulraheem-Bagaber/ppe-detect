"""Shared fixtures.

The important thing in here is :func:`isolate_from_environment`, which makes
the suite independent of whatever ``PPE_*`` variables happen to be set in the
shell that launched it.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from ppe.config import AppConfig, load_config
from ppe.config.schema import StorageConfig

REPO_ROOT = Path(__file__).resolve().parents[1]

# Config reads these with HIGHER precedence than constructor arguments, which
# is deliberate -- a container must be able to retune a deployment without
# editing a mounted file. The side effect is that a test constructing an
# AppConfig directly can have it silently overridden by the ambient shell.
ENV_PREFIX = "PPE_"


@pytest.fixture(autouse=True)
def isolate_from_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Strip every ``PPE_*`` variable for the duration of each test.

    Without this the suite passes or fails depending on the shell it is run
    from. The concrete case that prompted it: ``make viewer`` used to export
    ``PPE_MODEL__WEIGHTS`` so the server can find the trained model, PowerShell
    keeps that set for the rest of the session, and a later ``make check`` in
    the same terminal saw two tests fail -- a fixture asked for a deliberately
    missing model, the environment pointed at a real one, and the service
    reported "ok" where the test expected "degraded".

    Nothing was wrong with the code. The tests were reading the developer's
    shell, which is a property no test should have.
    """
    for name in [k for k in os.environ if k.startswith(ENV_PREFIX)]:
        monkeypatch.delenv(name, raising=False)
    yield


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def default_config() -> AppConfig:
    """The committed default configuration, as later phases will see it."""
    return load_config(REPO_ROOT / "configs" / "default.yaml")


def isolated(config: AppConfig | None = None) -> AppConfig:
    """The config with storage moved to a fresh temp folder.

    The API now stores every event it sees, so a test app left on the default
    storage paths would write into the developer's real data/events.db.
    """
    root = Path(tempfile.mkdtemp(prefix="ppe-test-"))
    storage = StorageConfig(db_path=str(root / "events.db"), snapshot_dir=str(root / "events"))
    return (config or AppConfig()).model_copy(update={"storage": storage})


def _fingerprint(path: Path) -> tuple[bool, int, int]:
    if not path.exists():
        return (False, 0, 0)
    stat = path.stat()
    return (True, stat.st_size, stat.st_mtime_ns)


@pytest.fixture(scope="session", autouse=True)
def real_event_store_untouched() -> Iterator[None]:
    """Fail the run if any test wrote to the real event database."""
    real = REPO_ROOT / "data" / "events.db"
    before = _fingerprint(real)
    yield
    assert _fingerprint(real) == before, f"a test modified {real}; use tests.conftest.isolated()"
