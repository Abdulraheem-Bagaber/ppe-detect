"""Camera credentials: kept out of config files, injected at runtime, masked in output.

Credentials never go in ``configs/default.yaml`` (which is committed). They
come from environment variables named after the camera id, usually loaded
from a git-ignored ``.env`` file:

    camera id "phone-rtsp"  ->  PPE_CAMERA_PHONE_RTSP_USER
                                PPE_CAMERA_PHONE_RTSP_PASSWORD

At open time :func:`camera_url` builds ``rtsp://user:pass@host/...``. Anything
meant for a human -- log lines, error messages, CLI output, the /config
endpoint -- goes through :func:`mask_url` first, which shows
``rtsp://admin:***@host/...``. :class:`MaskSecretsFilter` is the safety net:
it masks any ``scheme://user:pass@`` that reaches the logging system anyway.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

from ppe.config.loader import unresolved
from ppe.config.schema import CameraConfig

ENV_PREFIX = "PPE_CAMERA_"
MASK = "***"

# scheme://user:password@  -- the password is everything up to the last '@'
# before the host, and cannot itself contain '/' (it is percent-encoded).
_CREDENTIALS_IN_URL = re.compile(r"(?P<head>[a-zA-Z][a-zA-Z0-9+.-]*://[^\s:/@]*:)[^\s/]*(?=@)")


def env_names(camera_id: str) -> tuple[str, str]:
    """The (user, password) env var names for a camera id."""
    stem = ENV_PREFIX + re.sub(r"[^A-Za-z0-9]", "_", camera_id).upper()
    return f"{stem}_USER", f"{stem}_PASSWORD"


def camera_url(camera: CameraConfig, environ: Mapping[str, str] | None = None) -> str:
    """The URL to actually open, with credentials from the environment injected.

    Credentials written into the URL in the config win over the environment,
    so an explicit URL is never silently changed.
    """
    environ = os.environ if environ is None else environ
    if camera.kind != "stream" or unresolved(camera.source):
        return camera.source  # a ${NAME} still in it: reported when the camera opens

    parts = urlsplit(camera.source)
    if parts.username is not None:
        return camera.source

    user_var, password_var = env_names(camera.id)
    user = environ.get(user_var, "")
    password = environ.get(password_var, "")
    if not user and not password:
        return camera.source

    # Percent-encode so a password containing '@', ':' or '/' cannot break the URL.
    userinfo = quote(user, safe="")
    if password:
        userinfo += ":" + quote(password, safe="")
    netloc = f"{userinfo}@{parts.hostname}"
    if parts.port is not None:
        netloc += f":{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def mask_url(text: str) -> str:
    """Replace every password in ``scheme://user:pass@`` with ***. Safe on any text."""
    return _CREDENTIALS_IN_URL.sub(lambda m: m.group("head") + MASK, text)


class MaskSecretsFilter(logging.Filter):
    """Masks credentials in a log record's final message, whatever produced it."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        masked = mask_url(message)
        if masked != message:
            record.msg, record.args = masked, None
        return True


def install_log_masking() -> None:
    """Attach the mask filter to every root handler. Call after logging is set up."""
    root = logging.getLogger()
    for handler in root.handlers:
        if not any(isinstance(f, MaskSecretsFilter) for f in handler.filters):
            handler.addFilter(MaskSecretsFilter())


def load_env_file(path: str | Path = ".env") -> bool:
    """Load ``.env`` into the environment if it exists. Real env vars win.

    Returns whether a file was loaded. Missing is fine: credentials are optional.
    """
    from dotenv import load_dotenv

    env_path = Path(path)
    if not env_path.is_file():
        return False
    load_dotenv(env_path, override=False)
    return True
