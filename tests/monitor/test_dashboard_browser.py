"""Browser smoke test: the dashboard loads, a live event arrives, and a screenshot is saved.

Runs a real uvicorn server (fake camera, stub detector) and drives headless
Chromium with Playwright. Skipped when Playwright's Chromium is not installed:
    uv run --extra gpu playwright install chromium

The screenshot lands in reports/screenshots/dashboard.png (git-ignored).
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
import uvicorn

from ppe.api.app import create_app
from tests.monitor.test_monitor_api import CAM, BareHeaded, SwitchableCamera, config_with

SCREENSHOT = Path(__file__).resolve().parents[2] / "reports" / "screenshots" / "dashboard.png"


def _chromium_installed() -> bool:
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            return Path(p.chromium.executable_path).exists()
    except Exception:
        return False


pytestmark = [
    pytest.mark.browser,
    pytest.mark.slow,
    pytest.mark.skipif(not _chromium_installed(), reason="playwright install chromium"),
]


def scene() -> np.ndarray:
    """A drawn 'site': ground, a worker-shaped block, so the preview is not a black box."""
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[:] = (70, 90, 110)
    image[300:] = (60, 70, 80)
    cv2.rectangle(image, (110, 40), (170, 220), (40, 120, 230), -1)  # body (orange)
    cv2.circle(image, (140, 60), 18, (150, 170, 200), -1)  # head
    cv2.putText(image, "fake camera", (420, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return image


class SceneCamera(SwitchableCamera):
    def opener(self) -> object:
        frame = scene()

        class Capture:
            def read(self) -> tuple[bool, np.ndarray]:
                time.sleep(1 / 30)
                return True, frame

            def release(self) -> None:
                pass

        return Capture()


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setenv("PPE_API_KEY", "smoke-test-key")
    app = create_app(
        config_with(CAM), detector=BareHeaded(), outputs=[], source_factory=SceneCamera().factory
    )
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    uv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=uv.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not uv.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert uv.started, "server did not start"
    yield f"http://127.0.0.1:{port}"
    uv.should_exit = True
    thread.join(timeout=15)


def test_dashboard_loads_and_shows_a_live_event(server: str) -> None:
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 900})
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(f"{server}/dashboard")

        expect(page.get_by_test_id("camera")).to_have_count(1)
        expect(page.locator(".badge.online")).to_be_visible(timeout=10_000)
        expect(page.locator("#feed-state")).to_have_text("· live", timeout=10_000)
        feed = page.get_by_test_id("feed-item")
        before = feed.count()  # anything that fired before the page connected (seeded)

        # Cause a fresh event now that the page is listening: a camera restart
        # gives it a new tracker, so the bare-headed worker is reported again.
        for action in ("stop", "start"):
            response = page.request.post(
                f"{server}/cameras/cam-1/{action}", headers={"X-API-Key": "smoke-test-key"}
            )
            assert response.ok, response.status
        expect(feed).to_have_count(before + 1, timeout=15_000)  # arrived over SSE
        item = feed.first
        expect(item).to_contain_text("no_ppe")
        expect(item).to_have_class("new")  # the live arrival, not a seeded row
        # The preview stream has painted a frame.
        painted = "() => document.querySelector('.cam img')?.naturalWidth > 0"
        page.wait_for_function(painted, timeout=10_000)
        expect(page.locator("#by-type")).to_contain_text("no_ppe")
        # Regressions found in this test's first screenshot:
        # an online camera must not show the "offline" overlay ...
        expect(page.locator(".cam .placeholder")).to_be_hidden()
        # ... and the events table must pick up live events, not stay empty.
        expect(page.locator("#history")).to_contain_text("no_ppe", timeout=5_000)
        page.wait_for_timeout(500)  # let the thumbnails paint

        SCREENSHOT.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(SCREENSHOT), full_page=True)

        # Clicking a thumbnail enlarges the snapshot.
        item.locator("img.thumb").click()
        expect(page.locator("#zoom")).to_be_visible()
        page.locator("#zoom").click()  # closes it

        # A stopped camera shows its "offline" overlay and no broken-image icon
        # (the icon was visible on the first run against the real phone).
        page.request.post(f"{server}/cameras/cam-1/stop", headers={"X-API-Key": "smoke-test-key"})
        expect(page.locator(".badge.offline")).to_be_visible(timeout=5_000)
        expect(page.locator(".cam img")).to_be_hidden()
        expect(page.locator(".cam .placeholder")).to_have_text("offline")
        browser.close()

    assert errors == [], f"JavaScript errors on the page: {errors}"
    assert SCREENSHOT.stat().st_size > 10_000
