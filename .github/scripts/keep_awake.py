"""Open the Streamlit app in a real browser so Community Cloud counts a visit.

A plain HTTP request is not enough: the app only runs once a browser connects.
If the app is already asleep, this clicks the wake-up button first.
"""

import os
import sys
import time

from playwright.sync_api import Page, sync_playwright

APP_URL = os.environ.get("APP_URL", "https://pkds-risk-engine.streamlit.app")
TIMEOUT_SECONDS = int(os.environ.get("TIMEOUT_SECONDS", "240"))
STAY_SECONDS = int(os.environ.get("STAY_SECONDS", "20"))


def app_loaded(page: Page) -> bool:
    """Return True once the app heading is visible, in the page or its iframe."""
    return any(frame.locator("h1", has_text="Quant Risk Engine").first.is_visible() for frame in page.frames)


def main() -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(APP_URL, wait_until="domcontentloaded", timeout=60_000)

        clicked = False
        deadline = time.monotonic() + TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            if app_loaded(page):
                page.wait_for_timeout(STAY_SECONDS * 1000)
                print("App was asleep and is awake now." if clicked else "App is awake.")
                browser.close()
                return 0

            wake_button = page.get_by_role("button", name="get this app back up")
            if not clicked and wake_button.is_visible():
                print("App is asleep. Clicking the wake-up button.")
                wake_button.click()
                clicked = True

            page.wait_for_timeout(2000)

        print(f"App did not load within {TIMEOUT_SECONDS} seconds.")
        browser.close()
        return 1


if __name__ == "__main__":
    sys.exit(main())
