"""
Optional browser rendering fallbacks: Selenium and Browser Use.

These are ONLY used when Playwright fails or is unavailable. They are not
enabled by default and must be explicitly configured.

The fallbacks share the same interface as Playwright rendering:
- render_with_selenium(url, ...) -> (html, error)
- render_with_browser_use(url, ...) -> (html, error)

Both respect the same in-scope checks and time budgets.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any
from urllib.parse import urlsplit

from browsing import config
from browsing.extract_links import normalize_url

logger = logging.getLogger(__name__)


def in_scope(url: str, allowed_domain: str | None) -> bool:
    """Check if a URL is within the allowed domain."""
    return normalize_url(url, url, language=config.LANGUAGE_ANY, allowed_domain=allowed_domain) is not None


def render_with_selenium(
    url: str,
    *,
    allowed_domain: str | None = None,
    timeout_ms: int = 30000,
    capture_diagnostics: bool = False,
    diagnostics_dir: str = "browser_diagnostics",
) -> tuple[str | None, str | None]:
    """Render a page using Selenium WebDriver as a fallback.

    Requires: selenium, webdriver-manager, and a compatible browser driver.
    """
    if not in_scope(url, allowed_domain):
        return None, "browser URL outside bank scope"

    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options as ChromeOptions
        from selenium.webdriver.chrome.service import Service as ChromeService
        from selenium.webdriver.common.by import By
        from selenium.webdriver.support.ui import WebDriverWait
        from selenium.webdriver.support import expected_conditions as EC
        from selenium.common.exceptions import TimeoutException, WebDriverException
    except ImportError:
        return None, "selenium not installed; install selenium and webdriver-manager"

    driver = None
    try:
        options = ChromeOptions()
        options.add_argument("--headless=new")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--disable-gpu")
        options.add_argument("--window-size=1280,720")
        options.add_argument("--disable-extensions")
        options.add_argument("--disable-web-security")
        options.add_argument("--allow-running-insecure-content")
        options.page_load_strategy = "eager"

        # Try to use ChromeDriverManager if available
        try:
            from webdriver_manager.chrome import ChromeDriverManager
            service = ChromeService(ChromeDriverManager().install())
        except ImportError:
            service = ChromeService()

        driver = webdriver.Chrome(service=service, options=options)
        driver.set_page_load_timeout(timeout_ms / 1000)

        start_time = time.monotonic()
        driver.get(url)

        # Wait for body to be present
        try:
            WebDriverWait(driver, min(timeout_ms / 1000, 10)).until(
                EC.presence_of_element_located((By.TAG_NAME, "body"))
            )
        except TimeoutException:
            return None, "selenium: timeout waiting for body"

        # Adaptive wait for content
        try:
            WebDriverWait(driver, min(timeout_ms / 1000, 10)).until(
                lambda d: len(d.find_element(By.TAG_NAME, "body").text.strip()) > 200
                or len(d.find_elements(By.TAG_NAME, "a")) > 5
            )
        except TimeoutException:
            logger.warning("selenium: content readiness timeout for %s", url)

        html = driver.page_source
        return html, None

    except WebDriverException as exc:
        return None, f"selenium error: {exc}"
    except Exception as exc:
        return None, f"selenium unexpected error: {exc}"
    finally:
        if driver:
            try:
                driver.quit()
            except Exception:
                pass


def render_with_browser_use(
    url: str,
    *,
    allowed_domain: str | None = None,
    timeout_ms: int = 30000,
    capture_diagnostics: bool = False,
    diagnostics_dir: str = "browser_diagnostics",
) -> tuple[str | None, str | None]:
    """Render a page using Browser Use as a fallback.

    Requires: browser-use package.
    """
    if not in_scope(url, allowed_domain):
        return None, "browser URL outside bank scope"

    try:
        import asyncio
        from browser_use import Agent, Browser, BrowserConfig
        from browser_use.agent.views import AgentHistoryList
    except ImportError:
        return None, "browser-use not installed; install browser-use"

    async def _run_browser_use() -> tuple[str | None, str | None]:
        browser = None
        try:
            browser = Browser(config=BrowserConfig(headless=True))
            agent = Agent(
                task=f"Navigate to {url} and return the page HTML",
                llm=None,  # Browser Use requires an LLM, but we just need the browser
                browser=browser,
            )
            # Browser Use is designed for agentic tasks, not simple rendering
            # This is a simplified approach - in practice you'd use the browser directly
            page = await browser.get_page()
            await page.goto(url, wait_until="networkidle", timeout=timeout_ms)
            html = await page.content()
            return html, None
        except Exception as exc:
            return None, f"browser-use error: {exc}"
        finally:
            if browser:
                try:
                    await browser.close()
                except Exception:
                    pass

    try:
        return asyncio.run(_run_browser_use())
    except RuntimeError:
        # If already in an event loop, create a new one
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(_run_browser_use())
        finally:
            loop.close()
    except Exception as exc:
        return None, f"browser-use unexpected error: {exc}"


def get_fallback_renderer(name: str):
    """Get a fallback renderer by name."""
    renderers = {
        "selenium": render_with_selenium,
        "browser_use": render_with_browser_use,
    }
    return renderers.get(name)