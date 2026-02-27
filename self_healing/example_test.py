from __future__ import annotations

import logging
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.common.by import By

from .ml_classifier import DEFAULT_MODEL_PATH, MachineLearningClassifier
from .selenium_wrapper import SelfHealingDriver

logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(name)s — %(message)s")
logger = logging.getLogger(__name__)

DEMO_HTML = Path(__file__).parent / "_demo_page.html"

DEMO_PAGE_INITIAL = """\
<!DOCTYPE html>
<html>
<head><title>Self-Healing Demo</title></head>
<body>
    <div id="container">
        <button id="submit-btn" class="btn primary large" onclick="alert('clicked')">
            Submit Order
        </button>
        <input id="search-input" class="form-control search" type="text" placeholder="Search..." />
        <a id="nav-home" class="nav-link active" href="/home">Home</a>
    </div>
</body>
</html>
"""

DEMO_PAGE_MODIFIED = """\
<!DOCTYPE html>
<html>
<head><title>Self-Healing Demo</title></head>
<body>
    <div id="wrapper">
        <button id="order-submit" class="btn primary xl" onclick="alert('clicked')">
            Submit Order
        </button>
        <input id="search-box" class="form-control searchbar" type="text" placeholder="Search..." />
        <a id="home-link" class="nav-link active" href="/home">Home</a>
    </div>
</body>
</html>
"""


def _write_demo_page(content: str) -> str:
    DEMO_HTML.write_text(content, encoding="utf-8")
    return DEMO_HTML.as_uri()


def _load_classifier() -> MachineLearningClassifier:
    classifier = MachineLearningClassifier()
    if DEFAULT_MODEL_PATH.exists():
        classifier.load(DEFAULT_MODEL_PATH)
        logger.info("Pre-trained model loaded.")
    else:
        logger.warning("No pre-trained model found. Using weighted-score fallback.")
    return classifier


def run_demo() -> None:
    classifier = _load_classifier()
    options = webdriver.ChromeOptions()
    options.add_argument("--headless")
    raw_driver = webdriver.Chrome(options=options)
    driver = SelfHealingDriver.create(raw_driver, classifier=classifier)

    try:
        _phase_initial(driver)
        _phase_modified(driver)
    finally:
        driver.quit()
        DEMO_HTML.unlink(missing_ok=True)


def _phase_initial(driver: SelfHealingDriver) -> None:
    """Load the original page and register elements in the healing cache."""
    url = _write_demo_page(DEMO_PAGE_INITIAL)
    driver.get(url)
    logger.info("Phase 1: Loading original DOM and registering elements.")

    button = driver.find_element(By.ID, "submit-btn")
    logger.info("Found button: '%s'", button.text.strip())

    search = driver.find_element(By.ID, "search-input")
    logger.info("Found search input: id='%s'", search.get_attribute("id"))

    link = driver.find_element(By.ID, "nav-home")
    logger.info("Found nav link: '%s'", link.text.strip())


def _phase_modified(driver: SelfHealingDriver) -> None:
    """Reload the page with altered IDs — self-healing should kick in."""
    url = _write_demo_page(DEMO_PAGE_MODIFIED)
    driver.get(url)
    logger.info("Phase 2: DOM modified — old IDs removed. Attempting lookups...")

    button = driver.find_element(By.ID, "submit-btn")
    logger.info("Healed button: '%s'", button.text.strip())

    search = driver.find_element(By.ID, "search-input")
    logger.info("Healed search input: id='%s'", search.get_attribute("id"))

    link = driver.find_element(By.ID, "nav-home")
    logger.info("Healed nav link: '%s'", link.text.strip())


if __name__ == "__main__":
    run_demo()
