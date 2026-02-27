from __future__ import annotations

import logging
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.common.by import By

from .ml_classifier import DEFAULT_MODEL_PATH, MachineLearningClassifier
from .selenium_wrapper import SelfHealingDriver

logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(name)s — %(message)s")
logger = logging.getLogger(__name__)

WEBSITE_PATH = Path(__file__).parent / "website" / "index.html"


class ReviewWarning(Exception):
    """Raised when a UI check detects a small deviation — needs human review."""


def create_driver() -> SelfHealingDriver:
    classifier = MachineLearningClassifier()
    if DEFAULT_MODEL_PATH.exists():
        classifier.load(DEFAULT_MODEL_PATH)

    options = webdriver.ChromeOptions()
    raw_driver = webdriver.Chrome(options=options)
    return SelfHealingDriver.create(raw_driver, classifier=classifier)


def test_navigation(driver: SelfHealingDriver) -> None:
    
    brand = driver.find_element(By.ID, "brand-name")
    assert brand.text == "TechPulse", f"Expected 'TechPulse', got '{brand.text}'"
    logger.info("Brand name correct: %s", brand.text)

    nav_dashboard = driver.find_element(By.ID, "nav-dashboard")
    assert "active" in nav_dashboard.get_attribute("class")
    logger.info("Dashboard link is active")

    nav_analytics = driver.find_element(By.ID, "nav-analytics")
    logger.info("Analytics link found: %s", nav_analytics.text)

    nav_settings = driver.find_element(By.ID, "nav-settings")
    logger.info("Settings link found: %s", nav_settings.text)


def test_search_bar(driver: SelfHealingDriver) -> None:
    
    search = driver.find_element(By.ID, "search-input")
    search.send_keys("Test Search")
    entered_value = search.get_attribute("value")
    assert entered_value == "Test Search", f"Expected 'Test Search', got '{entered_value}'"
    logger.info("Search bar works: '%s'", entered_value)


def test_hero_section(driver: SelfHealingDriver) -> None:
    
    title = driver.find_element(By.ID, "hero-title")
    assert "Okan" in title.text
    logger.info("Hero title correct: %s", title.text)

    subtitle = driver.find_element(By.ID, "hero-subtitle")
    logger.info("Hero subtitle: %s", subtitle.text)

    cta = driver.find_element(By.ID, "cta-button")
    assert cta.text == "Create Report"
    logger.info("CTA button found: %s", cta.text)


def test_stat_cards(driver: SelfHealingDriver) -> None:
    
    users = driver.find_element(By.ID, "users-count")
    logger.info("Active users: %s", users.text)

    revenue = driver.find_element(By.ID, "revenue-amount")
    logger.info("Revenue: %s", revenue.text)

    orders = driver.find_element(By.ID, "orders-count")
    logger.info("Orders: %s", orders.text)

    rating = driver.find_element(By.ID, "rating-value")
    logger.info("Rating: %s", rating.text)


def test_form(driver: SelfHealingDriver) -> None:
    
    name_input = driver.find_element(By.ID, "input-name")
    name_input.send_keys("Okan Test")
    logger.info("Name entered: %s", name_input.get_attribute("value"))

    email_input = driver.find_element(By.ID, "input-email")
    email_input.send_keys("okan@test.com")
    logger.info("Email entered: %s", email_input.get_attribute("value"))

    role_select = driver.find_element(By.ID, "select-role")
    role_select.click()
    logger.info("Role dropdown found")

    status_select = driver.find_element(By.ID, "select-status")
    logger.info("Status dropdown found")

    message = driver.find_element(By.ID, "input-message")
    message.send_keys("This is a test message.")
    logger.info("Message entered")

    checkbox = driver.find_element(By.ID, "checkbox-agree")
    checkbox.click()
    assert checkbox.is_selected()
    logger.info("Checkbox checked")

    submit = driver.find_element(By.ID, "submit-btn")
    assert submit.text == "Save"
    logger.info("Save button found: %s", submit.text)

    reset = driver.find_element(By.ID, "reset-btn")
    logger.info("Reset button found: %s", reset.text)


def test_activity_table(driver: SelfHealingDriver) -> None:
    
    user_1 = driver.find_element(By.ID, "user-1-name")
    assert user_1.text == "Anna Klein"
    logger.info("User 1: %s", user_1.text)

    user_2 = driver.find_element(By.ID, "user-2-name")
    logger.info("User 2: %s", user_2.text)

    status_1 = driver.find_element(By.ID, "status-1")
    assert "Completed" in status_1.text
    logger.info("Status 1: %s", status_1.text)

    status_3 = driver.find_element(By.ID, "status-3")
    assert "Pending" in status_3.text
    logger.info("Status 3: %s", status_3.text)

    export_btn = driver.find_element(By.ID, "export-btn")
    logger.info("Export button found: %s", export_btn.text)


def test_footer(driver: SelfHealingDriver) -> None:
    
    footer_text = driver.find_element(By.ID, "footer-text")
    assert "2026" in footer_text.text
    logger.info("Footer text: %s", footer_text.text)

    privacy = driver.find_element(By.ID, "footer-privacy")
    logger.info("Privacy link: %s", privacy.text)

    imprint = driver.find_element(By.ID, "footer-imprint")
    logger.info("Imprint link: %s", imprint.text)

    contact = driver.find_element(By.ID, "footer-contact")
    logger.info("Contact link: %s", contact.text)


def _get_css(driver: SelfHealingDriver, element_id: str, prop: str) -> str:
    
    element = driver.find_element(By.ID, element_id)
    return driver.driver.execute_script(
        "return window.getComputedStyle(arguments[0]).getPropertyValue(arguments[1]);",
        element,
        prop,
    )


def _rgba_to_hex(rgba: str) -> str:
    
    nums = [int(n) for n in rgba.replace("rgba(", "").replace("rgb(", "").replace(")", "").split(",")[:3]]
    return "#{:02x}{:02x}{:02x}".format(*nums)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _color_distance(c1: str, c2: str) -> float:
    
    r1, g1, b1 = _hex_to_rgb(c1)
    r2, g2, b2 = _hex_to_rgb(c2)
    return ((r1 - r2) ** 2 + (g1 - g2) ** 2 + (b1 - b2) ** 2) ** 0.5


def _check_color(actual: str, expected: str, label: str, threshold: float = 30.0) -> None:
    
    if actual == expected:
        logger.info(" %s: %s", label, actual)
        return
    dist = _color_distance(actual, expected)
    if dist <= threshold:
        raise ReviewWarning(
            f"{label}: expected '{expected}', got '{actual}' (distance {dist:.0f} ≤ {threshold:.0f} — close but not exact)"
        )
    raise AssertionError(f"{label}: expected '{expected}', got '{actual}' (distance {dist:.0f} — too far off)")


def _check_value(actual: str, expected: str, label: str) -> None:
    
    if actual == expected:
        logger.info(" %s: %s", label, actual)
        return
    raise AssertionError(f"{label}: expected '{expected}', got '{actual}'")


def test_ui_navbar(driver: SelfHealingDriver) -> None:
    
    nav_bg = _rgba_to_hex(_get_css(driver, "main-nav", "background-color"))
    _check_color(nav_bg, "#1a1d2e", "Navbar background")

    nav_height = _get_css(driver, "main-nav", "height")
    _check_value(nav_height, "64px", "Navbar height")

    nav = driver.find_element(By.ID, "main-nav")
    assert nav.is_displayed()
    logger.info("Navbar is visible")


def test_ui_hero(driver: SelfHealingDriver) -> None:
    
    title_size = _get_css(driver, "hero-title", "font-size")
    _check_value(title_size, "32px", "Hero title font-size")

    title_weight = _get_css(driver, "hero-title", "font-weight")
    _check_value(title_weight, "700", "Hero title font-weight")

    hero = driver.find_element(By.ID, "hero-section")
    assert hero.is_displayed()
    logger.info("Hero section is visible")


def test_ui_buttons(driver: SelfHealingDriver) -> None:
    
    cta_bg = _rgba_to_hex(_get_css(driver, "cta-button", "background-color"))
    _check_color(cta_bg, "#4f6ef7", "CTA button color")

    cta_radius = _get_css(driver, "cta-button", "border-radius")
    _check_value(cta_radius, "8px", "CTA button border-radius")

    cta = driver.find_element(By.ID, "cta-button")
    assert cta.size["height"] > 0 and cta.size["width"] > 0
    logger.info("CTA button dimensions: %dx%d", cta.size["width"], cta.size["height"])


def test_ui_stat_cards(driver: SelfHealingDriver) -> None:
    
    card_bg = _rgba_to_hex(_get_css(driver, "card-users", "background-color"))
    _check_color(card_bg, "#1e2235", "Stat card background")

    card_radius = _get_css(driver, "card-users", "border-radius")
    _check_value(card_radius, "12px", "Stat card border-radius")

    card = driver.find_element(By.ID, "card-users")
    assert card.is_displayed()
    logger.info("Stat card is visible")

    stat_size = _get_css(driver, "users-count", "font-size")
    _check_value(stat_size, "24px", "Stat number font-size")


def test_ui_form(driver: SelfHealingDriver) -> None:
    
    input_bg = _rgba_to_hex(_get_css(driver, "input-name", "background-color"))
    _check_color(input_bg, "#0f1117", "Input background")

    input_color = _rgba_to_hex(_get_css(driver, "input-name", "color"))
    _check_color(input_color, "#e4e6f0", "Input text color")

    input_radius = _get_css(driver, "input-name", "border-radius")
    _check_value(input_radius, "8px", "Input border-radius")


def test_ui_table(driver: SelfHealingDriver) -> None:
    
    badge_1 = driver.find_element(By.ID, "status-1")
    badge_color = _rgba_to_hex(badge_1.value_of_css_property("color"))
    _check_color(badge_color, "#22c55e", "Success badge color")

    badge_3 = driver.find_element(By.ID, "status-3")
    warning_color = _rgba_to_hex(badge_3.value_of_css_property("color"))
    _check_color(warning_color, "#f59e0b", "Warning badge color")

    table = driver.find_element(By.ID, "activity-table")
    assert table.is_displayed()
    logger.info("Table is visible")


def test_ui_footer(driver: SelfHealingDriver) -> None:
    
    footer = driver.find_element(By.ID, "main-footer")
    assert footer.is_displayed()
    logger.info("Footer is visible")

    footer_color = _rgba_to_hex(_get_css(driver, "footer-text", "color"))
    _check_color(footer_color, "#5c6078", "Footer text color")


def main() -> None:
    
    driver = create_driver()

    try:
        url = WEBSITE_PATH.as_uri()
        driver.get(url)
        logger.info("Page loaded: %s\n", driver.title)

        tests = [
            # Functional tests
            ("Navigation", test_navigation),
            ("Search Bar", test_search_bar),
            ("Hero Section", test_hero_section),
            ("Stat Cards", test_stat_cards),
            ("Form", test_form),
            ("Activity Table", test_activity_table),
            ("Footer", test_footer),
            # UI / CSS visual tests
            ("UI Navbar", test_ui_navbar),
            ("UI Hero", test_ui_hero),
            ("UI Buttons", test_ui_buttons),
            ("UI Stat Cards", test_ui_stat_cards),
            ("UI Form", test_ui_form),
            ("UI Table", test_ui_table),
            ("UI Footer", test_ui_footer),
        ]

        passed = 0
        review = 0
        failed = 0

        for name, test_fn in tests:
            try:
                logger.info("── Test: %s ──", name)
                test_fn(driver)
                passed += 1
            except ReviewWarning as warn:
                logger.warning("⚠ %s review: %s", name, warn)
                review += 1
            except (AssertionError, Exception) as error:
                logger.error("✗ %s failed: %s", name, error)
                failed += 1

        logger.info("══════════════════════════════")
        logger.info("Result: %d passed, %d review, %d failed", passed, review, failed)
        logger.info("══════════════════════════════")

    finally:
        driver.quit()


if __name__ == "__main__":
    main()
