from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from selenium.webdriver.remote.webelement import WebElement


@dataclass(frozen=True)
class ElementFeatures:
    """Structured representation of a DOM element's identifying attributes."""

    tag_name: str = ""
    element_id: str = ""
    class_list: list[str] = field(default_factory=list)
    visible_text: str = ""
    xpath: str = ""
    position_x: float = 0.0
    position_y: float = 0.0
    parent_tag: str = ""


class FeatureExtractor:
    """Extracts structured DOM features from Selenium WebElements."""

    def extract(self, element: WebElement) -> ElementFeatures:
        return ElementFeatures(
            tag_name=self._get_tag_name(element),
            element_id=self._get_attribute_safe(element, "id"),
            class_list=self._get_class_list(element),
            visible_text=self._get_visible_text(element),
            xpath=self._build_xpath(element),
            position_x=self._get_position(element, "x"),
            position_y=self._get_position(element, "y"),
            parent_tag=self._get_parent_tag(element),
        )

    @staticmethod
    def _get_tag_name(element: WebElement) -> str:
        try:
            return element.tag_name.lower()
        except Exception:
            return ""

    @staticmethod
    def _get_attribute_safe(element: WebElement, attribute: str) -> str:
        try:
            return element.get_attribute(attribute) or ""
        except Exception:
            return ""

    @staticmethod
    def _get_class_list(element: WebElement) -> list[str]:
        try:
            raw_classes = element.get_attribute("class") or ""
            return [c for c in raw_classes.split() if c]
        except Exception:
            return []

    @staticmethod
    def _get_visible_text(element: WebElement) -> str:
        try:
            return (element.text or "").strip()
        except Exception:
            return ""

    @staticmethod
    def _build_xpath(element: WebElement) -> str:
        """Build an absolute XPath via JavaScript execution."""
        try:
            driver = element.parent
            script = """
            function absoluteXPath(el) {
                if (el.id) return '//*[@id="' + el.id + '"]';
                if (el === document.body) return '/html/body';
                var ix = 0;
                var siblings = el.parentNode.childNodes;
                for (var i = 0; i < siblings.length; i++) {
                    var sibling = siblings[i];
                    if (sibling === el)
                        return absoluteXPath(el.parentNode) + '/' +
                               el.tagName.toLowerCase() + '[' + (ix + 1) + ']';
                    if (sibling.nodeType === 1 && sibling.tagName === el.tagName)
                        ix++;
                }
            }
            return absoluteXPath(arguments[0]);
            """
            return driver.execute_script(script, element) or ""
        except Exception:
            return ""

    @staticmethod
    def _get_position(element: WebElement, axis: str) -> float:
        try:
            location = element.location
            return float(location.get(axis, 0.0))
        except Exception:
            return 0.0

    @staticmethod
    def _get_parent_tag(element: WebElement) -> str:
        try:
            parent = element.find_element("xpath", "..")
            return parent.tag_name.lower()
        except Exception:
            return ""
