from __future__ import annotations

import logging
from typing import Optional

from selenium.common.exceptions import NoSuchElementException
from selenium.webdriver.common.by import By
from selenium.webdriver.remote.webdriver import WebDriver
from selenium.webdriver.remote.webelement import WebElement

from .decision_engine import ConfidenceDecisionEngine, HealingDecision
from .element_cache import ElementCache
from .feature_extractor import ElementFeatures, FeatureExtractor
from .ml_classifier import MachineLearningClassifier
from .self_healing_engine import SelfHealingEngine
from .similarity_engine import SimilarityEngine

logger = logging.getLogger(__name__)


class SelfHealingDriver:
    """Wraps a Selenium WebDriver to intercept element lookup failures
    and attempt self-healing before propagating exceptions."""

    def __init__(
        self,
        driver: WebDriver,
        healing_engine: SelfHealingEngine,
        feature_extractor: FeatureExtractor,
        element_cache: ElementCache,
    ) -> None:
        self.driver = driver
        self.healing_engine = healing_engine
        self.feature_extractor = feature_extractor
        self._element_cache = element_cache

    @classmethod
    def create(
        cls,
        driver: WebDriver,
        classifier: Optional[MachineLearningClassifier] = None,
    ) -> SelfHealingDriver:
        """Factory that assembles all collaborators with default configuration."""
        feature_extractor = FeatureExtractor()
        similarity_engine = SimilarityEngine()
        ml_classifier = classifier or MachineLearningClassifier()
        decision_engine = ConfidenceDecisionEngine()
        element_cache = ElementCache()

        healing_engine = SelfHealingEngine(
            feature_extractor=feature_extractor,
            similarity_engine=similarity_engine,
            classifier=ml_classifier,
            decision_engine=decision_engine,
        )

        return cls(driver, healing_engine, feature_extractor, element_cache)

    def find_element(self, by: str, value: str) -> WebElement:
        locator_key = f"{by}={value}"

        try:
            element = self.driver.find_element(by, value)
            self._register_element(locator_key, element)
            return element
        except NoSuchElementException:
            logger.warning("Element not found: %s. Attempting self-healing...", locator_key)
            return self._attempt_healing(locator_key)

    def get(self, url: str) -> None:
        self.driver.get(url)

    def quit(self) -> None:
        self.driver.quit()

    @property
    def title(self) -> str:
        return self.driver.title

    @property
    def page_source(self) -> str:
        return self.driver.page_source

    def _register_element(self, locator_key: str, element: WebElement) -> None:
        features = self.feature_extractor.extract(element)
        self._element_cache.store(locator_key, features)

    def _attempt_healing(self, locator_key: str) -> WebElement:
        original_features = self._element_cache.lookup(locator_key)

        if original_features is None:
            raise NoSuchElementException(
                f"No previously known features for '{locator_key}'. Cannot self-heal."
            )

        result = self.healing_engine.heal(self.driver, original_features)

        if result.decision.decision == HealingDecision.FAIL:
            raise NoSuchElementException(
                f"Self-healing failed for '{locator_key}': {result.decision.message}"
            )

        if result.decision.decision == HealingDecision.REVIEW:
            logger.warning(
                "Element healed with low confidence for '%s': %s",
                locator_key,
                result.decision.message,
            )

        if result.best_candidate is None:
            raise NoSuchElementException(
                f"Self-healing produced no candidate for '{locator_key}'."
            )

        logger.info("Self-healing succeeded for '%s': %s", locator_key, result.decision.message)
        return result.best_candidate
