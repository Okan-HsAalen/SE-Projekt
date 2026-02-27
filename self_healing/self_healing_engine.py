from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from selenium.webdriver.remote.webdriver import WebDriver
from selenium.webdriver.remote.webelement import WebElement

from .decision_engine import ConfidenceDecisionEngine, DecisionResult, HealingDecision
from .feature_extractor import ElementFeatures, FeatureExtractor
from .ml_classifier import MachineLearningClassifier
from .similarity_engine import SimilarityEngine, SimilarityScore

logger = logging.getLogger(__name__)

CANDIDATE_SEARCH_SCOPE = "//*"


@dataclass
class HealingResult:
    original_features: ElementFeatures
    best_candidate: Optional[WebElement]
    best_score: Optional[SimilarityScore]
    decision: DecisionResult


class SelfHealingEngine:
    """Orchestrates the full self-healing pipeline:
    candidate search → feature extraction → similarity → ML prediction → decision.
    """

    def __init__(
        self,
        feature_extractor: FeatureExtractor,
        similarity_engine: SimilarityEngine,
        classifier: MachineLearningClassifier,
        decision_engine: ConfidenceDecisionEngine,
    ) -> None:
        self.feature_extractor = feature_extractor
        self.similarity_engine = similarity_engine
        self.classifier = classifier
        self.decision_engine = decision_engine

    def heal(
        self,
        driver: WebDriver,
        original_features: ElementFeatures,
    ) -> HealingResult:
        candidates = self._find_candidate_elements(driver, original_features.tag_name)
        logger.info("Found %d candidate elements for healing", len(candidates))

        best_element, best_score, best_probability = self._find_best_match(
            candidates, original_features
        )

        decision = self.decision_engine.evaluate(best_probability)
        logger.info(
            "Healing decision: %s — %s", decision.decision.value, decision.message
        )

        resolved_element = (
            best_element if decision.decision != HealingDecision.FAIL else None
        )

        return HealingResult(
            original_features=original_features,
            best_candidate=resolved_element,
            best_score=best_score,
            decision=decision,
        )

    def _find_best_match(
        self,
        candidates: list[WebElement],
        original_features: ElementFeatures,
    ) -> tuple[Optional[WebElement], Optional[SimilarityScore], float]:
        best_element: Optional[WebElement] = None
        best_score: Optional[SimilarityScore] = None
        best_probability = 0.0

        for candidate in candidates:
            candidate_features = self.feature_extractor.extract(candidate)
            score = self.similarity_engine.compute(
                original_features, candidate_features
            )
            probability = self.classifier.predict_probability(score)

            if probability > best_probability:
                best_probability = probability
                best_score = score
                best_element = candidate

        return best_element, best_score, best_probability

    @staticmethod
    def _find_candidate_elements(driver: WebDriver, tag_name: str) -> list[WebElement]:
        """Narrow candidates by tag name to avoid comparing every DOM node."""
        if tag_name:
            return driver.find_elements("tag name", tag_name)
        return driver.find_elements("xpath", CANDIDATE_SEARCH_SCOPE)
