from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

DEFAULT_HIGH_THRESHOLD = 0.85
DEFAULT_LOW_THRESHOLD = 0.50


class HealingDecision(Enum):
    AUTO_HEAL = "auto_heal"
    REVIEW = "review"
    FAIL = "fail"


@dataclass
class DecisionResult:
    decision: HealingDecision
    probability: float
    message: str


class ConfidenceDecisionEngine:
    """Applies configurable threshold logic to match probabilities."""

    def __init__(
        self,
        high_threshold: float = DEFAULT_HIGH_THRESHOLD,
        low_threshold: float = DEFAULT_LOW_THRESHOLD,
    ) -> None:
        if low_threshold >= high_threshold:
            raise ValueError("low_threshold must be less than high_threshold")
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold

    def evaluate(self, probability: float) -> DecisionResult:
        if probability >= self.high_threshold:
            return DecisionResult(
                decision=HealingDecision.AUTO_HEAL,
                probability=probability,
                message=f"Auto-healing with confidence {probability:.2%}",
            )

        if probability >= self.low_threshold:
            return DecisionResult(
                decision=HealingDecision.REVIEW,
                probability=probability,
                message=f"Manual review needed — confidence {probability:.2%}",
            )

        return DecisionResult(
            decision=HealingDecision.FAIL,
            probability=probability,
            message=f"No reliable match found — confidence {probability:.2%}",
        )
