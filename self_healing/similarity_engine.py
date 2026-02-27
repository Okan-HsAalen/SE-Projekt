from __future__ import annotations

from dataclasses import dataclass

import Levenshtein

from .feature_extractor import ElementFeatures

DEFAULT_ID_WEIGHT = 0.35
DEFAULT_TEXT_WEIGHT = 0.25
DEFAULT_CLASS_WEIGHT = 0.25
DEFAULT_POSITION_WEIGHT = 0.15

MAX_POSITION_DISTANCE = 500.0


@dataclass
class SimilarityWeights:
    id_weight: float = DEFAULT_ID_WEIGHT
    text_weight: float = DEFAULT_TEXT_WEIGHT
    class_weight: float = DEFAULT_CLASS_WEIGHT
    position_weight: float = DEFAULT_POSITION_WEIGHT


@dataclass(frozen=True)
class SimilarityScore:
    id_similarity: float
    text_similarity: float
    class_similarity: float
    position_similarity: float
    weighted_score: float


class SimilarityEngine:
    """Computes multi-dimensional similarity between two DOM element feature sets."""

    def __init__(self, weights: SimilarityWeights | None = None) -> None:
        self.weights = weights or SimilarityWeights()

    def compute(
        self, original: ElementFeatures, candidate: ElementFeatures
    ) -> SimilarityScore:
        id_sim = self._levenshtein_similarity(original.element_id, candidate.element_id)
        text_sim = self._levenshtein_similarity(
            original.visible_text, candidate.visible_text
        )
        class_sim = self._jaccard_similarity(original.class_list, candidate.class_list)
        pos_sim = self._position_similarity(original, candidate)

        weighted = (
            self.weights.id_weight * id_sim
            + self.weights.text_weight * text_sim
            + self.weights.class_weight * class_sim
            + self.weights.position_weight * pos_sim
        )

        return SimilarityScore(
            id_similarity=id_sim,
            text_similarity=text_sim,
            class_similarity=class_sim,
            position_similarity=pos_sim,
            weighted_score=weighted,
        )

    @staticmethod
    def _levenshtein_similarity(a: str, b: str) -> float:
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        distance = Levenshtein.distance(a.lower(), b.lower())
        max_len = max(len(a), len(b))
        return 1.0 - (distance / max_len)

    @staticmethod
    def _jaccard_similarity(set_a: list[str], set_b: list[str]) -> float:
        a = set(set_a)
        b = set(set_b)
        if not a and not b:
            return 1.0
        intersection = a & b
        union = a | b
        return len(intersection) / len(union)

    @staticmethod
    def _position_similarity(
        original: ElementFeatures, candidate: ElementFeatures
    ) -> float:
        dx = original.position_x - candidate.position_x
        dy = original.position_y - candidate.position_y
        distance = (dx**2 + dy**2) ** 0.5
        return max(0.0, 1.0 - distance / MAX_POSITION_DISTANCE)
