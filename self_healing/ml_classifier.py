from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from .similarity_engine import SimilarityScore

logger = logging.getLogger(__name__)

FEATURE_NAMES = [
    "id_similarity",
    "text_similarity",
    "class_similarity",
    "position_similarity",
]
DEFAULT_MODEL_PATH = Path(__file__).parent / "self_healing_model.pkl"
TEST_SPLIT_RATIO = 0.2
RANDOM_STATE = 42


class MachineLearningClassifier:
    """Trains and uses a classification model to predict element match probability."""

    def __init__(self, algorithm: str = "random_forest") -> None:
        self.model = self._create_model(algorithm)
        self._is_trained = False

    def train(self, features: np.ndarray, labels: np.ndarray) -> dict[str, float]:
        x_train, x_test, y_train, y_test = train_test_split(
            features, labels, test_size=TEST_SPLIT_RATIO, random_state=RANDOM_STATE
        )

        self.model.fit(x_train, y_train)
        self._is_trained = True

        predictions = self.model.predict(x_test)
        metrics = self._evaluate(y_test, predictions)
        self._log_metrics(metrics)
        return metrics

    def predict_probability(self, similarity_score: SimilarityScore) -> float:
        if not self._is_trained:
            return similarity_score.weighted_score

        feature_vector = self._to_feature_vector(similarity_score)
        probabilities = self.model.predict_proba(feature_vector)
        positive_class_index = list(self.model.classes_).index(1)
        return float(probabilities[0][positive_class_index])

    def save(self, path: Path = DEFAULT_MODEL_PATH) -> None:
        joblib.dump(self.model, path)
        logger.info("Model saved to %s", path)

    def load(self, path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model = joblib.load(path)
        self._is_trained = True
        logger.info("Model loaded from %s", path)

    @staticmethod
    def _create_model(algorithm: str) -> RandomForestClassifier | LogisticRegression:
        if algorithm == "logistic_regression":
            return LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
        return RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, class_weight="balanced"
        )

    @staticmethod
    def _to_feature_vector(score: SimilarityScore) -> np.ndarray:
        return np.array(
            [
                [
                    score.id_similarity,
                    score.text_similarity,
                    score.class_similarity,
                    score.position_similarity,
                ]
            ]
        )

    @staticmethod
    def _evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
        }

    @staticmethod
    def _log_metrics(metrics: dict[str, float]) -> None:
        logger.info(
            "Model evaluation — Accuracy: %.3f | Precision: %.3f | Recall: %.3f",
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
        )
