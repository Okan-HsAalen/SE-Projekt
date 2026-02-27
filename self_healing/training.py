from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .ml_classifier import DEFAULT_MODEL_PATH, MachineLearningClassifier

logger = logging.getLogger(__name__)

SAMPLE_COUNT = 2000
POSITIVE_RATIO = 0.5
NOISE_SCALE = 0.1


def generate_synthetic_data(
    sample_count: int = SAMPLE_COUNT,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic training data simulating element match/mismatch scenarios.

    Positive samples (match=1): high similarity values.
    Negative samples (match=0): low similarity values.
    """
    rng = np.random.default_rng(seed=42)
    positive_count = int(sample_count * POSITIVE_RATIO)
    negative_count = sample_count - positive_count

    positive_features = _generate_positive_samples(rng, positive_count)
    negative_features = _generate_negative_samples(rng, negative_count)

    features = np.vstack([positive_features, negative_features])
    labels = np.concatenate(
        [
            np.ones(positive_count, dtype=int),
            np.zeros(negative_count, dtype=int),
        ]
    )

    shuffle_indices = rng.permutation(sample_count)
    return features[shuffle_indices], labels[shuffle_indices]


def _generate_positive_samples(rng: np.random.Generator, count: int) -> np.ndarray:
    """Positive samples cluster around high similarity (0.7–1.0)."""
    base = rng.uniform(0.7, 1.0, size=(count, 4))
    noise = rng.normal(0, NOISE_SCALE, size=(count, 4))
    return np.clip(base + noise, 0.0, 1.0)


def _generate_negative_samples(rng: np.random.Generator, count: int) -> np.ndarray:
    """Negative samples cluster around low similarity (0.0–0.4)."""
    base = rng.uniform(0.0, 0.4, size=(count, 4))
    noise = rng.normal(0, NOISE_SCALE, size=(count, 4))
    return np.clip(base + noise, 0.0, 1.0)


def train_and_save_model(
    algorithm: str = "random_forest",
    model_path: Path = DEFAULT_MODEL_PATH,
) -> MachineLearningClassifier:
    """End-to-end: generate data, train, evaluate, and persist the model."""
    features, labels = generate_synthetic_data()
    logger.info("Generated %d synthetic training samples", len(labels))

    classifier = MachineLearningClassifier(algorithm=algorithm)
    metrics = classifier.train(features, labels)

    print(
        f"Training complete — Accuracy: {metrics['accuracy']:.3f} | "
        f"Precision: {metrics['precision']:.3f} | Recall: {metrics['recall']:.3f}"
    )

    classifier.save(model_path)
    return classifier


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s — %(name)s — %(message)s"
    )
    train_and_save_model()
