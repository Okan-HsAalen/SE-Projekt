from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

from .feature_extractor import ElementFeatures

logger = logging.getLogger(__name__)

DEFAULT_CACHE_PATH = Path(__file__).parent / "element_cache.json"


class ElementCache:
    """Persists element fingerprints to disk so they survive between test runs."""

    def __init__(self, cache_path: Path = DEFAULT_CACHE_PATH) -> None:
        self.cache_path = cache_path
        self._registry: dict[str, ElementFeatures] = {}
        self._load_from_disk()

    def store(self, locator_key: str, features: ElementFeatures) -> None:
        self._registry[locator_key] = features
        self._save_to_disk()

    def lookup(self, locator_key: str) -> ElementFeatures | None:
        return self._registry.get(locator_key)

    def _save_to_disk(self) -> None:
        data = {key: asdict(features) for key, features in self._registry.items()}
        self.cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        logger.debug(
            "Element cache saved to %s (%d entries)", self.cache_path, len(data)
        )

    def _load_from_disk(self) -> None:
        if not self.cache_path.exists():
            return

        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            for key, attrs in raw.items():
                self._registry[key] = ElementFeatures(**attrs)
            logger.info(
                "Element cache loaded: %d entries from %s",
                len(self._registry),
                self.cache_path,
            )
        except (json.JSONDecodeError, TypeError, KeyError) as error:
            logger.warning("Could not load element cache: %s — starting fresh", error)
            self._registry = {}
