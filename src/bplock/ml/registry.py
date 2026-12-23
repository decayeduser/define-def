"""Registry mapping engine identifiers to BehaviorDetector factories."""

from collections.abc import Callable
from typing import Any

from bplock.ml.base import BehaviorDetector
from bplock.ml.fast_ml import FastMLDetector
from bplock.types import Modality

DetectorFactory = Callable[..., BehaviorDetector]


class DetectorRegistry:
    """In-memory registry for pluggable behavioral anomaly detection engines."""

    def __init__(self) -> None:
        self._factories: dict[str, DetectorFactory] = {}

    def register(self, engine_id: str, factory: DetectorFactory) -> None:
        """Register a detector factory under the given non-empty engine_id."""
        if not isinstance(engine_id, str) or not engine_id.strip():
            raise ValueError("engine_id must be a non-empty string")
        self._factories[engine_id] = factory

    def create(
        self,
        engine_id: str,
        *,
        modality: Modality,
        device_id: str,
        **kwargs: Any,
    ) -> BehaviorDetector:
        """Instantiate a registered detector engine for the given modality and device."""
        factory = self._factories.get(engine_id)
        if factory is None:
            raise KeyError(f"Unknown detector engine: {engine_id!r}")
        return factory(modality=modality, device_id=device_id, **kwargs)

    def list_engines(self) -> list[str]:
        """Return registered engine identifiers in sorted order."""
        return sorted(self._factories.keys())


def default_registry() -> DetectorRegistry:
    """Return a DetectorRegistry pre-populated with built-in engines."""
    registry = DetectorRegistry()
    registry.register(FastMLDetector.engine_id, FastMLDetector)
    return registry
