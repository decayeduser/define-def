"""Detector protocol and metadata contract for pluggable behavioral ML engines."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from bplock.types import DetectionResult, FeatureWindow, Modality


@dataclass(frozen=True)
class DetectorMetadata:
    """Persisted metadata describing a fitted BehaviorDetector instance."""

    engine_id: str
    display_name: str
    modality: Modality
    device_id: str
    n_features: int
    n_train: int
    n_val: int
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON-compatible dictionary."""
        return {
            "engine_id": self.engine_id,
            "display_name": self.display_name,
            "modality": self.modality.value,
            "device_id": self.device_id,
            "n_features": self.n_features,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DetectorMetadata":
        """Deserialize and validate detector metadata from a dictionary."""
        n_features = int(data["n_features"])
        n_train = int(data["n_train"])
        n_val = int(data["n_val"])
        if n_features < 1:
            raise ValueError("n_features must be >= 1")
        if n_train < 1 or n_val < 1:
            raise ValueError("n_train and n_val must be >= 1")
        return cls(
            engine_id=str(data["engine_id"]),
            display_name=str(data["display_name"]),
            modality=Modality(data["modality"]),
            device_id=str(data["device_id"]),
            n_features=n_features,
            n_train=n_train,
            n_val=n_val,
            schema_version=int(data.get("schema_version", 1)),
        )


@runtime_checkable
class BehaviorDetector(Protocol):
    """Protocol implemented by all behavioral anomaly detection engines."""

    engine_id: str
    display_name: str
    min_windows_required: int
    modality: Modality
    device_id: str

    def fit(
        self,
        train_windows: Sequence[FeatureWindow],
        val_windows: Sequence[FeatureWindow],
    ) -> None:
        """Fit the model and quantile calibrator from owner train/val windows."""
        ...

    def score(self, window: FeatureWindow) -> DetectionResult:
        """Return a calibrated [0.0, 1.0] anomaly score for a single window."""
        ...

    def save(self, directory: Path) -> None:
        """Persist metadata, calibrator, and model artifacts to directory."""
        ...

    @classmethod
    def load(cls, directory: Path) -> "BehaviorDetector":
        """Load a previously saved detector from directory."""
        ...
