"""Fast CPU-only anomaly detector combining RobustScaler, IsolationForest, and L2 distance."""

from collections.abc import Sequence
import json
import math
import os
from pathlib import Path
import tempfile

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from bplock.ml.base import DetectorMetadata
from bplock.ml.calibration import QuantileCalibrator
from bplock.types import DetectionResult, FeatureWindow, Modality

_ZERO_IQR_EPS = 1e-12
_Z_CLIP = 50.0
_DIST_WEIGHT = 0.5
_NONFINITE_RAW_SCORE = 2.0 + _DIST_WEIGHT * _Z_CLIP
_METADATA_FILE = "metadata.json"
_CALIBRATOR_FILE = "calibrator.json"
_MODEL_FILE = "model.joblib"


def _ensure_private_dir(directory: Path) -> None:
    """Create missing directories with owner-only (0o700) permissions on POSIX."""
    missing: list[Path] = []
    current = directory
    while not current.exists():
        missing.append(current)
        if current == current.parent:
            break
        current = current.parent

    for path in reversed(missing):
        path.mkdir(exist_ok=True)
        if os.name == "posix":
            os.chmod(path, 0o700)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes with owner-only (0o600) permissions on POSIX."""
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        if os.name == "posix":
            os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_path, path)
        if os.name == "posix":
            os.chmod(path, 0o600)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_dump_joblib(path: Path, payload: dict[str, object]) -> None:
    """Atomically serialize a joblib payload with owner-only (0o600) permissions on POSIX."""
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        if os.name == "posix":
            os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "wb") as handle:
            joblib.dump(payload, handle)
        os.replace(tmp_path, path)
        if os.name == "posix":
            os.chmod(path, 0o600)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _windows_to_matrix(
    windows: Sequence[FeatureWindow],
    expected_dim: int | None = None,
    *,
    label: str,
) -> np.ndarray:
    """Convert feature windows to a validated finite 2D float64 numpy matrix."""
    if not windows:
        raise ValueError(f"{label} must not be empty")
    width = len(windows[0].features) if expected_dim is None else expected_dim
    if width < 1:
        raise ValueError(f"{label} feature vectors must not be empty")

    rows: list[tuple[float, ...]] = []
    for window in windows:
        if len(window.features) != width:
            raise ValueError(
                f"{label} feature dimension mismatch: expected {width}, got {len(window.features)}"
            )
        rows.append(window.features)

    matrix = np.asarray(rows, dtype=np.float64)
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{label} contains non-finite feature values")
    return matrix


class FastMLDetector:
    """Fast behavioral anomaly detector using RobustScaler + IsolationForest + robust distance."""

    engine_id: str = "fast_ml"
    display_name: str = "Fast Anomaly ML"
    min_windows_required: int = 100

    def __init__(
        self,
        modality: Modality,
        device_id: str,
        *,
        n_estimators: int = 100,
        random_state: int = 42,
    ) -> None:
        self.modality = modality
        self.device_id = device_id
        self._n_estimators = n_estimators
        self._random_state = random_state

        self._scaler: RobustScaler | None = None
        self._iso_forest: IsolationForest | None = None
        self._calibrator: QuantileCalibrator | None = None
        self._metadata: DetectorMetadata | None = None

    def _scale_matrix(self, matrix: np.ndarray) -> np.ndarray:
        """Apply fitted RobustScaler and clip scaled z-scores without overflow warnings."""
        assert self._scaler is not None
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = (matrix - self._scaler.center_) / self._scaler.scale_
        scaled = np.where(np.isnan(scaled), 0.0, scaled)
        return np.clip(scaled, -_Z_CLIP, _Z_CLIP)

    def _raw_scores(self, scaled_matrix: np.ndarray) -> np.ndarray:
        """Blend negated IsolationForest decision score with RMS robust distance."""
        assert self._iso_forest is not None
        iso_anomaly = -self._iso_forest.decision_function(scaled_matrix)
        n_features = scaled_matrix.shape[1]
        rms_dist = np.linalg.norm(scaled_matrix, axis=1) / math.sqrt(n_features)
        return iso_anomaly + _DIST_WEIGHT * rms_dist

    def fit(
        self,
        train_windows: Sequence[FeatureWindow],
        val_windows: Sequence[FeatureWindow],
    ) -> None:
        """Fit scaler, IsolationForest, and validation QuantileCalibrator."""
        x_train = _windows_to_matrix(train_windows, label="train_windows")
        n_features = x_train.shape[1]
        x_val = _windows_to_matrix(val_windows, expected_dim=n_features, label="val_windows")

        scaler = RobustScaler()
        scaler.fit(x_train)
        scale = np.asarray(scaler.scale_, dtype=np.float64).copy()
        scale[(~np.isfinite(scale)) | (scale <= _ZERO_IQR_EPS)] = 1.0
        scaler.scale_ = scale

        if not np.all(np.isfinite(scaler.center_)):
            raise ValueError("RobustScaler produced non-finite center values")

        self._scaler = scaler
        x_train_scaled = self._scale_matrix(x_train)
        x_val_scaled = self._scale_matrix(x_val)

        iso_forest = IsolationForest(
            n_estimators=self._n_estimators,
            contamination="auto",
            random_state=self._random_state,
        )
        iso_forest.fit(x_train_scaled)
        self._iso_forest = iso_forest

        raw_val = self._raw_scores(x_val_scaled)
        calibrator = QuantileCalibrator().fit(raw_val)
        self._calibrator = calibrator

        self._metadata = DetectorMetadata(
            engine_id=self.engine_id,
            display_name=self.display_name,
            modality=self.modality,
            device_id=self.device_id,
            n_features=n_features,
            n_train=len(train_windows),
            n_val=len(val_windows),
        )

    def score(self, window: FeatureWindow) -> DetectionResult:
        """Score a single FeatureWindow and return a finite calibrated score in [0.0, 1.0]."""
        if (
            self._scaler is None
            or self._iso_forest is None
            or self._calibrator is None
            or self._metadata is None
        ):
            raise RuntimeError("FastMLDetector must be fitted before score()")

        expected_dim = self._metadata.n_features
        if len(window.features) != expected_dim:
            raise ValueError(
                f"feature dimension mismatch: expected {expected_dim}, got {len(window.features)}"
            )

        vec = np.asarray(window.features, dtype=np.float64).reshape(1, expected_dim)
        if not np.all(np.isfinite(vec)):
            return DetectionResult(
                score=1.0,
                raw_score=_NONFINITE_RAW_SCORE,
                modality=self.modality,
                device_id=self.device_id,
            )

        scaled = self._scale_matrix(vec)
        raw_val = float(self._raw_scores(scaled)[0])
        if not math.isfinite(raw_val):
            return DetectionResult(
                score=1.0,
                raw_score=_NONFINITE_RAW_SCORE,
                modality=self.modality,
                device_id=self.device_id,
            )

        calibrated = self._calibrator.transform(raw_val)
        return DetectionResult(
            score=calibrated,
            raw_score=raw_val,
            modality=self.modality,
            device_id=self.device_id,
        )

    def save(self, directory: Path) -> None:
        """Persist metadata.json, calibrator.json, and model.joblib to directory."""
        if (
            self._scaler is None
            or self._iso_forest is None
            or self._calibrator is None
            or self._metadata is None
        ):
            raise RuntimeError("FastMLDetector must be fitted before save()")

        target_dir = Path(directory)
        _ensure_private_dir(target_dir)

        meta_bytes = (json.dumps(self._metadata.to_dict(), indent=2, sort_keys=True) + "\n").encode(
            "utf-8"
        )
        cal_bytes = (
            json.dumps(self._calibrator.to_dict(), indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        _atomic_write_bytes(target_dir / _METADATA_FILE, meta_bytes)
        _atomic_write_bytes(target_dir / _CALIBRATOR_FILE, cal_bytes)
        _atomic_dump_joblib(
            target_dir / _MODEL_FILE,
            {
                "scaler": self._scaler,
                "iso_forest": self._iso_forest,
            },
        )

    @classmethod
    def load(cls, directory: Path) -> "FastMLDetector":
        """Load a persisted FastMLDetector from directory."""
        source_dir = Path(directory)
        meta_raw = json.loads((source_dir / _METADATA_FILE).read_text(encoding="utf-8"))
        metadata = DetectorMetadata.from_dict(meta_raw)
        if metadata.engine_id != cls.engine_id:
            raise ValueError(
                f"Expected engine_id={cls.engine_id!r}, got {metadata.engine_id!r}"
            )

        cal_raw = json.loads((source_dir / _CALIBRATOR_FILE).read_text(encoding="utf-8"))
        calibrator = QuantileCalibrator.from_dict(cal_raw)

        payload = joblib.load(source_dir / _MODEL_FILE)
        if not isinstance(payload, dict) or "scaler" not in payload or "iso_forest" not in payload:
            raise ValueError("Invalid model.joblib payload for FastMLDetector")

        detector = cls(modality=metadata.modality, device_id=metadata.device_id)
        detector._metadata = metadata
        detector._calibrator = calibrator
        detector._scaler = payload["scaler"]
        detector._iso_forest = payload["iso_forest"]
        detector._n_estimators = detector._iso_forest.n_estimators
        detector._random_state = detector._iso_forest.random_state
        return detector
