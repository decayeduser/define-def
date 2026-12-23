"""Quantile-based calibration mapping raw anomaly scores onto [0.0, 1.0]."""

from collections.abc import Mapping
import math
from typing import Any

import numpy as np

_MIN_SCALE = 1e-4
_LOW_ANCHOR_SCORE = 0.35
_WARN_ANCHOR_SCORE = 0.78
_TAIL_SPAN = 1.0 - _WARN_ANCHOR_SCORE
_MAX_EXP_ARG = 700.0


class QuantileCalibrator:
    """Maps unbounded raw anomaly scores (higher = more anomalous) to [0.0, 1.0].

    Validation quantiles anchor the calibrated output to the shared 3-zone lock thresholds:
    - ``raw <= p50`` maps linearly into ``[0.0, 0.35]``
    - ``(p50, p95]`` maps linearly into ``(0.35, 0.78]``
    - ``raw > p95`` saturates smoothly via ``0.78 + 0.22 * (1 - exp(-(raw - p95) / scale))``
      where ``scale = max(p99 - p50, 1e-4)``.
    """

    def __init__(self) -> None:
        self._fitted = False
        self.min_score: float = 0.0
        self.p50: float = 0.0
        self.p95: float = 0.0
        self.p99: float = 0.0
        self.scale: float = _MIN_SCALE

    def fit(self, raw_val_scores: np.ndarray) -> "QuantileCalibrator":
        """Fit quantile anchors from held-out owner validation raw anomaly scores."""
        arr = np.asarray(raw_val_scores, dtype=np.float64).ravel()
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            raise ValueError("raw_val_scores must contain at least one finite value")

        min_score = float(np.min(finite))
        p50, p95, p99 = (float(v) for v in np.percentile(finite, [50.0, 95.0, 99.0]))
        self.min_score = min_score
        self.p50 = p50
        self.p95 = p95
        self.p99 = p99
        self.scale = max(p99 - p50, _MIN_SCALE)
        self._fitted = True
        return self

    def transform(self, raw_score: float) -> float:
        """Transform a single raw anomaly score into a finite float in [0.0, 1.0]."""
        if not self._fitted:
            raise RuntimeError("QuantileCalibrator must be fitted before transform()")

        raw = float(raw_score)
        if not np.isfinite(raw):
            return 1.0

        if raw <= self.p50:
            span = self.p50 - self.min_score
            if span <= 0.0:
                return _LOW_ANCHOR_SCORE if raw == self.p50 else 0.0
            frac = (raw - self.min_score) / span
            score = _LOW_ANCHOR_SCORE * min(max(frac, 0.0), 1.0)
        elif raw <= self.p95:
            span = self.p95 - self.p50
            frac = (raw - self.p50) / span
            score = _LOW_ANCHOR_SCORE + (_WARN_ANCHOR_SCORE - _LOW_ANCHOR_SCORE) * frac
        else:
            excess = raw - self.p95
            if not math.isfinite(excess):
                return 1.0
            z = min(max(excess / self.scale, 0.0), _MAX_EXP_ARG)
            score = _WARN_ANCHOR_SCORE + _TAIL_SPAN * (-math.expm1(-z))

        if not np.isfinite(score):
            return 1.0
        return float(min(max(score, 0.0), 1.0))

    def to_dict(self) -> dict[str, float]:
        """Serialize fitted calibrator parameters to a JSON-compatible dictionary."""
        if not self._fitted:
            raise RuntimeError("QuantileCalibrator must be fitted before to_dict()")
        return {
            "min_score": self.min_score,
            "p50": self.p50,
            "p95": self.p95,
            "p99": self.p99,
            "scale": self.scale,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "QuantileCalibrator":
        """Deserialize a fitted calibrator from a dictionary."""
        p50 = float(data["p50"])
        p95 = float(data["p95"])
        p99 = float(data["p99"])
        scale = float(data.get("scale", max(p99 - p50, _MIN_SCALE)))
        min_score = float(data.get("min_score", p50 - scale))

        if not all(math.isfinite(v) for v in (min_score, p50, p95, p99, scale)):
            raise ValueError("calibrator parameters must be finite floats")
        if scale <= 0.0:
            raise ValueError("calibrator scale must be > 0")
        if not (min_score <= p50 <= p95 <= p99):
            raise ValueError("calibrator quantiles must be non-decreasing")

        cal = cls()
        cal.min_score = min_score
        cal.p50 = p50
        cal.p95 = p95
        cal.p99 = p99
        cal.scale = scale
        cal._fitted = True
        return cal
