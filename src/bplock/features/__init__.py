"""Timing-only feature extraction for behavioral biometrics."""

from bplock.features.extractor import (
    KEYBOARD_FEATURE_NAMES,
    POINTER_FEATURE_NAMES,
    FeatureExtractor,
)

__all__ = [
    "FeatureExtractor",
    "KEYBOARD_FEATURE_NAMES",
    "POINTER_FEATURE_NAMES",
]
