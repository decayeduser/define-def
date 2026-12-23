"""Tests for BehaviorDetector contract, QuantileCalibrator, FastMLDetector, and registry."""

import json
import math
import os
from pathlib import Path
import stat
import warnings

import numpy as np
import pytest

from bplock.ml.base import BehaviorDetector, DetectorMetadata
from bplock.ml.calibration import QuantileCalibrator
from bplock.ml.fast_ml import FastMLDetector
from bplock.ml.registry import DetectorRegistry, default_registry
from bplock.types import DeviceClass, FeatureWindow, Modality


def _make_windows(rng: np.random.Generator, mean: float, spread: float, n: int) -> list[FeatureWindow]:
    return [
        FeatureWindow(
            timestamp_bucket=i,
            modality=Modality.KEYBOARD,
            device_id="kb1",
            device_class=DeviceClass.KEYBOARD,
            event_count=20,
            features=tuple(rng.normal(mean, spread, size=12).tolist()),
        )
        for i in range(n)
    ]


def test_fast_ml_separates_owner_from_outsider_and_persists(tmp_path: Path):
    rng = np.random.default_rng(42)
    train = _make_windows(rng, mean=0.10, spread=0.015, n=100)
    val = _make_windows(rng, mean=0.10, spread=0.015, n=30)
    owner_test = _make_windows(rng, mean=0.10, spread=0.015, n=25)
    outsider_test = _make_windows(rng, mean=0.35, spread=0.03, n=25)

    det = FastMLDetector(modality=Modality.KEYBOARD, device_id="kb1")
    det.fit(train, val)
    owner_scores = [det.score(w).score for w in owner_test]
    outsider_scores = [det.score(w).score for w in outsider_test]

    assert np.median(owner_scores) < 0.65
    assert np.median(outsider_scores) > 0.85
    assert all(0.0 <= s <= 1.0 for s in owner_scores + outsider_scores)

    save_dir = tmp_path / "fast_ml_kb1"
    det.save(save_dir)
    loaded = FastMLDetector.load(save_dir)
    assert loaded.score(outsider_test[0]).score == det.score(outsider_test[0]).score


def test_zero_variance_features_produce_finite_clamped_scores():
    """Review Focus #3: constant training columns must never produce NaN or crash."""
    const_train = [
        FeatureWindow(i, Modality.POINTER, "m1", DeviceClass.MOUSE, 30, tuple([5.0] * 12))
        for i in range(60)
    ]
    const_val = const_train[:15]
    det = FastMLDetector(modality=Modality.POINTER, device_id="m1")
    det.fit(const_train, const_val)
    same = det.score(const_train[0])
    extreme = det.score(
        FeatureWindow(99, Modality.POINTER, "m1", DeviceClass.MOUSE, 30, tuple([1e6] * 12))
    )
    assert math.isfinite(same.score) and 0.0 <= same.score <= 1.0
    assert math.isfinite(extreme.score) and 0.0 <= extreme.score <= 1.0
    assert extreme.score >= same.score


def test_default_registry_provides_fast_ml():
    reg = default_registry()
    assert "fast_ml" in reg.list_engines()
    det = reg.create("fast_ml", modality=Modality.KEYBOARD, device_id="kb1")
    assert det.engine_id == "fast_ml"


def test_constant_features_strict_shift_and_nonfinite_live_values_no_warnings():
    const_train = [
        FeatureWindow(i, Modality.POINTER, "m1", DeviceClass.MOUSE, 30, tuple([5.0] * 12))
        for i in range(30)
    ]
    # Add tiny floating-point noise on column 0 to simulate near-zero IQR.
    const_train[0] = FeatureWindow(
        0, Modality.POINTER, "m1", DeviceClass.MOUSE, 30, (5.0 + 1e-16,) + (5.0,) * 11
    )
    const_val = const_train[1:11]
    det = FastMLDetector(modality=Modality.POINTER, device_id="m1")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        det.fit(const_train, const_val)
        same = det.score(const_train[1])
        shifted = det.score(
            FeatureWindow(90, Modality.POINTER, "m1", DeviceClass.MOUSE, 30, tuple([5.5] * 12))
        )
        huge = det.score(
            FeatureWindow(91, Modality.POINTER, "m1", DeviceClass.MOUSE, 30, tuple([1e308] * 12))
        )
        neg_huge = det.score(
            FeatureWindow(92, Modality.POINTER, "m1", DeviceClass.MOUSE, 30, tuple([-1e308] * 12))
        )
        nan_live = det.score(
            FeatureWindow(93, Modality.POINTER, "m1", DeviceClass.MOUSE, 30, (float("nan"),) + (5.0,) * 11)
        )
        pos_inf_live = det.score(
            FeatureWindow(94, Modality.POINTER, "m1", DeviceClass.MOUSE, 30, (float("inf"),) + (5.0,) * 11)
        )
        neg_inf_live = det.score(
            FeatureWindow(95, Modality.POINTER, "m1", DeviceClass.MOUSE, 30, (float("-inf"),) + (5.0,) * 11)
        )

    assert math.isfinite(same.score) and 0.0 <= same.score <= 1.0
    assert math.isfinite(shifted.score) and shifted.score > same.score
    assert math.isfinite(huge.score) and huge.score > same.score
    assert math.isfinite(neg_huge.score) and neg_huge.score > same.score
    for res in (nan_live, pos_inf_live, neg_inf_live):
        assert math.isfinite(res.score) and res.score == 1.0
        assert math.isfinite(res.raw_score)


def test_fast_ml_works_on_small_train_val_split_without_warnings(tmp_path: Path):
    rng = np.random.default_rng(7)
    train = _make_windows(rng, mean=0.2, spread=0.05, n=8)
    val = _make_windows(rng, mean=0.2, spread=0.05, n=2)
    det = FastMLDetector(modality=Modality.KEYBOARD, device_id="kb_small")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        det.fit(train, val)
        res = det.score(val[0])
        assert math.isfinite(res.score) and 0.0 <= res.score <= 1.0
        assert math.isfinite(res.raw_score)
        assert res.modality is Modality.KEYBOARD
        assert res.device_id == "kb_small"

        save_dir = tmp_path / "small_model"
        det.save(save_dir)
        loaded = FastMLDetector.load(save_dir)
        assert loaded.score(val[1]).score == det.score(val[1]).score


def test_quantile_calibrator_curve_and_serialization():
    cal = QuantileCalibrator()
    with pytest.raises(RuntimeError):
        cal.transform(0.5)

    with pytest.raises(ValueError):
        cal.fit(np.array([float("nan"), float("inf")]))

    raw = np.linspace(0.0, 1.0, 101)
    cal.fit(raw)
    assert math.isclose(cal.transform(cal.p50), 0.35, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(cal.transform(cal.p95), 0.78, rel_tol=1e-9, abs_tol=1e-9)
    assert cal.transform(0.0) == 0.0
    assert 0.35 < cal.transform(0.75) < 0.78
    assert 0.78 < cal.transform(1.5) <= 1.0
    assert cal.transform(1e12) == 1.0
    assert cal.transform(float("nan")) == 1.0
    assert cal.transform(float("inf")) == 1.0
    assert cal.transform(float("-inf")) == 1.0

    # Monotonic across ordered raw values.
    grid = [cal.transform(float(v)) for v in np.linspace(-1.0, 5.0, 50)]
    assert all(b >= a for a, b in zip(grid, grid[1:]))

    restored = QuantileCalibrator.from_dict(cal.to_dict())
    for v in (-0.5, 0.0, 0.5, 0.95, 1.2, 5.0):
        assert restored.transform(v) == cal.transform(v)


def test_quantile_calibrator_constant_validation_scores():
    cal = QuantileCalibrator()
    cal.fit(np.full(20, 0.42))
    assert cal.transform(0.42) == 0.35
    assert cal.transform(0.0) == 0.0
    assert cal.transform(0.50) > 0.78
    assert math.isfinite(cal.transform(0.50))


def test_persistence_files_permissions_and_metadata(tmp_path: Path):
    rng = np.random.default_rng(123)
    train = _make_windows(rng, mean=0.1, spread=0.02, n=20)
    val = _make_windows(rng, mean=0.1, spread=0.02, n=5)
    det = FastMLDetector(modality=Modality.KEYBOARD, device_id="kb_perm")
    det.fit(train, val)

    save_dir = tmp_path / "models" / "kb_perm"
    det.save(save_dir)

    expected_files = ("metadata.json", "calibrator.json", "model.joblib")
    for name in expected_files:
        path = save_dir / name
        assert path.exists()
        if os.name == "posix":
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
    if os.name == "posix":
        assert stat.S_IMODE(save_dir.stat().st_mode) == 0o700

    meta = DetectorMetadata.from_dict(json.loads((save_dir / "metadata.json").read_text()))
    assert meta.engine_id == "fast_ml"
    assert meta.modality is Modality.KEYBOARD
    assert meta.device_id == "kb_perm"
    assert meta.n_features == 12
    assert meta.n_train == 20
    assert meta.n_val == 5

    # Reject mismatched engine_id on load.
    bad_dir = tmp_path / "bad_engine"
    det.save(bad_dir)
    bad_meta = json.loads((bad_dir / "metadata.json").read_text())
    bad_meta["engine_id"] = "deep_ae"
    (bad_dir / "metadata.json").write_text(json.dumps(bad_meta))
    with pytest.raises(ValueError, match="engine_id"):
        FastMLDetector.load(bad_dir)


def test_detector_validation_and_contract_errors(tmp_path: Path):
    det = FastMLDetector(modality=Modality.KEYBOARD, device_id="kb1")
    assert isinstance(det, BehaviorDetector)
    assert det.display_name == "Fast Anomaly ML"
    assert det.min_windows_required == 100

    rng = np.random.default_rng(1)
    sample = _make_windows(rng, 0.1, 0.02, 5)
    with pytest.raises(RuntimeError):
        det.score(sample[0])
    with pytest.raises(RuntimeError):
        det.save(tmp_path / "unfitted")
    with pytest.raises(ValueError):
        det.fit([], sample)
    with pytest.raises(ValueError):
        det.fit(sample, [])

    bad_train = list(sample)
    bad_train[0] = FeatureWindow(
        0, Modality.KEYBOARD, "kb1", DeviceClass.KEYBOARD, 10, (float("nan"),) + (0.1,) * 11
    )
    with pytest.raises(ValueError):
        det.fit(bad_train, sample)

    det.fit(sample, sample[:2])
    wrong_dim = FeatureWindow(
        99, Modality.KEYBOARD, "kb1", DeviceClass.KEYBOARD, 10, (0.1, 0.2)
    )
    with pytest.raises(ValueError, match="dimension"):
        det.score(wrong_dim)


def test_registry_custom_registration_and_errors():
    reg = DetectorRegistry()
    assert reg.list_engines() == []
    with pytest.raises(ValueError):
        reg.register("  ", FastMLDetector)
    with pytest.raises(KeyError):
        reg.create("missing", modality=Modality.KEYBOARD, device_id="kb1")

    reg.register("z_fast", FastMLDetector)
    reg.register("a_fast", FastMLDetector)
    assert reg.list_engines() == ["a_fast", "z_fast"]
    det = reg.create("a_fast", modality=Modality.POINTER, device_id="p1")
    assert det.modality is Modality.POINTER
    assert det.device_id == "p1"
