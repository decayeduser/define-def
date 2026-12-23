"""Tests for the offline owner-vs-outsider evaluation harness and calibration CLI."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from bplock.eval.harness import SessionDataset, evaluate_sessions
from bplock.ml.fast_ml import FastMLDetector
from bplock.storage.archive import FeatureArchive
from bplock.types import (
    DeviceClass,
    DetectionResult,
    FeatureWindow,
    Modality,
    SensitivityPreset,
)


def _session(rng: np.random.Generator, mean: float, spread: float, n: int) -> list[FeatureWindow]:
    return [
        FeatureWindow(
            i,
            Modality.KEYBOARD,
            "kb1",
            DeviceClass.KEYBOARD,
            20,
            tuple(rng.normal(mean, spread, size=12).tolist()),
        )
        for i in range(n)
    ]


class _ScriptedDetector:
    """Deterministic stub detector returning feature[0] as the calibrated score."""

    engine_id = "scripted"
    display_name = "Scripted"
    min_windows_required = 1

    def __init__(self, modality: Modality = Modality.KEYBOARD, device_id: str = "kb1") -> None:
        self.modality = modality
        self.device_id = device_id
        self.fitted = False

    def fit(self, train_windows, val_windows) -> None:
        self.fitted = True

    def score(self, window: FeatureWindow) -> DetectionResult:
        score = float(window.features[0])
        return DetectionResult(
            score=score,
            raw_score=score,
            modality=self.modality,
            device_id=self.device_id,
        )

    def save(self, directory: Path) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, directory: Path) -> "_ScriptedDetector":
        raise NotImplementedError


def _win_score(bucket: int, score: float) -> FeatureWindow:
    return FeatureWindow(bucket, Modality.KEYBOARD, "kb1", DeviceClass.KEYBOARD, 20, (score,))


def test_eval_harness_passes_balanced_targets_on_distinct_sessions():
    rng = np.random.default_rng(7)
    ds = SessionDataset(
        owner_train=_session(rng, 0.10, 0.015, 100),
        owner_val=_session(rng, 0.10, 0.015, 30),
        owner_test_sessions=[_session(rng, 0.10, 0.015, 60) for _ in range(3)],
        outsider_sessions=[_session(rng, 0.35, 0.03, 12) for _ in range(5)],
    )
    report = evaluate_sessions(
        lambda: FastMLDetector(Modality.KEYBOARD, "kb1"),
        ds,
        preset=SensitivityPreset.BALANCED,
        window_seconds=15.0,
    )
    assert report.false_instant_locks == 0
    assert report.false_popups_per_8h <= 1.0
    assert report.outsider_catch_rate >= 0.80
    assert report.median_detection_seconds <= 90.0
    assert report.passes_balanced_targets is True
    assert report.recommended_fallback is None


def test_eval_harness_recommends_fallback_when_false_locks_occur():
    rng = np.random.default_rng(11)
    # Shifted owner test session triggers false instant locks
    ds = SessionDataset(
        owner_train=_session(rng, 0.10, 0.01, 100),
        owner_val=_session(rng, 0.10, 0.01, 30),
        owner_test_sessions=[_session(rng, 0.40, 0.02, 20)],
        outsider_sessions=[_session(rng, 0.45, 0.02, 10)],
    )
    report = evaluate_sessions(
        lambda: FastMLDetector(Modality.KEYBOARD, "kb1"),
        ds,
        preset=SensitivityPreset.BALANCED,
        window_seconds=15.0,
    )
    assert report.passes_balanced_targets is False
    assert report.recommended_fallback in {"widen_instant_lock_window", "challenge_only_warmup"}


def test_eval_harness_recommends_challenge_only_warmup_when_both_fp_targets_fail():
    # Two warn-zone windows -> ShowChallengePopup (canceled with PIN, 60s = 4-window grace)
    # Five safe windows -> grace expires; then three lock-zone windows -> LockOS.
    owner_session = [
        _win_score(0, 0.82),
        _win_score(1, 0.82),  # triggers popup #1
        _win_score(2, 0.20),
        _win_score(3, 0.20),
        _win_score(4, 0.20),
        _win_score(5, 0.20),
        _win_score(6, 0.20),
        _win_score(7, 0.96),
        _win_score(8, 0.96),
        _win_score(9, 0.96),  # triggers instant lock #1
    ]
    outsider_session = [_win_score(i, 0.96) for i in range(4)]
    ds = SessionDataset(
        owner_train=[_win_score(0, 0.10)],
        owner_val=[_win_score(0, 0.10)],
        owner_test_sessions=[owner_session],
        outsider_sessions=[outsider_session],
    )
    report = evaluate_sessions(
        _ScriptedDetector,
        ds,
        preset=SensitivityPreset.BALANCED,
        window_seconds=15.0,
    )
    assert report.false_instant_locks == 1
    assert report.false_popups_per_8h > 1.0
    assert report.passes_balanced_targets is False
    assert report.recommended_fallback == "challenge_only_warmup"


def test_eval_harness_recommends_widen_instant_lock_window_when_only_popups_fail():
    # Two warn-zone windows -> 1 false popup, 0 false instant locks.
    owner_session = [_win_score(0, 0.82), _win_score(1, 0.82)] + [
        _win_score(i, 0.10) for i in range(2, 10)
    ]
    outsider_session = [_win_score(i, 0.96) for i in range(4)]
    ds = SessionDataset(
        owner_train=[_win_score(0, 0.10)],
        owner_val=[_win_score(0, 0.10)],
        owner_test_sessions=[owner_session],
        outsider_sessions=[outsider_session],
    )
    report = evaluate_sessions(
        _ScriptedDetector,
        ds,
        preset=SensitivityPreset.BALANCED,
        window_seconds=15.0,
    )
    assert report.false_instant_locks == 0
    assert report.false_popups_per_8h > 1.0
    assert report.passes_balanced_targets is False
    assert report.recommended_fallback == "widen_instant_lock_window"


def test_eval_harness_outsider_catch_rate_and_median_latency():
    # Session 1 caught at window 2 (warn streak=2 -> 30.0s)
    # Session 2 caught at window 3 (lock streak=3 -> 45.0s)
    # Session 3 caught at window 4 (2 safe, then 2 warn -> 60.0s)
    # Session 4 never caught (all safe)
    # Session 5 caught at window 2 (warn streak=2 -> 30.0s)
    # Caught = 4/5 = 0.80; sorted latencies = [30.0, 30.0, 45.0, 60.0] -> median = 37.5s
    ds = SessionDataset(
        owner_train=[_win_score(0, 0.10)],
        owner_val=[_win_score(0, 0.10)],
        owner_test_sessions=[[_win_score(i, 0.10) for i in range(20)]],
        outsider_sessions=[
            [_win_score(0, 0.82), _win_score(1, 0.82), _win_score(2, 0.82)],
            [_win_score(0, 0.96), _win_score(1, 0.96), _win_score(2, 0.96)],
            [_win_score(0, 0.10), _win_score(1, 0.10), _win_score(2, 0.82), _win_score(3, 0.82)],
            [_win_score(i, 0.10) for i in range(6)],
            [_win_score(0, 0.82), _win_score(1, 0.82)],
        ],
    )
    report = evaluate_sessions(
        _ScriptedDetector,
        ds,
        preset=SensitivityPreset.BALANCED,
        window_seconds=15.0,
    )
    assert report.outsider_catch_rate == pytest.approx(0.80)
    assert report.median_detection_seconds == pytest.approx(37.5)
    assert report.passes_balanced_targets is True
    assert report.recommended_fallback is None


def test_eval_harness_validates_window_seconds():
    ds = SessionDataset(
        owner_train=[_win_score(0, 0.10)],
        owner_val=[_win_score(0, 0.10)],
        owner_test_sessions=[],
        outsider_sessions=[],
    )
    with pytest.raises(ValueError, match="window_seconds"):
        evaluate_sessions(_ScriptedDetector, ds, window_seconds=0.0)


def test_cli_evaluate_sessions_runs_on_sqlite_archives(tmp_path: Path):
    rng = np.random.default_rng(21)
    owner_db = tmp_path / "owner.db"
    outsider_db = tmp_path / "outsider.db"

    owner_archive = FeatureArchive(owner_db)
    owner_archive.add_windows(_session(rng, 0.10, 0.015, 200))
    owner_archive.close()

    outsider_archive = FeatureArchive(outsider_db)
    # Create 3 distinct outsider sessions separated by bucket gaps
    outsider_windows: list[FeatureWindow] = []
    for sess_idx in range(3):
        base_bucket = sess_idx * 100
        for step in range(12):
            outsider_windows.append(
                FeatureWindow(
                    base_bucket + step,
                    Modality.KEYBOARD,
                    "kb1",
                    DeviceClass.KEYBOARD,
                    20,
                    tuple(rng.normal(0.35, 0.03, size=12).tolist()),
                )
            )
    outsider_archive.add_windows(outsider_windows)
    outsider_archive.close()

    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "evaluate_sessions.py"),
            "--owner-db",
            str(owner_db),
            "--outsider-db",
            str(outsider_db),
            "--engine",
            "fast_ml",
            "--preset",
            "balanced",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "fast_ml" in proc.stdout
    assert "balanced" in proc.stdout
    assert "PASS" in proc.stdout
    assert "Outsider catch rate" in proc.stdout


def test_cli_evaluate_sessions_returns_error_for_missing_archive(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "evaluate_sessions.py"),
            "--owner-db",
            str(tmp_path / "missing_owner.db"),
            "--outsider-db",
            str(tmp_path / "missing_outsider.db"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "Error:" in proc.stderr
