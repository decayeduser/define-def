"""Tests for orchestrator model persistence, restart restore, snapshots, and PIN-gated controls."""

import json
import lzma
from pathlib import Path
import pickle
from queue import Queue
import struct

import joblib
import numpy as np
import pytest

from bplock.config import AppConfig
from bplock.engine.orchestrator import ProtectionOrchestrator
from bplock.engine.state_machine import ProtectionStateMachine
from bplock.platform.base import PlatformAdapter
from bplock.security import hash_pin, verify_pin
from bplock.types import (
    DeviceClass,
    FeatureWindow,
    Modality,
    ProtectionState,
    SensitivityPreset,
)


class FakeClock:
    def __init__(self, t: float = 2000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class DummyCapture:
    def start(self, q: Queue) -> None:
        self.q = q

    def stop(self) -> None:
        pass


class DummyLocker:
    def lock(self) -> None:
        pass


def _train_and_arm(
    tmp_path: Path, clock: FakeClock, *, arm: bool = True
) -> tuple[Path, ProtectionOrchestrator]:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(data_dir=tmp_path, fast_ml_min_windows=10, pin_hash=hash_pin("4321"))
    cfg.save(cfg_path)
    adapter = PlatformAdapter("test", DummyCapture(), DummyLocker())
    orch = ProtectionOrchestrator(cfg, adapter, config_path=cfg_path, now_wall=clock)
    rng = np.random.default_rng(7)
    for i in range(10):
        orch.ingest_window(
            FeatureWindow(
                i,
                Modality.KEYBOARD,
                "kb1",
                DeviceClass.KEYBOARD,
                20,
                tuple(rng.normal(0.1, 0.01, 12)),
            )
        )
        orch.ingest_window(
            FeatureWindow(
                i,
                Modality.POINTER,
                "m1",
                DeviceClass.MOUSE,
                30,
                tuple(rng.normal(200.0, 10.0, 12)),
            )
        )
    assert orch.state == ProtectionState.DRY_RUN_WATCHING
    if arm:
        assert orch.enable_live_lock() is True
        assert orch.state == ProtectionState.WATCHING
    return cfg_path, orch


def test_restart_restores_persisted_models_and_live_watching_state(tmp_path: Path):
    """Review Focus #4: restarting after enabling live lock resumes WATCHING directly."""
    clock = FakeClock()
    cfg_path, orch = _train_and_arm(tmp_path, clock)
    orch.close()

    kb_dir = tmp_path / "models" / "fast_ml" / "keyboard_kb1"
    ptr_dir = tmp_path / "models" / "fast_ml" / "pointer_m1"
    assert kb_dir.is_dir()
    assert ptr_dir.is_dir()

    reloaded_cfg = AppConfig.load(cfg_path)
    assert reloaded_cfg.live_lock_armed is True
    orch2 = ProtectionOrchestrator(
        reloaded_cfg,
        PlatformAdapter("test", DummyCapture(), DummyLocker()),
        config_path=cfg_path,
        now_wall=clock,
    )
    assert orch2.state == ProtectionState.WATCHING
    snap = orch2.get_status_snapshot()
    assert snap.state == ProtectionState.WATCHING
    assert snap.engine_id == "fast_ml"
    assert len(snap.devices) == 2
    assert all(d.model_fitted for d in snap.devices)
    orch2.ingest_window(
        FeatureWindow(
            99,
            Modality.KEYBOARD,
            "kb1",
            DeviceClass.KEYBOARD,
            20,
            tuple([0.1] * 12),
        )
    )
    scored_snap = orch2.get_status_snapshot()
    assert scored_snap.last_score is not None
    assert scored_snap.last_modality == Modality.KEYBOARD
    assert scored_snap.last_device_id == "kb1"
    orch2.close()


def test_restart_restores_dry_run_watching_when_not_armed(tmp_path: Path):
    clock = FakeClock()
    cfg_path, orch = _train_and_arm(tmp_path, clock, arm=False)
    orch.close()

    reloaded_cfg = AppConfig.load(cfg_path)
    assert reloaded_cfg.live_lock_armed is False
    orch2 = ProtectionOrchestrator(
        reloaded_cfg,
        PlatformAdapter("test", DummyCapture(), DummyLocker()),
        config_path=cfg_path,
        now_wall=clock,
    )
    assert orch2.state == ProtectionState.DRY_RUN_WATCHING
    orch2.close()


def test_restart_stays_learning_when_model_artifacts_are_corrupt(tmp_path: Path):
    clock = FakeClock()
    cfg_path, orch = _train_and_arm(tmp_path, clock)
    orch.close()

    corrupt_meta = tmp_path / "models" / "fast_ml" / "keyboard_kb1" / "metadata.json"
    corrupt_meta.write_text("{not valid json", encoding="utf-8")

    reloaded_cfg = AppConfig.load(cfg_path)
    orch2 = ProtectionOrchestrator(
        reloaded_cfg,
        PlatformAdapter("test", DummyCapture(), DummyLocker()),
        config_path=cfg_path,
        now_wall=clock,
    )
    assert orch2.state == ProtectionState.LEARNING
    assert orch2.config.live_lock_armed is False
    assert AppConfig.load(cfg_path).live_lock_armed is False
    orch2.close()


@pytest.mark.parametrize(
    "corrupt_bytes",
    [
        b"\x78\x9c\x01\x00\x00\x00\x00\x00",  # zlib.error
        b"\x80\x04.",  # IndexError
        b"\x80\x02invalid",  # ModuleNotFoundError
    ],
)
def test_restart_stays_learning_when_model_joblib_is_corrupt(tmp_path: Path, corrupt_bytes: bytes):
    clock = FakeClock()
    cfg_path, orch = _train_and_arm(tmp_path, clock)
    orch.close()

    corrupt_model = tmp_path / "models" / "fast_ml" / "keyboard_kb1" / "model.joblib"
    corrupt_model.write_bytes(corrupt_bytes)

    reloaded_cfg = AppConfig.load(cfg_path)
    orch2 = ProtectionOrchestrator(
        reloaded_cfg,
        PlatformAdapter("test", DummyCapture(), DummyLocker()),
        config_path=cfg_path,
        now_wall=clock,
    )
    assert orch2.state == ProtectionState.LEARNING
    assert orch2.config.live_lock_armed is False
    assert AppConfig.load(cfg_path).live_lock_armed is False
    orch2.close()


@pytest.mark.parametrize(
    "error",
    [
        pickle.UnpicklingError("corrupt stream"),
        struct.error("unpack requires a buffer"),
        lzma.LZMAError("corrupt xz stream"),
    ],
)
def test_restart_stays_learning_when_model_joblib_raises_corrupt_error(
    tmp_path: Path, monkeypatch, error: Exception
):
    clock = FakeClock()
    cfg_path, orch = _train_and_arm(tmp_path, clock)
    orch.close()

    def _raise_corrupt_error(_path):
        raise error

    monkeypatch.setattr(joblib, "load", _raise_corrupt_error)

    reloaded_cfg = AppConfig.load(cfg_path)
    orch2 = ProtectionOrchestrator(
        reloaded_cfg,
        PlatformAdapter("test", DummyCapture(), DummyLocker()),
        config_path=cfg_path,
        now_wall=clock,
    )
    assert orch2.state == ProtectionState.LEARNING
    assert orch2.config.live_lock_armed is False
    assert AppConfig.load(cfg_path).live_lock_armed is False
    orch2.close()


def test_app_config_load_defaults_missing_live_lock_armed_to_false(tmp_path: Path):
    cfg_path = tmp_path / "legacy_config.json"
    legacy_payload = {
        "data_dir": str(tmp_path),
        "pin_hash": hash_pin("1234"),
        "sensitivity": "balanced",
        "engine_id": "fast_ml",
    }
    cfg_path.write_text(json.dumps(legacy_payload), encoding="utf-8")
    loaded = AppConfig.load(cfg_path)
    assert loaded.live_lock_armed is False


def test_configure_pin_persists_to_config_path(tmp_path: Path):
    clock = FakeClock()
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(data_dir=tmp_path, fast_ml_min_windows=10)
    cfg.save(cfg_path)
    orch = ProtectionOrchestrator(
        cfg,
        PlatformAdapter("test", DummyCapture(), DummyLocker()),
        config_path=cfg_path,
        now_wall=clock,
    )
    assert orch.state == ProtectionState.UNCONFIGURED
    new_hash = hash_pin("9876")
    orch.configure_pin(new_hash)
    assert orch.state == ProtectionState.LEARNING
    loaded = AppConfig.load(cfg_path)
    assert verify_pin("9876", loaded.pin_hash) is True
    orch.close()


def test_pin_gated_sensitivity_retrain_and_wipe_all_data(tmp_path: Path):
    clock = FakeClock()
    cfg_path, orch = _train_and_arm(tmp_path, clock)
    assert orch.set_sensitivity(SensitivityPreset.STRICT, pin="0000") is False
    assert orch.set_sensitivity(SensitivityPreset.STRICT, pin=None) is False
    assert orch.set_sensitivity(SensitivityPreset.STRICT, pin="4321") is True
    assert AppConfig.load(cfg_path).sensitivity == SensitivityPreset.STRICT

    assert orch.retrain_all(pin="0000") is False
    assert orch.retrain_all(pin="4321") is True

    assert orch.wipe_all_data(pin="0000") is False
    assert orch.wipe_all_data(pin="4321") is True
    assert orch.state == ProtectionState.LEARNING
    assert AppConfig.load(cfg_path).live_lock_armed is False
    assert orch.get_status_snapshot().devices == ()
    assert not (tmp_path / "models").exists()
    orch.close()


def test_set_sensitivity_without_pin_allowed_in_dry_run_and_persists(tmp_path: Path):
    clock = FakeClock()
    cfg_path, orch = _train_and_arm(tmp_path, clock, arm=False)
    assert orch.state == ProtectionState.DRY_RUN_WATCHING
    assert orch.set_sensitivity(SensitivityPreset.RELAXED) is True
    assert AppConfig.load(cfg_path).sensitivity == SensitivityPreset.RELAXED
    assert orch.enable_live_lock() is True
    assert AppConfig.load(cfg_path).live_lock_armed is True
    assert orch.set_dry_run(True, pin="4321") is True
    assert AppConfig.load(cfg_path).live_lock_armed is False
    orch.close()


def test_non_popup_pin_verification_locks_out_30s_after_5_failures(tmp_path: Path):
    clock = FakeClock()
    cfg_path, orch = _train_and_arm(tmp_path, clock)
    for _ in range(4):
        ok, wait = orch.verify_owner_pin("0000")
        assert ok is False and wait == 0.0
    ok, wait = orch.verify_owner_pin("0000")
    assert ok is False and wait == 30.0
    # Even the correct PIN is blocked during the 30s lockout window
    ok_during, wait_during = orch.verify_owner_pin("4321")
    assert ok_during is False and wait_during > 0.0
    # Wrong PIN after lockout expires re-triggers lockout until a valid PIN resets failures
    clock.advance(31.0)
    ok_retry_bad, wait_retry_bad = orch.verify_owner_pin("0000")
    assert ok_retry_bad is False and wait_retry_bad == 30.0
    clock.advance(31.0)
    ok_after, wait_after = orch.verify_owner_pin("4321")
    assert ok_after is True and wait_after == 0.0
    # Failure counter was reset after valid PIN
    ok_next_bad, wait_next_bad = orch.verify_owner_pin("0000")
    assert ok_next_bad is False and wait_next_bad == 0.0
    orch.close()


def test_status_snapshot_tracks_last_score_and_guest_remaining_seconds(tmp_path: Path):
    clock = FakeClock()
    cfg_path, orch = _train_and_arm(tmp_path, clock)
    assert orch.get_status_snapshot().last_score is None
    assert orch.get_status_snapshot().guest_remaining_seconds is None

    orch.ingest_window(
        FeatureWindow(
            99,
            Modality.KEYBOARD,
            "kb1",
            DeviceClass.KEYBOARD,
            20,
            tuple([0.1] * 12),
        )
    )
    snap = orch.get_status_snapshot()
    assert snap.last_score is not None
    assert snap.last_modality == Modality.KEYBOARD
    assert snap.last_device_id == "kb1"

    orch.pause_guest("4321", duration_seconds=120.0)
    assert orch.get_status_snapshot().guest_remaining_seconds == 120.0
    clock.advance(45.0)
    assert orch.get_status_snapshot().guest_remaining_seconds == 75.0
    assert orch.get_status_snapshot().last_score is None

    orch.pause_guest("4321", duration_seconds=None)
    assert orch.get_status_snapshot().guest_remaining_seconds is None
    orch.close()


def test_state_machine_restore_and_reset_guards(tmp_path: Path):
    clock = FakeClock()
    cfg = AppConfig(data_dir=tmp_path, pin_hash="")
    sm = ProtectionStateMachine(cfg, now_wall=clock)
    assert sm.state == ProtectionState.UNCONFIGURED
    sm.restore_ready_state(True)
    assert sm.state == ProtectionState.UNCONFIGURED

    sm.configure_pin(hash_pin("1234"))
    assert sm.state == ProtectionState.LEARNING
    sm.restore_ready_state(True)
    assert sm.state == ProtectionState.WATCHING
    sm.reset_to_learning()
    assert sm.state == ProtectionState.LEARNING
