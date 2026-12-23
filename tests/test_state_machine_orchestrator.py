"""Tests for ProtectionStateMachine and ProtectionOrchestrator."""

import math
from pathlib import Path
from queue import Queue

import numpy as np
import pytest

from bplock.config import AppConfig
from bplock.engine.orchestrator import ProtectionOrchestrator
from bplock.engine.state_machine import (
    ApproveDevice,
    ClearInputBuffers,
    DiscardStagedWindows,
    EmitDryRunAlert,
    LockFailureAlert,
    LockOS,
    NotifyLearningComplete,
    ProtectionStateMachine,
    ShowChallengePopup,
    ShowNewDevicePrompt,
    StageSafeWindow,
)
from bplock.platform.base import PlatformAdapter, ScreenLockError
from bplock.security import hash_pin
from bplock.types import (
    DeviceClass,
    DeviceKey,
    DetectionResult,
    EventKind,
    FeatureWindow,
    Modality,
    ProtectionState,
    RawInputEvent,
    SensitivityPreset,
)


class FakeClock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class DummyCapture:
    def __init__(self) -> None:
        self.started = False
        self.stopped = False
        self.q: Queue[RawInputEvent] | None = None

    def start(self, q: Queue[RawInputEvent]) -> None:
        self.started = True
        self.q = q

    def stop(self) -> None:
        self.stopped = True


class RecordingLocker:
    def __init__(self, error: Exception | None = None) -> None:
        self.calls = 0
        self.error = error

    def lock(self) -> None:
        self.calls += 1
        if self.error is not None:
            raise self.error


def _win(
    modality: Modality = Modality.KEYBOARD,
    device_id: str = "kb1",
    bucket: int = 1,
    features: tuple[float, ...] | None = None,
    device_class: DeviceClass | None = None,
    event_count: int = 20,
) -> FeatureWindow:
    dclass = device_class or (
        DeviceClass.KEYBOARD if modality == Modality.KEYBOARD else DeviceClass.MOUSE
    )
    feats = features if features is not None else tuple([0.1] * 12)
    return FeatureWindow(bucket, modality, device_id, dclass, event_count, feats)


def _armed_sm(clock: FakeClock, tmp_path: Path) -> ProtectionStateMachine:
    cfg = AppConfig(data_dir=tmp_path, sensitivity=SensitivityPreset.BALANCED)
    sm = ProtectionStateMachine(cfg, now_wall=clock)
    assert sm.state == ProtectionState.UNCONFIGURED
    sm.configure_pin("hashed")
    assert sm.state == ProtectionState.LEARNING
    actions = sm.on_learning_ready()
    assert any(isinstance(a, NotifyLearningComplete) for a in actions)
    assert sm.state == ProtectionState.DRY_RUN_WATCHING
    assert sm.enable_live_lock() is True
    assert sm.state == ProtectionState.WATCHING
    return sm


def test_onboarding_dry_run_first_and_pin_gated_disarm(tmp_path: Path):
    clock = FakeClock()
    sm = _armed_sm(clock, tmp_path)
    # Cannot disarm back to Dry-Run without verified PIN
    assert sm.set_dry_run(True, pin_verified=False) is False
    assert sm.state == ProtectionState.WATCHING
    assert sm.set_dry_run(True, pin_verified=True) is True
    assert sm.state == ProtectionState.DRY_RUN_WATCHING
    # Dry-Run emits alerts instead of locking
    w = _win()
    sm.on_window_scored(DetectionResult(0.98, 2.0, Modality.KEYBOARD, "kb1"), w, dual_modality=True)
    actions = sm.on_window_scored(
        DetectionResult(0.98, 2.0, Modality.KEYBOARD, "kb1"), w, dual_modality=True
    )
    assert any(isinstance(a, EmitDryRunAlert) for a in actions)
    assert not any(isinstance(a, LockOS) for a in actions)


def test_dynamic_3_zone_and_single_modality_extra_confirmation(tmp_path: Path):
    clock = FakeClock()
    sm = _armed_sm(clock, tmp_path)
    w = _win(Modality.POINTER, "m1")
    # Safe window stages into anti-poisoning buffer
    actions = sm.on_window_scored(
        DetectionResult(0.20, 0.1, Modality.POINTER, "m1"), w, dual_modality=False
    )
    assert any(isinstance(a, StageSafeWindow) for a in actions)
    # Single-modality high anomaly needs 3 consecutive windows (dual needs 2)
    a1 = sm.on_window_scored(
        DetectionResult(0.97, 2.0, Modality.POINTER, "m1"), w, dual_modality=False
    )
    a2 = sm.on_window_scored(
        DetectionResult(0.97, 2.0, Modality.POINTER, "m1"), w, dual_modality=False
    )
    assert not any(isinstance(a, LockOS) for a in a1 + a2)
    a3 = sm.on_window_scored(
        DetectionResult(0.97, 2.0, Modality.POINTER, "m1"), w, dual_modality=False
    )
    assert any(isinstance(a, DiscardStagedWindows) for a in a3)
    assert any(isinstance(a, LockOS) for a in a3)


def test_challenge_popup_valid_pin_cancels_with_grace_and_3_bad_pins_locks(tmp_path: Path):
    clock = FakeClock()
    sm = _armed_sm(clock, tmp_path)
    w = _win()
    sm.on_window_scored(DetectionResult(0.84, 1.0, Modality.KEYBOARD, "kb1"), w, dual_modality=True)
    a2 = sm.on_window_scored(
        DetectionResult(0.84, 1.0, Modality.KEYBOARD, "kb1"), w, dual_modality=True
    )
    assert sm.state == ProtectionState.CHALLENGE_POPUP
    assert any(isinstance(a, ShowChallengePopup) for a in a2)
    assert any(isinstance(a, DiscardStagedWindows) for a in a2)
    # Valid PIN restores WATCHING with 60s grace
    sm.on_challenge_pin_attempt(valid=True)
    assert sm.state == ProtectionState.WATCHING
    # Inside 60s grace period, anomalous windows must not re-trigger popup/lock
    clock.advance(30.0)
    assert (
        sm.on_window_scored(
            DetectionResult(0.99, 3.0, Modality.KEYBOARD, "kb1"), w, dual_modality=True
        )
        == []
    )
    assert (
        sm.on_window_scored(
            DetectionResult(0.99, 3.0, Modality.KEYBOARD, "kb1"), w, dual_modality=True
        )
        == []
    )
    assert sm.state == ProtectionState.WATCHING
    # Re-trigger popup after grace, then fail PIN 3 times -> LockOS
    clock.advance(35.0)
    sm.on_window_scored(DetectionResult(0.84, 1.0, Modality.KEYBOARD, "kb1"), w, dual_modality=True)
    sm.on_window_scored(DetectionResult(0.84, 1.0, Modality.KEYBOARD, "kb1"), w, dual_modality=True)
    assert sm.state == ProtectionState.CHALLENGE_POPUP
    assert sm.on_challenge_pin_attempt(valid=False) == []
    assert sm.on_challenge_pin_attempt(valid=False) == []
    third = sm.on_challenge_pin_attempt(valid=False)
    assert any(isinstance(a, LockOS) for a in third)
    assert sm.state == ProtectionState.WATCHING


def test_challenge_timeout_and_force_close_trigger_lock(tmp_path: Path):
    clock = FakeClock(t=200.0)
    sm = _armed_sm(clock, tmp_path)
    w = _win()
    sm.on_window_scored(DetectionResult(0.84, 1.0, Modality.KEYBOARD, "kb1"), w, dual_modality=True)
    sm.on_window_scored(DetectionResult(0.84, 1.0, Modality.KEYBOARD, "kb1"), w, dual_modality=True)
    assert sm.state == ProtectionState.CHALLENGE_POPUP
    clock.advance(9.0)
    assert sm.tick() == []
    assert sm.state == ProtectionState.CHALLENGE_POPUP
    clock.advance(1.0)
    timeout_actions = sm.tick()
    assert any(isinstance(a, LockOS) for a in timeout_actions)
    assert sm.state == ProtectionState.WATCHING

    sm.on_window_scored(DetectionResult(0.84, 1.0, Modality.KEYBOARD, "kb1"), w, dual_modality=True)
    sm.on_window_scored(DetectionResult(0.84, 1.0, Modality.KEYBOARD, "kb1"), w, dual_modality=True)
    assert sm.state == ProtectionState.CHALLENGE_POPUP
    close_actions = sm.on_challenge_closed()
    assert any(isinstance(a, LockOS) for a in close_actions)
    assert sm.state == ProtectionState.WATCHING


def test_cooldown_expires_using_wall_clock_across_sleep(tmp_path: Path):
    """Review Focus #2: wall-clock 600s cooldown resumes cleanly after sleep."""
    clock = FakeClock(t=5000.0)
    sm = _armed_sm(clock, tmp_path)
    sm.on_lock_succeeded()
    assert sm.state == ProtectionState.COOLDOWN
    clock.advance(599.0)
    sm.tick()
    assert sm.state == ProtectionState.COOLDOWN
    clock.advance(600.0)  # simulates waking after sleep past 10m
    actions = sm.tick()
    assert sm.state == ProtectionState.WATCHING
    assert any(isinstance(a, ClearInputBuffers) for a in actions)


def test_failed_os_lock_does_not_enter_silent_cooldown(tmp_path: Path):
    """Review Focus #5: OS lock failure must not silently sleep for 10 minutes."""
    clock = FakeClock()
    sm = _armed_sm(clock, tmp_path)
    actions = sm.on_lock_failed("all Linux lockers failed")
    assert sm.state != ProtectionState.COOLDOWN
    assert any(isinstance(a, LockFailureAlert) for a in actions)


def test_single_stray_touch_on_untrained_device_does_not_prompt(tmp_path: Path):
    """Review Focus #4: ignore accidental palm brush; prompt once >=5 events occur."""
    clock = FakeClock()
    sm = _armed_sm(clock, tmp_path)
    key = DeviceKey(Modality.POINTER, "new_pad")
    assert sm.on_untrained_device_activity(key, DeviceClass.TOUCHPAD, event_count=1) == []
    assert sm.state == ProtectionState.WATCHING
    # Events older than 3s expire from sliding window
    clock.advance(4.0)
    assert sm.on_untrained_device_activity(key, DeviceClass.TOUCHPAD, event_count=4) == []
    assert sm.state == ProtectionState.WATCHING
    actions = sm.on_untrained_device_activity(key, DeviceClass.TOUCHPAD, event_count=1)
    assert sm.state == ProtectionState.NEW_DEVICE_PROMPT
    assert any(isinstance(a, DiscardStagedWindows) for a in actions)
    assert any(isinstance(a, ShowNewDevicePrompt) for a in actions)
    approve_actions = sm.on_new_device_pin_attempt(valid=True)
    assert sm.state == ProtectionState.WATCHING
    assert any(isinstance(a, ApproveDevice) for a in approve_actions)


def test_new_device_prompt_auto_approves_in_dry_run_and_locks_on_timeout(tmp_path: Path):
    clock = FakeClock(t=300.0)
    cfg = AppConfig(data_dir=tmp_path, pin_hash="hashed")
    sm = ProtectionStateMachine(cfg, now_wall=clock)
    key = DeviceKey(Modality.POINTER, "dock_mouse")
    assert sm.on_untrained_device_activity(key, DeviceClass.MOUSE, event_count=1) == [
        ApproveDevice(key, DeviceClass.MOUSE)
    ]
    sm.on_learning_ready()
    assert sm.state == ProtectionState.DRY_RUN_WATCHING
    assert sm.on_untrained_device_activity(key, DeviceClass.MOUSE, event_count=1) == [
        ApproveDevice(key, DeviceClass.MOUSE)
    ]
    sm.enable_live_lock()
    sm.on_untrained_device_activity(key, DeviceClass.MOUSE, event_count=5)
    assert sm.state == ProtectionState.NEW_DEVICE_PROMPT
    clock.advance(15.0)
    actions = sm.tick()
    assert any(isinstance(a, LockOS) for a in actions)
    assert sm.state == ProtectionState.WATCHING


def test_guest_pause_requires_pin_discards_staged_and_auto_resumes(tmp_path: Path):
    clock = FakeClock(t=100.0)
    sm = _armed_sm(clock, tmp_path)
    assert sm.pause_guest(duration_seconds=900.0, pin_verified=False) == []
    assert sm.state == ProtectionState.WATCHING
    actions = sm.pause_guest(duration_seconds=900.0, pin_verified=True)
    assert sm.state == ProtectionState.PAUSED_GUEST
    assert any(isinstance(a, DiscardStagedWindows) for a in actions)
    clock.advance(901.0)
    sm.tick()
    assert sm.state == ProtectionState.WATCHING


def test_orchestrator_learns_both_modalities_and_handles_lock_error(tmp_path: Path):
    clock = FakeClock(t=1000.0)
    cfg = AppConfig(data_dir=tmp_path, fast_ml_min_windows=10, pin_hash=hash_pin("4321"))
    adapter = PlatformAdapter("test", DummyCapture(), RecordingLocker(ScreenLockError("no locker")))
    alerts = []
    orch = ProtectionOrchestrator(cfg, adapter, now_wall=clock, on_action=alerts.append)
    try:
        rng = np.random.default_rng(1)
        # Feed 10 keyboard windows only -> must remain in LEARNING until pointer also ready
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
        assert orch.state == ProtectionState.LEARNING
        # Feed 10 pointer windows -> both primary modalities ready -> fits and enters DRY_RUN_WATCHING
        for i in range(10):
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
        orch.enable_live_lock()
        assert orch.state == ProtectionState.WATCHING
        # Trigger instant lock via extreme outsider windows -> locker fails -> must NOT silently enter COOLDOWN
        for i in range(3):
            orch.ingest_window(
                FeatureWindow(
                    100 + i,
                    Modality.KEYBOARD,
                    "kb1",
                    DeviceClass.KEYBOARD,
                    20,
                    tuple([9.0] * 12),
                )
            )
        assert orch.state != ProtectionState.COOLDOWN
        assert any(isinstance(a, LockFailureAlert) for a in alerts)
    finally:
        orch.close()


def test_orchestrator_step_delayed_commit_rollback_pin_controls_and_lock_cooldown(tmp_path: Path):
    clock = FakeClock(t=1000.0)
    pin_hash = hash_pin("2580")
    cfg = AppConfig(
        data_dir=tmp_path,
        fast_ml_min_windows=10,
        delayed_commit_seconds=300,
        cooldown_seconds=600,
        pin_hash=pin_hash,
    )
    capture = DummyCapture()
    locker = RecordingLocker()
    adapter = PlatformAdapter("test", capture, locker)
    orch = ProtectionOrchestrator(cfg, adapter, now_wall=clock)
    try:
        orch.start()
        assert capture.started is True
        rng = np.random.default_rng(7)
        kb_base = rng.normal(0.1, 0.005, (10, 12))
        ptr_base = rng.normal(200.0, 2.0, (10, 12))
        for i in range(10):
            orch.ingest_window(_win(Modality.KEYBOARD, "kb1", i, tuple(kb_base[i])))
            orch.ingest_window(_win(Modality.POINTER, "m1", i, tuple(ptr_base[i])))
        assert orch.state == ProtectionState.DRY_RUN_WATCHING

        assert orch.enable_live_lock() is True
        assert orch.state == ProtectionState.WATCHING

        # PIN-gated disarm back to dry-run
        assert orch.set_dry_run(True, pin="0000") is False
        assert orch.state == ProtectionState.WATCHING
        assert orch.set_dry_run(True, pin="2580") is True
        assert orch.state == ProtectionState.DRY_RUN_WATCHING
        assert orch.set_dry_run(False) is True
        assert orch.state == ProtectionState.WATCHING

        # Safe window stages, then commits after 300s
        kb_key = DeviceKey(Modality.KEYBOARD, "kb1")
        kb_center = tuple(float(v) for v in np.mean(kb_base, axis=0))
        initial_count = orch.archive.count_windows(kb_key)
        orch.ingest_window(_win(Modality.KEYBOARD, "kb1", 20, kb_center))
        assert orch.commit_buffer.pending_count() == 1
        clock.advance(299.0)
        orch.step()
        assert orch.archive.count_windows(kb_key) == initial_count
        clock.advance(2.0)
        orch.step()
        assert orch.archive.count_windows(kb_key) == initial_count + 1

        # Stage another safe window, then pause guest with valid PIN -> rolls back staged buffer
        orch.ingest_window(_win(Modality.KEYBOARD, "kb1", 21, kb_center))
        assert orch.commit_buffer.pending_count() == 1
        assert orch.pause_guest("0000", duration_seconds=120.0) == []
        assert orch.state == ProtectionState.WATCHING
        orch.pause_guest("2580", duration_seconds=120.0)
        assert orch.state == ProtectionState.PAUSED_GUEST
        assert orch.commit_buffer.pending_count() == 0
        assert orch.resume_from_guest("0000") == []
        assert orch.state == ProtectionState.PAUSED_GUEST
        orch.resume_from_guest("2580")
        assert orch.state == ProtectionState.WATCHING

        # Simultaneous dual-modality extreme outsider windows in same bucket lock in 2 buckets
        for b in (50, 51):
            orch.ingest_window(_win(Modality.KEYBOARD, "kb1", b, tuple([9.0] * 12)))
            orch.ingest_window(_win(Modality.POINTER, "m1", b, tuple([9000.0] * 12)))
        assert locker.calls == 1
        assert orch.state == ProtectionState.COOLDOWN

        # Cooldown resumes cleanly after 600s wall-clock elapsed
        clock.advance(601.0)
        actions = orch.step()
        assert orch.state == ProtectionState.WATCHING
        assert any(isinstance(a, ClearInputBuffers) for a in actions)

        # Raw events from unapproved device trigger NEW_DEVICE_PROMPT via step()
        assert capture.q is not None
        for idx in range(5):
            capture.q.put_nowait(
                RawInputEvent(
                    timestamp=clock() + idx * 0.1,
                    modality=Modality.POINTER,
                    device_id="stranger_usb",
                    device_class=DeviceClass.MOUSE,
                    kind=EventKind.POINTER_MOVE,
                    dx=1.0,
                    dy=0.0,
                )
            )
        step_actions = orch.step()
        assert orch.state == ProtectionState.NEW_DEVICE_PROMPT
        assert any(isinstance(a, ShowNewDevicePrompt) for a in step_actions)
        assert orch.submit_new_device_pin("2580") == [
            ApproveDevice(DeviceKey(Modality.POINTER, "stranger_usb"), DeviceClass.MOUSE)
        ]
        assert orch.state == ProtectionState.WATCHING
        assert orch.archive.is_device_approved(DeviceKey(Modality.POINTER, "stranger_usb")) is True

        orch.stop()
        assert capture.stopped is True
    finally:
        orch.close()


def test_configure_pin_rejects_empty_hash(tmp_path: Path):
    cfg = AppConfig(data_dir=tmp_path)
    sm = ProtectionStateMachine(cfg)
    with pytest.raises(ValueError):
        sm.configure_pin("   ")


def test_orchestrator_same_bucket_multi_device_does_not_double_count_streak(tmp_path: Path):
    clock = FakeClock(t=1000.0)
    cfg = AppConfig(data_dir=tmp_path, fast_ml_min_windows=10, pin_hash=hash_pin("1234"))
    locker = RecordingLocker()
    adapter = PlatformAdapter("test", DummyCapture(), locker)
    orch = ProtectionOrchestrator(cfg, adapter, now_wall=clock)
    try:
        rng = np.random.default_rng(3)
        for i in range(10):
            orch.ingest_window(_win(Modality.KEYBOARD, "kb1", i, tuple(rng.normal(0.1, 0.005, 12))))
            orch.ingest_window(_win(Modality.KEYBOARD, "kb2", i, tuple(rng.normal(0.1, 0.005, 12))))
            orch.ingest_window(_win(Modality.POINTER, "m1", i, tuple(rng.normal(200.0, 2.0, 12))))
        assert orch.state == ProtectionState.DRY_RUN_WATCHING
        orch.enable_live_lock()
        # Two keyboards firing in the same bucket (single-modality) must count as 1 bucket, not 2
        # so 2 buckets must NOT reach the 3-bucket single-modality instant-lock threshold.
        for b in (30, 31):
            orch.ingest_window(_win(Modality.KEYBOARD, "kb1", b, tuple([9.0] * 12)))
            orch.ingest_window(_win(Modality.KEYBOARD, "kb2", b, tuple([9.0] * 12)))
        assert locker.calls == 0
        # Third bucket completes the 3-bucket single-modality instant lock
        orch.ingest_window(_win(Modality.KEYBOARD, "kb1", 32, tuple([9.0] * 12)))
        assert locker.calls == 1
        assert orch.state == ProtectionState.COOLDOWN
    finally:
        orch.close()


class _FeatureZeroScoreDetector:
    """Test detector that returns window.features[0] directly as its calibrated score."""

    engine_id = "stub"
    display_name = "Stub"
    min_windows_required = 2

    def __init__(self, modality: Modality, device_id: str) -> None:
        self.modality = modality
        self.device_id = device_id

    def fit(self, train_windows, val_windows) -> None:
        del train_windows, val_windows

    def score(self, window: FeatureWindow) -> DetectionResult:
        return DetectionResult(
            score=float(window.features[0]),
            raw_score=float(window.features[0]),
            modality=self.modality,
            device_id=self.device_id,
        )

    def save(self, directory: Path) -> None:
        del directory

    @classmethod
    def load(cls, directory: Path):
        raise NotImplementedError(directory)


def _stub_registry():
    from bplock.ml.registry import DetectorRegistry

    reg = DetectorRegistry()
    reg.register("stub", _FeatureZeroScoreDetector)
    return reg


def test_orchestrator_step_stages_all_safe_windows_in_multi_window_bucket(tmp_path: Path):
    clock = FakeClock(t=150.0)
    cfg = AppConfig(
        data_dir=tmp_path,
        engine_id="stub",
        fast_ml_min_windows=2,
        delayed_commit_seconds=300,
        window_seconds=15.0,
        pin_hash=hash_pin("1234"),
    )
    capture = DummyCapture()
    locker = RecordingLocker()
    adapter = PlatformAdapter("test", capture, locker)
    orch = ProtectionOrchestrator(
        cfg,
        adapter,
        registry=_stub_registry(),
        now_wall=clock,
    )
    try:
        for i in range(2):
            orch.ingest_window(_win(Modality.KEYBOARD, "kb1", i, (0.1,)))
            orch.ingest_window(_win(Modality.POINTER, "m1", i, (0.1,)))
        assert orch.state == ProtectionState.DRY_RUN_WATCHING
        orch.enable_live_lock()
        orch.start()
        assert capture.q is not None

        # Queue enough events in bucket 10 (t=150..164) and a flush event at t=165 for both devices.
        base_t = 150.0
        for idx in range(7):
            capture.q.put_nowait(
                RawInputEvent(
                    timestamp=base_t + idx * 0.2,
                    modality=Modality.KEYBOARD,
                    device_id="kb1",
                    device_class=DeviceClass.KEYBOARD,
                    kind=EventKind.KEY_DOWN,
                    ephemeral_key_token=idx,
                )
            )
            capture.q.put_nowait(
                RawInputEvent(
                    timestamp=base_t + idx * 0.2 + 0.05,
                    modality=Modality.KEYBOARD,
                    device_id="kb1",
                    device_class=DeviceClass.KEYBOARD,
                    kind=EventKind.KEY_UP,
                    ephemeral_key_token=idx,
                )
            )
        for idx in range(26):
            capture.q.put_nowait(
                RawInputEvent(
                    timestamp=base_t + idx * 0.1,
                    modality=Modality.POINTER,
                    device_id="m1",
                    device_class=DeviceClass.MOUSE,
                    kind=EventKind.POINTER_MOVE,
                    dx=0.01,
                    dy=0.0,
                )
            )
        # Flush events at t=165.0 trigger both kb1 and m1 to emit bucket 10 in one step().
        capture.q.put_nowait(
            RawInputEvent(
                timestamp=base_t + 15.0,
                modality=Modality.KEYBOARD,
                device_id="kb1",
                device_class=DeviceClass.KEYBOARD,
                kind=EventKind.KEY_DOWN,
                ephemeral_key_token=99,
            )
        )
        capture.q.put_nowait(
            RawInputEvent(
                timestamp=base_t + 15.0,
                modality=Modality.POINTER,
                device_id="m1",
                device_class=DeviceClass.MOUSE,
                kind=EventKind.POINTER_MOVE,
                dx=0.01,
                dy=0.0,
            )
        )

        actions = orch.step()
        staged = [a for a in actions if isinstance(a, StageSafeWindow)]
        assert {DeviceKey(a.window.modality, a.window.device_id) for a in staged} == {
            DeviceKey(Modality.KEYBOARD, "kb1"),
            DeviceKey(Modality.POINTER, "m1"),
        }
        assert orch.commit_buffer.pending_count() == 2

        clock.advance(301.0)
        orch.step()
        assert orch.archive.count_windows(DeviceKey(Modality.KEYBOARD, "kb1")) == 3
        assert orch.archive.count_windows(DeviceKey(Modality.POINTER, "m1")) == 3
    finally:
        orch.close()


def test_orchestrator_ignores_out_of_order_stale_bucket_without_double_count_or_reset(
    tmp_path: Path,
):
    clock = FakeClock(t=1000.0)
    cfg = AppConfig(
        data_dir=tmp_path,
        engine_id="stub",
        fast_ml_min_windows=2,
        cooldown_seconds=600,
        pin_hash=hash_pin("1234"),
    )
    locker = RecordingLocker()
    adapter = PlatformAdapter("test", DummyCapture(), locker)
    orch = ProtectionOrchestrator(
        cfg,
        adapter,
        registry=_stub_registry(),
        now_wall=clock,
    )
    try:
        for i in range(2):
            orch.ingest_window(_win(Modality.KEYBOARD, "kb1", i, (0.1,)))
            orch.ingest_window(_win(Modality.POINTER, "m1", i, (0.1,)))
        orch.enable_live_lock()

        # Subcase 1: late anomalous window for bucket 50 after bucket 51 must NOT double-count.
        orch.ingest_window(_win(Modality.KEYBOARD, "kb1", 50, (0.99,)))
        orch.ingest_window(_win(Modality.KEYBOARD, "kb1", 51, (0.99,)))
        assert locker.calls == 0
        assert orch.ingest_window(_win(Modality.POINTER, "m1", 50, (0.99,))) == []
        assert locker.calls == 0
        assert orch._last_scored_bucket == 51
        orch.ingest_window(_win(Modality.KEYBOARD, "kb1", 52, (0.99,)))
        assert locker.calls == 1
        assert orch.state == ProtectionState.COOLDOWN

        # Resume after cooldown.
        clock.advance(601.0)
        orch.step()
        assert orch.state == ProtectionState.WATCHING

        # Subcase 2: late safe window for bucket 60 after bucket 61 must NOT reset streak.
        orch.ingest_window(_win(Modality.KEYBOARD, "kb1", 60, (0.99,)))
        orch.ingest_window(_win(Modality.KEYBOARD, "kb1", 61, (0.99,)))
        assert orch.ingest_window(_win(Modality.POINTER, "m1", 60, (0.05,))) == []
        assert orch._last_scored_bucket == 61
        orch.ingest_window(_win(Modality.KEYBOARD, "kb1", 62, (0.99,)))
        assert locker.calls == 2
        assert orch.state == ProtectionState.COOLDOWN
    finally:
        orch.close()


def test_orchestrator_clear_input_buffers_drains_event_queue(tmp_path: Path):
    clock = FakeClock(t=1000.0)
    cfg = AppConfig(
        data_dir=tmp_path,
        engine_id="stub",
        fast_ml_min_windows=2,
        pin_hash=hash_pin("2580"),
    )
    capture = DummyCapture()
    locker = RecordingLocker()
    adapter = PlatformAdapter("test", capture, locker)
    orch = ProtectionOrchestrator(
        cfg,
        adapter,
        registry=_stub_registry(),
        now_wall=clock,
    )
    try:
        for i in range(2):
            orch.ingest_window(_win(Modality.KEYBOARD, "kb1", i, (0.1,)))
            orch.ingest_window(_win(Modality.POINTER, "m1", i, (0.1,)))
        orch.enable_live_lock()
        orch.start()
        assert capture.q is not None

        # Guest events queued during PAUSED_GUEST must be dropped on resume_from_guest().
        orch.pause_guest("2580", duration_seconds=60.0)
        for idx in range(6):
            capture.q.put_nowait(
                RawInputEvent(
                    timestamp=clock() + idx * 0.1,
                    modality=Modality.POINTER,
                    device_id="guest_mouse",
                    device_class=DeviceClass.MOUSE,
                    kind=EventKind.POINTER_MOVE,
                    dx=2.0,
                    dy=0.0,
                )
            )
        resume_actions = orch.resume_from_guest("2580")
        assert any(isinstance(a, ClearInputBuffers) for a in resume_actions)
        assert capture.q.empty() is True
        assert orch.step() == []
        assert orch.state == ProtectionState.WATCHING

        # Pre-challenge events queued during CHALLENGE_POPUP must be dropped on valid PIN.
        orch.ingest_window(_win(Modality.KEYBOARD, "kb1", 20, (0.85,)))
        orch.ingest_window(_win(Modality.KEYBOARD, "kb1", 21, (0.85,)))
        assert orch.state == ProtectionState.CHALLENGE_POPUP
        for idx in range(6):
            capture.q.put_nowait(
                RawInputEvent(
                    timestamp=clock() + idx * 0.1,
                    modality=Modality.POINTER,
                    device_id="outsider_mouse",
                    device_class=DeviceClass.MOUSE,
                    kind=EventKind.POINTER_MOVE,
                    dx=3.0,
                    dy=0.0,
                )
            )
        challenge_actions = orch.submit_challenge_pin("2580")
        assert any(isinstance(a, ClearInputBuffers) for a in challenge_actions)
        assert capture.q.empty() is True
        assert orch.step() == []
        assert orch.state == ProtectionState.WATCHING
    finally:
        orch.close()


def test_set_dry_run_false_while_watching_keeps_transient_buffers(tmp_path: Path):
    clock = FakeClock(t=1000.0)
    mono = FakeClock(t=500.0)
    cfg = AppConfig(
        data_dir=tmp_path,
        engine_id="stub",
        fast_ml_min_windows=2,
        pin_hash=hash_pin("1234"),
    )
    capture = DummyCapture()
    adapter = PlatformAdapter("test", capture, RecordingLocker())
    orch = ProtectionOrchestrator(
        cfg,
        adapter,
        registry=_stub_registry(),
        now_wall=clock,
        now_monotonic=mono,
    )
    try:
        for i in range(2):
            orch.ingest_window(_win(Modality.KEYBOARD, "kb1", i, (0.1,)))
            orch.ingest_window(_win(Modality.POINTER, "m1", i, (0.1,)))
        orch.enable_live_lock()
        orch.start()
        assert capture.q is not None

        orch.ingest_window(_win(Modality.KEYBOARD, "kb1", 40, (0.85,)))
        capture.q.put_nowait(
            RawInputEvent(
                timestamp=500.0,
                modality=Modality.KEYBOARD,
                device_id="kb1",
                device_class=DeviceClass.KEYBOARD,
                kind=EventKind.KEY_DOWN,
                ephemeral_key_token=1,
            )
        )
        orch.step()

        assert len(orch.extractor._buffers) == 1
        assert 40 in orch._bucket_results
        assert 40 in orch._bucket_pre_streaks
        assert orch._last_scored_bucket == 40

        assert orch.set_dry_run(False) is True
        assert orch.state == ProtectionState.WATCHING
        assert len(orch.extractor._buffers) == 1
        assert 40 in orch._bucket_results
        assert 40 in orch._bucket_pre_streaks
        assert orch._last_scored_bucket == 40
    finally:
        orch.close()


def test_orchestrator_wall_clock_buckets_match_between_windows_and_devices(tmp_path: Path):
    wall_start = 1_700_000_000.0
    mono_start = 500.0
    clock = FakeClock(t=wall_start)
    mono = FakeClock(t=mono_start)
    cfg = AppConfig(
        data_dir=tmp_path,
        engine_id="stub",
        fast_ml_min_windows=2,
        window_seconds=15.0,
        pin_hash=hash_pin("1234"),
    )
    capture = DummyCapture()
    adapter = PlatformAdapter("test", capture, RecordingLocker())
    orch = ProtectionOrchestrator(
        cfg,
        adapter,
        registry=_stub_registry(),
        now_wall=clock,
        now_monotonic=mono,
    )
    try:
        orch.start()
        assert capture.q is not None

        for i in range(14):
            kind = EventKind.KEY_DOWN if i % 2 == 0 else EventKind.KEY_UP
            capture.q.put_nowait(
                RawInputEvent(
                    timestamp=mono_start + i * 0.1,
                    modality=Modality.KEYBOARD,
                    device_id="kb1",
                    device_class=DeviceClass.KEYBOARD,
                    kind=kind,
                    ephemeral_key_token=10 + (i // 2),
                )
            )
        # Process initial events at wall_start so device approval records wall_start's bucket.
        orch.step()
        # Advance both clocks past one window boundary and flush via next event.
        clock.advance(16.0)
        mono.advance(16.0)
        capture.q.put_nowait(
            RawInputEvent(
                timestamp=mono_start + 16.0,
                modality=Modality.KEYBOARD,
                device_id="kb1",
                device_class=DeviceClass.KEYBOARD,
                kind=EventKind.KEY_DOWN,
                ephemeral_key_token=99,
            )
        )
        orch.step()

        expected_bucket = int(math.floor(wall_start / 15.0))
        kb_key = DeviceKey(Modality.KEYBOARD, "kb1")
        stored_windows = orch.archive.get_windows(kb_key)
        assert len(stored_windows) == 1
        assert stored_windows[0].timestamp_bucket == expected_bucket
        devices = {DeviceKey(d.modality, d.device_id): d for d in orch.archive.list_devices()}
        assert devices[kb_key].first_seen_bucket == expected_bucket

        # Verify ApproveDevice path also uses the same wall-clock bucket domain.
        orch.ingest_window(_win(Modality.KEYBOARD, "kb1", expected_bucket + 1, (0.1,)))
        for i in range(2):
            orch.ingest_window(_win(Modality.POINTER, "m1", expected_bucket + i, (0.1,)))
        orch.enable_live_lock()
        clock.t = 1_700_000_120.0
        mono.t = 620.0
        for idx in range(5):
            capture.q.put_nowait(
                RawInputEvent(
                    timestamp=620.0 + idx * 0.1,
                    modality=Modality.POINTER,
                    device_id="new_mouse",
                    device_class=DeviceClass.MOUSE,
                    kind=EventKind.POINTER_MOVE,
                    dx=1.0,
                    dy=0.0,
                )
            )
        orch.step()
        assert orch.state == ProtectionState.NEW_DEVICE_PROMPT
        orch.submit_new_device_pin("1234")
        devices = {DeviceKey(d.modality, d.device_id): d for d in orch.archive.list_devices()}
        assert devices[DeviceKey(Modality.POINTER, "new_mouse")].first_seen_bucket == int(
            math.floor(1_700_000_120.0 / 15.0)
        )
    finally:
        orch.close()


def test_orchestrator_fused_safe_bucket_stages_only_individual_safe_windows(tmp_path: Path):
    clock = FakeClock(t=150.0)
    mono = FakeClock(t=150.0)
    cfg = AppConfig(
        data_dir=tmp_path,
        engine_id="stub",
        fast_ml_min_windows=2,
        delayed_commit_seconds=300,
        window_seconds=15.0,
        sensitivity=SensitivityPreset.BALANCED,
        pin_hash=hash_pin("1234"),
    )
    capture = DummyCapture()
    adapter = PlatformAdapter("test", capture, RecordingLocker())
    orch = ProtectionOrchestrator(
        cfg,
        adapter,
        registry=_stub_registry(),
        now_wall=clock,
        now_monotonic=mono,
    )
    try:
        for i in range(2):
            orch.ingest_window(_win(Modality.KEYBOARD, "kb1", i, (0.1,)))
            orch.ingest_window(_win(Modality.POINTER, "m1", i, (0.1,)))
        orch.enable_live_lock()

        # Batch path: scores 0.05 (kb1) and 0.70 (m1) -> fused mean 0.375 < 0.40 (t_safe).
        # Only the 0.05 window must be staged.
        group_actions = orch._score_bucket_entries(
            [
                (
                    DetectionResult(0.05, 0.05, Modality.KEYBOARD, "kb1"),
                    _win(Modality.KEYBOARD, "kb1", 10, (0.05,)),
                ),
                (
                    DetectionResult(0.70, 0.70, Modality.POINTER, "m1"),
                    _win(Modality.POINTER, "m1", 10, (0.70,)),
                ),
            ]
        )
        orch._dispatch_actions(group_actions)
        staged = [a for a in group_actions if isinstance(a, StageSafeWindow)]
        assert len(staged) == 1
        assert staged[0].window.device_id == "kb1"
        assert orch.commit_buffer.pending_count() == 1

        # Sequential single-window path in the same bucket: 0.05 then 0.70 (fused 0.375 < 0.40).
        a1 = orch.ingest_window(_win(Modality.KEYBOARD, "kb1", 11, (0.05,)))
        a2 = orch.ingest_window(_win(Modality.POINTER, "m1", 11, (0.70,)))
        assert [a.window.device_id for a in a1 if isinstance(a, StageSafeWindow)] == ["kb1"]
        assert [a for a in a2 if isinstance(a, StageSafeWindow)] == []
        assert orch.commit_buffer.pending_count() == 2
    finally:
        orch.close()


def test_orchestrator_step_uses_approved_device_cache_without_sqlite_queries(
    tmp_path: Path,
    monkeypatch,
):
    clock = FakeClock(t=1000.0)
    cfg = AppConfig(
        data_dir=tmp_path,
        engine_id="stub",
        fast_ml_min_windows=2,
        pin_hash=hash_pin("1234"),
    )
    capture = DummyCapture()
    adapter = PlatformAdapter("test", capture, RecordingLocker())
    orch = ProtectionOrchestrator(cfg, adapter, registry=_stub_registry(), now_wall=clock)
    try:
        for i in range(2):
            orch.ingest_window(_win(Modality.KEYBOARD, "kb1", i, (0.1,)))
            orch.ingest_window(_win(Modality.POINTER, "m1", i, (0.1,)))
        orch.enable_live_lock()
        orch.start()
        assert capture.q is not None

        # Approve an untrained device through NEW_DEVICE_PROMPT.
        for idx in range(5):
            capture.q.put_nowait(
                RawInputEvent(
                    timestamp=clock() + idx * 0.05,
                    modality=Modality.POINTER,
                    device_id="approved_usb",
                    device_class=DeviceClass.MOUSE,
                    kind=EventKind.POINTER_MOVE,
                    dx=1.0,
                    dy=0.0,
                )
            )
        orch.step()
        assert orch.state == ProtectionState.NEW_DEVICE_PROMPT
        orch.submit_new_device_pin("1234")
        assert orch.state == ProtectionState.WATCHING

        calls = 0
        real_is_approved = orch.archive.is_device_approved

        def spy_is_approved(key: DeviceKey) -> bool:
            nonlocal calls
            calls += 1
            return real_is_approved(key)

        monkeypatch.setattr(orch.archive, "is_device_approved", spy_is_approved)
        for idx in range(50):
            capture.q.put_nowait(
                RawInputEvent(
                    timestamp=clock() + 10.0 + idx * 0.01,
                    modality=Modality.POINTER,
                    device_id="approved_usb",
                    device_class=DeviceClass.MOUSE,
                    kind=EventKind.POINTER_MOVE,
                    dx=2.0,
                    dy=0.0,
                )
            )
        orch.step()
        assert calls == 0
        assert orch.state == ProtectionState.WATCHING
    finally:
        orch.close()

    # Restart against the same DB: cache must be seeded from archive.list_devices().
    capture2 = DummyCapture()
    orch2 = ProtectionOrchestrator(
        cfg,
        PlatformAdapter("test", capture2, RecordingLocker()),
        registry=_stub_registry(),
        now_wall=clock,
    )
    try:
        assert DeviceKey(Modality.POINTER, "approved_usb") in orch2._approved_devices
        orch2.configure_pin(cfg.pin_hash)
        orch2.start()
        assert capture2.q is not None
        calls2 = 0
        real_is_approved2 = orch2.archive.is_device_approved

        def spy_is_approved2(key: DeviceKey) -> bool:
            nonlocal calls2
            calls2 += 1
            return real_is_approved2(key)

        monkeypatch.setattr(orch2.archive, "is_device_approved", spy_is_approved2)
        for idx in range(50):
            capture2.q.put_nowait(
                RawInputEvent(
                    timestamp=clock() + 20.0 + idx * 0.01,
                    modality=Modality.POINTER,
                    device_id="approved_usb",
                    device_class=DeviceClass.MOUSE,
                    kind=EventKind.POINTER_MOVE,
                    dx=2.0,
                    dy=0.0,
                )
            )
        orch2.step()
        assert calls2 == 0
    finally:
        orch2.close()


def test_pause_guest_rejects_non_finite_duration(tmp_path: Path):
    clock = FakeClock(t=100.0)
    sm = _armed_sm(clock, tmp_path)
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            sm.pause_guest(duration_seconds=bad, pin_verified=True)

