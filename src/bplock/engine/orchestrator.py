"""Headless orchestrator connecting capture, features, archive, detectors, and state machine."""

from collections import defaultdict
from collections.abc import Callable, Sequence
import math
from pathlib import Path
import lzma
import pickle
import queue
import shutil
import struct
import threading
import time
import zlib

from bplock.config import AppConfig, PRESET_THRESHOLDS
from bplock.engine.state_machine import (
    ApproveDevice,
    ClearInputBuffers,
    DiscardStagedWindows,
    EngineAction,
    LockOS,
    ProtectionStateMachine,
    StageSafeWindow,
)
from bplock.features.extractor import FeatureExtractor
from bplock.ml import BehaviorDetector, DetectorRegistry, default_registry
from bplock.platform.base import PlatformAdapter, ScreenLockError
from bplock.security import verify_pin
from bplock.storage.archive import DelayedCommitBuffer, FeatureArchive
from bplock.types import (
    DeviceKey,
    DeviceProgress,
    DetectionResult,
    EngineStatusSnapshot,
    FeatureWindow,
    Modality,
    ProtectionState,
    RawInputEvent,
    SensitivityPreset,
)

_MAX_BUCKET_HISTORY = 3
_MAX_NON_POPUP_PIN_FAILURES = 5
_NON_POPUP_LOCKOUT_SECONDS = 30.0
_ARMED_STATES = frozenset(
    (
        ProtectionState.WATCHING,
        ProtectionState.CHALLENGE_POPUP,
        ProtectionState.NEW_DEVICE_PROMPT,
        ProtectionState.COOLDOWN,
        ProtectionState.PAUSED_GUEST,
    )
)


def _fuse_bucket_results(
    results: Sequence[DetectionResult],
    fallback: DetectionResult,
) -> tuple[DetectionResult, bool]:
    """Fuse scores across active modalities in a single timestamp bucket."""
    by_modality: dict[Modality, list[float]] = defaultdict(list)
    by_modality_raw: dict[Modality, list[float]] = defaultdict(list)
    for res in results:
        by_modality[res.modality].append(res.score)
        by_modality_raw[res.modality].append(res.raw_score)

    modality_scores = [max(vals) for vals in by_modality.values()]
    modality_raws = [max(vals) for vals in by_modality_raw.values()]
    dual_modality = len(modality_scores) >= 2

    fused_score = sum(modality_scores) / len(modality_scores)
    fused_raw = sum(modality_raws) / len(modality_raws)
    return (
        DetectionResult(
            score=fused_score,
            raw_score=fused_raw,
            modality=fallback.modality,
            device_id=fallback.device_id,
        ),
        dual_modality,
    )


class ProtectionOrchestrator:
    """Coordinates the full headless behavioral lock pipeline for UI or evaluation callers."""

    def __init__(
        self,
        config: AppConfig,
        adapter: PlatformAdapter,
        *,
        config_path: Path | None = None,
        registry: DetectorRegistry | None = None,
        now_wall: Callable[[], float] = time.time,
        now_monotonic: Callable[[], float] = time.monotonic,
        on_action: Callable[[EngineAction], None] | None = None,
        max_queue_size: int = 8192,
    ) -> None:
        if config.fast_ml_min_windows < 2:
            raise ValueError("fast_ml_min_windows must be >= 2 for chronological train/val split")
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be >= 1")

        self.config = config
        self.adapter = adapter
        self._config_path = Path(config_path) if config_path is not None else None
        self._registry = registry if registry is not None else default_registry()
        self._now_wall = now_wall
        self._now_monotonic = now_monotonic
        self._on_action = on_action
        self._lock = threading.RLock()

        self.state_machine = ProtectionStateMachine(config, now_wall=now_wall)
        self.extractor = FeatureExtractor(
            window_seconds=config.window_seconds,
            idle_gap_cap_seconds=config.idle_gap_cap_seconds,
            to_wall_time=self._mono_to_wall,
        )
        self.archive = FeatureArchive(
            config.data_dir / "features.db",
            cap_per_device=config.archive_cap_per_device,
        )
        self.commit_buffer = DelayedCommitBuffer(
            self.archive,
            delay_seconds=config.delayed_commit_seconds,
        )

        self._event_queue: queue.Queue[RawInputEvent] = queue.Queue(maxsize=max_queue_size)
        self._detectors: dict[DeviceKey, BehaviorDetector] = {}
        self._approved_devices: set[DeviceKey] = {
            DeviceKey(rec.modality, rec.device_id)
            for rec in self.archive.list_devices()
            if rec.approved
        }
        self._bucket_results: dict[int, dict[DeviceKey, DetectionResult]] = {}
        self._bucket_pre_streaks: dict[int, tuple[int, int]] = {}
        self._last_scored_bucket: int | None = None
        self._last_result: DetectionResult | None = None
        self._pin_failures = 0
        self._pin_lockout_until: float | None = None
        self._running = False
        self._closed = False
        self._load_persisted_detectors()

    @property
    def state(self) -> ProtectionState:
        """Current protection state from the underlying state machine."""
        with self._lock:
            return self.state_machine.state

    def start(self) -> None:
        """Start OS input capture into the bounded non-blocking queue."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot start a closed ProtectionOrchestrator")
            if self._running:
                return
            self.adapter.capture.start(self._event_queue)
            self._running = True

    def stop(self) -> None:
        """Stop OS input capture and discard transient in-memory buffers."""
        with self._lock:
            if self._running:
                self.adapter.capture.stop()
                self._running = False
            self._drain_and_drop_queue()
            self._clear_transient_buffers()

    def close(self) -> None:
        """Stop capture and close the persistent feature archive."""
        with self._lock:
            if self._closed:
                return
            self.stop()
            self.archive.close()
            self._closed = True

    def __enter__(self) -> "ProtectionOrchestrator":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _mono_to_wall(self, mono_ts: float) -> float:
        return self._now_wall() + (mono_ts - self._now_monotonic())

    def _drain_and_drop_queue(self) -> None:
        while True:
            try:
                self._event_queue.get_nowait()
            except queue.Empty:
                break

    def _save_config_if_configured(self) -> None:
        if self._config_path is not None:
            self.config.save(self._config_path)

    def _models_root(self) -> Path:
        return self.config.data_dir / "models" / self.config.engine_id

    def _model_dir(self, key: DeviceKey) -> Path:
        return self._models_root() / f"{key.modality.value}_{key.device_id}"

    def _load_persisted_detectors(self) -> None:
        if not (self.config.pin_hash and self.config.pin_hash.strip()):
            return
        has_pointer = False
        has_keyboard = False
        for key in sorted(self._approved_devices):
            model_dir = self._model_dir(key)
            if not model_dir.is_dir():
                continue
            try:
                prototype = self._registry.create(
                    self.config.engine_id,
                    modality=key.modality,
                    device_id=key.device_id,
                )
            except KeyError:
                continue
            try:
                detector = type(prototype).load(model_dir)
            except (
                OSError,
                ValueError,
                LookupError,
                EOFError,
                TypeError,
                ImportError,
                AttributeError,
                pickle.UnpicklingError,
                struct.error,
                lzma.LZMAError,
                zlib.error,
            ):
                # Ignore corrupt or incompatible artifacts so startup falls back safely.
                continue
            if (
                detector.modality != key.modality
                or detector.device_id != key.device_id
                or getattr(detector, "engine_id", self.config.engine_id) != self.config.engine_id
            ):
                continue
            self._detectors[key] = detector
            if key.modality == Modality.POINTER:
                has_pointer = True
            elif key.modality == Modality.KEYBOARD:
                has_keyboard = True

        if has_pointer and has_keyboard:
            self.state_machine.restore_ready_state(self.config.live_lock_armed)
        elif self.config.live_lock_armed:
            self.config.live_lock_armed = False
            self._save_config_if_configured()

    def _clear_transient_buffers(self) -> None:
        self.extractor.clear()
        self._bucket_results.clear()
        self._bucket_pre_streaks.clear()
        self._last_scored_bucket = None
        self._last_result = None

    def _prune_bucket_history(self, current_bucket: int) -> None:
        min_keep = current_bucket - (_MAX_BUCKET_HISTORY - 1)
        for bucket in list(self._bucket_results.keys()):
            if bucket < min_keep:
                del self._bucket_results[bucket]
                self._bucket_pre_streaks.pop(bucket, None)

    def _fit_device_detector(self, key: DeviceKey) -> None:
        windows = self.archive.get_windows(key)
        if len(windows) < self.config.fast_ml_min_windows:
            return
        # Chronological 80/20 split to avoid leaking future windows into training.
        split_idx = max(1, min(len(windows) - 1, int(len(windows) * 0.8)))
        train_windows = windows[:split_idx]
        val_windows = windows[split_idx:]
        detector = self._registry.create(
            self.config.engine_id,
            modality=key.modality,
            device_id=key.device_id,
        )
        detector.fit(train_windows, val_windows)
        detector.save(self._model_dir(key))
        self._detectors[key] = detector

    def _check_learning_readiness(self) -> list[EngineAction]:
        if self.state_machine.state != ProtectionState.LEARNING:
            return []

        devices = self.archive.list_devices()
        min_needed = self.config.fast_ml_min_windows
        ready_keys: list[DeviceKey] = []
        has_pointer = False
        has_keyboard = False

        for record in devices:
            key = DeviceKey(record.modality, record.device_id)
            if self.archive.count_windows(key) >= min_needed:
                ready_keys.append(key)
                if key.modality == Modality.POINTER:
                    has_pointer = True
                elif key.modality == Modality.KEYBOARD:
                    has_keyboard = True

        if not (has_pointer and has_keyboard):
            return []

        for key in ready_keys:
            if key not in self._detectors:
                self._fit_device_detector(key)

        return self.state_machine.on_learning_ready()

    def _apply_local_action(self, action: EngineAction) -> None:
        if isinstance(action, StageSafeWindow):
            self.commit_buffer.stage(action.window, self._now_wall())
        elif isinstance(action, DiscardStagedWindows):
            self.commit_buffer.discard_all()
        elif isinstance(action, ClearInputBuffers):
            self._drain_and_drop_queue()
            self._clear_transient_buffers()
        elif isinstance(action, ApproveDevice):
            now_bucket = int(math.floor(self._now_wall() / self.config.window_seconds))
            self.archive.set_device_approved(
                action.device_key,
                action.device_class,
                True,
                now_bucket=now_bucket,
            )
            self._approved_devices.add(action.device_key)

    def _notify_observers(self, actions: Sequence[EngineAction]) -> None:
        if self._on_action is None:
            return
        for action in actions:
            self._on_action(action)

    def _dispatch_actions(self, actions: Sequence[EngineAction]) -> list[EngineAction]:
        dispatched: list[EngineAction] = []
        pending = list(actions)

        while pending:
            lock_request: LockOS | None = None
            with self._lock:
                while pending:
                    action = pending.pop(0)
                    self._apply_local_action(action)
                    dispatched.append(action)
                    if isinstance(action, LockOS):
                        lock_request = action
                        break
                    if self.state_machine.state not in (
                        ProtectionState.WATCHING,
                        ProtectionState.DRY_RUN_WATCHING,
                    ):
                        self._last_scored_bucket = None

            if lock_request is not None:
                # Invoke OS locker outside self._lock so UI state reads never block.
                try:
                    self.adapter.locker.lock()
                except ScreenLockError as exc:
                    with self._lock:
                        follow_up = self.state_machine.on_lock_failed(str(exc))
                else:
                    with self._lock:
                        follow_up = self.state_machine.on_lock_succeeded()
                pending = follow_up + pending

        self._notify_observers(dispatched)
        return dispatched

    def _score_bucket_entries(
        self,
        scored: Sequence[tuple[DetectionResult, FeatureWindow]],
    ) -> list[EngineAction]:
        bucket = scored[0][1].timestamp_bucket
        if self._last_scored_bucket is not None and bucket < self._last_scored_bucket:
            # Ignore out-of-order late windows so streaks and _last_scored_bucket stay monotonic.
            return []

        if bucket not in self._bucket_pre_streaks:
            self._bucket_pre_streaks[bucket] = self.state_machine.snapshot_streaks()

        bucket_map = self._bucket_results.setdefault(bucket, {})
        for result, window in scored:
            bucket_map[DeviceKey(window.modality, window.device_id)] = result
        self._prune_bucket_history(bucket)

        fused_result, dual_modality = _fuse_bucket_results(
            list(bucket_map.values()),
            scored[-1][0],
        )
        if len(bucket_map) > 1 and self._last_scored_bucket == bucket:
            # Replace provisional streak update from an earlier window in the same bucket.
            self.state_machine.restore_streaks(self._bucket_pre_streaks[bucket])

        self._last_scored_bucket = bucket
        self._last_result = fused_result
        thresholds = PRESET_THRESHOLDS[self.config.sensitivity]
        group_actions = self.state_machine.on_window_scored(
            fused_result,
            scored[-1][1],
            dual_modality=dual_modality,
        )
        # Stage only individual windows that are themselves below t_safe when the fused bucket is safe.
        if any(isinstance(a, StageSafeWindow) for a in group_actions):
            other_actions = [a for a in group_actions if not isinstance(a, StageSafeWindow)]
            safe_stages = [
                StageSafeWindow(window)
                for result, window in scored
                if result.score < thresholds.t_safe
            ]
            return other_actions + safe_stages
        return group_actions

    def _score_single_window(self, window: FeatureWindow) -> list[EngineAction]:
        key = DeviceKey(window.modality, window.device_id)
        detector = self._detectors.get(key)
        state = self.state_machine.state

        if state == ProtectionState.LEARNING:
            self.archive.set_device_approved(
                key,
                window.device_class,
                True,
                now_bucket=window.timestamp_bucket,
            )
            self._approved_devices.add(key)
            self.archive.add_windows([window])
            return self._check_learning_readiness()

        if state not in (ProtectionState.DRY_RUN_WATCHING, ProtectionState.WATCHING):
            return []

        if detector is None:
            if state == ProtectionState.DRY_RUN_WATCHING:
                actions = self.state_machine.on_untrained_device_activity(
                    key,
                    window.device_class,
                    event_count=window.event_count,
                )
                for action in actions:
                    self._apply_local_action(action)
                self.archive.add_windows([window])
                if self.archive.count_windows(key) >= self.config.fast_ml_min_windows:
                    self._fit_device_detector(key)
                return actions

            if key in self._approved_devices:
                self.archive.add_windows([window])
                if self.archive.count_windows(key) >= self.config.fast_ml_min_windows:
                    self._fit_device_detector(key)
                return []

            return self.state_machine.on_untrained_device_activity(
                key,
                window.device_class,
                event_count=window.event_count,
            )

        result = detector.score(window)
        return self._score_bucket_entries([(result, window)])

    def _score_bucket_group(self, windows: Sequence[FeatureWindow]) -> list[EngineAction]:
        if len(windows) == 1:
            return self._score_single_window(windows[0])

        actions: list[EngineAction] = []
        scored: list[tuple[DetectionResult, FeatureWindow]] = []
        state = self.state_machine.state

        for window in windows:
            key = DeviceKey(window.modality, window.device_id)
            detector = self._detectors.get(key)
            if detector is None or state not in (
                ProtectionState.DRY_RUN_WATCHING,
                ProtectionState.WATCHING,
            ):
                actions.extend(self._score_single_window(window))
                state = self.state_machine.state
                continue
            result = detector.score(window)
            scored.append((result, window))

        if not scored or state not in (ProtectionState.DRY_RUN_WATCHING, ProtectionState.WATCHING):
            return actions

        actions.extend(self._score_bucket_entries(scored))
        return actions

    def ingest_window(self, window: FeatureWindow) -> list[EngineAction]:
        """Process a single pre-aggregated FeatureWindow through learning or detection."""
        with self._lock:
            actions = self._score_single_window(window)
        return self._dispatch_actions(actions)

    def step(self) -> list[EngineAction]:
        """Drain queued input events non-blockingly, score flushed windows, and advance timers."""
        all_actions: list[EngineAction] = []
        flushed_windows: list[FeatureWindow] = []
        max_drain = self._event_queue.maxsize

        for _ in range(max_drain):
            try:
                event = self._event_queue.get_nowait()
            except queue.Empty:
                break

            immediate_actions: list[EngineAction] = []
            with self._lock:
                state = self.state_machine.state
                key = DeviceKey(event.modality, event.device_id)
                if state in (ProtectionState.LEARNING, ProtectionState.DRY_RUN_WATCHING):
                    if key not in self._detectors and key not in self._approved_devices:
                        immediate_actions = self.state_machine.on_untrained_device_activity(
                            key,
                            event.device_class,
                            event_count=1,
                        )
                    flushed_windows.extend(self.extractor.push(event))
                elif state == ProtectionState.WATCHING:
                    if key not in self._detectors and key not in self._approved_devices:
                        immediate_actions = self.state_machine.on_untrained_device_activity(
                            key,
                            event.device_class,
                            event_count=1,
                        )
                    else:
                        flushed_windows.extend(self.extractor.push(event))

            if immediate_actions:
                all_actions.extend(self._dispatch_actions(immediate_actions))

        if flushed_windows:
            by_bucket: dict[int, list[FeatureWindow]] = defaultdict(list)
            for window in flushed_windows:
                by_bucket[window.timestamp_bucket].append(window)

            for bucket in sorted(by_bucket.keys()):
                with self._lock:
                    group_actions = self._score_bucket_group(by_bucket[bucket])
                if group_actions:
                    all_actions.extend(self._dispatch_actions(group_actions))

        with self._lock:
            tick_actions = self.state_machine.tick()
        if tick_actions:
            all_actions.extend(self._dispatch_actions(tick_actions))

        with self._lock:
            if self.state_machine.state in (
                ProtectionState.WATCHING,
                ProtectionState.DRY_RUN_WATCHING,
            ):
                self.commit_buffer.flush_mature(self._now_wall())

        return all_actions

    def configure_pin(self, pin_hash: str) -> None:
        """Configure the owner's hashed PIN and transition UNCONFIGURED to LEARNING."""
        with self._lock:
            self.state_machine.configure_pin(pin_hash)
            self._save_config_if_configured()

    def enable_live_lock(self) -> bool:
        """Arm live locking from DRY_RUN_WATCHING."""
        with self._lock:
            enabled = self.state_machine.enable_live_lock()
            if enabled:
                self._clear_transient_buffers()
                self.config.live_lock_armed = True
                self._save_config_if_configured()
            return enabled

    def _verify_owner_pin(self, pin: str | None) -> bool:
        if not isinstance(pin, str) or not self.config.pin_hash:
            return False
        return verify_pin(pin, self.config.pin_hash)

    def verify_owner_pin(self, pin: str) -> tuple[bool, float]:
        """Verify owner PIN for non-popup actions with a 30s lockout after 5 failures."""
        with self._lock:
            if not self.config.pin_hash:
                return (False, 0.0)
            now = self._now_wall()
            if self._pin_lockout_until is not None:
                remaining = self._pin_lockout_until - now
                if remaining > 0.0:
                    return (False, remaining)
                self._pin_lockout_until = None

            if self._verify_owner_pin(pin):
                self._pin_failures = 0
                self._pin_lockout_until = None
                return (True, 0.0)

            self._pin_failures += 1
            if self._pin_failures >= _MAX_NON_POPUP_PIN_FAILURES:
                self._pin_lockout_until = now + _NON_POPUP_LOCKOUT_SECONDS
                return (False, _NON_POPUP_LOCKOUT_SECONDS)
            return (False, 0.0)

    def get_status_snapshot(self) -> EngineStatusSnapshot:
        """Return an immutable point-in-time status snapshot for UI display."""
        with self._lock:
            devices = tuple(
                DeviceProgress(
                    device_key=DeviceKey(rec.modality, rec.device_id),
                    device_class=rec.device_class,
                    approved=rec.approved,
                    window_count=self.archive.count_windows(
                        DeviceKey(rec.modality, rec.device_id)
                    ),
                    fast_ml_target=self.config.fast_ml_min_windows,
                    deep_nn_target=self.config.deep_nn_min_windows,
                    model_fitted=DeviceKey(rec.modality, rec.device_id) in self._detectors,
                )
                for rec in self.archive.list_devices()
            )
            last = self._last_result
            return EngineStatusSnapshot(
                state=self.state_machine.state,
                engine_id=self.config.engine_id,
                sensitivity=self.config.sensitivity,
                cooldown_remaining_seconds=self.state_machine.cooldown_remaining_seconds,
                guest_remaining_seconds=self.state_machine.guest_remaining_seconds,
                last_score=None if last is None else last.score,
                last_modality=None if last is None else last.modality,
                last_device_id=None if last is None else last.device_id,
                devices=devices,
            )

    def set_sensitivity(self, preset: SensitivityPreset, pin: str | None = None) -> bool:
        """Update detection sensitivity; requires the owner's PIN while in armed states."""
        with self._lock:
            if self.state_machine.state in _ARMED_STATES:
                if pin is None or not self.verify_owner_pin(pin)[0]:
                    return False
            self.config.sensitivity = preset
            self._save_config_if_configured()
            return True

    def retrain_all(self, pin: str) -> bool:
        """Refit and persist detectors for all approved devices meeting minimum windows."""
        with self._lock:
            if not self.verify_owner_pin(pin)[0]:
                return False
            for rec in self.archive.list_devices():
                if not rec.approved:
                    continue
                key = DeviceKey(rec.modality, rec.device_id)
                if self.archive.count_windows(key) >= self.config.fast_ml_min_windows:
                    self._fit_device_detector(key)
            self._clear_transient_buffers()
            return True

    def wipe_all_data(self, pin: str) -> bool:
        """Wipe archived features, saved models, in-memory state, and disarm back to LEARNING."""
        with self._lock:
            if not self.verify_owner_pin(pin)[0]:
                return False
            self.archive.wipe()
            models_dir = self.config.data_dir / "models"
            if models_dir.exists():
                shutil.rmtree(models_dir)
            self._detectors.clear()
            self._approved_devices.clear()
            self.commit_buffer.discard_all()
            self._drain_and_drop_queue()
            self._clear_transient_buffers()
            self.config.live_lock_armed = False
            self.state_machine.reset_to_learning()
            self._save_config_if_configured()
            return True

    def submit_challenge_pin(self, pin: str) -> list[EngineAction]:
        """Verify and submit a PIN against an active CHALLENGE_POPUP."""
        with self._lock:
            valid = self._verify_owner_pin(pin)
            actions = self.state_machine.on_challenge_pin_attempt(valid=valid)
        return self._dispatch_actions(actions)

    def on_challenge_closed(self) -> list[EngineAction]:
        """Report that the user/outsider closed the active CHALLENGE_POPUP."""
        with self._lock:
            actions = self.state_machine.on_challenge_closed()
        return self._dispatch_actions(actions)

    def submit_new_device_pin(self, pin: str) -> list[EngineAction]:
        """Verify and submit a PIN against an active NEW_DEVICE_PROMPT."""
        with self._lock:
            valid = self._verify_owner_pin(pin)
            actions = self.state_machine.on_new_device_pin_attempt(valid=valid)
        return self._dispatch_actions(actions)

    def on_new_device_closed(self) -> list[EngineAction]:
        """Report that the user/outsider closed the active NEW_DEVICE_PROMPT."""
        with self._lock:
            actions = self.state_machine.on_new_device_closed()
        return self._dispatch_actions(actions)

    def pause_guest(
        self,
        pin: str,
        duration_seconds: float | None = None,
    ) -> list[EngineAction]:
        """Enter PIN-verified Guest/Pause mode for duration_seconds (or indefinitely if None)."""
        with self._lock:
            verified = self.verify_owner_pin(pin)[0]
            actions = self.state_machine.pause_guest(
                duration_seconds=duration_seconds,
                pin_verified=verified,
            )
        return self._dispatch_actions(actions)

    def resume_from_guest(self, pin: str) -> list[EngineAction]:
        """Exit Guest/Pause mode back to WATCHING after PIN verification."""
        with self._lock:
            verified = self.verify_owner_pin(pin)[0]
            actions = self.state_machine.resume_from_guest(pin_verified=verified)
        return self._dispatch_actions(actions)

    def set_dry_run(self, enabled: bool, pin: str | None = None) -> bool:
        """Toggle Dry-Run mode; disarming back to Dry-Run requires the owner's PIN."""
        with self._lock:
            prev_state = self.state_machine.state
            verified = (
                pin is not None and self.verify_owner_pin(pin)[0]
                if enabled and prev_state in _ARMED_STATES
                else False
            )
            changed = self.state_machine.set_dry_run(enabled, pin_verified=verified)
            if changed and self.state_machine.state != prev_state:
                self._clear_transient_buffers()
                self.config.live_lock_armed = (
                    self.state_machine.state == ProtectionState.WATCHING
                )
                self._save_config_if_configured()
            return changed
