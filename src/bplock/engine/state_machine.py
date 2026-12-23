"""Dynamic 3-zone protection state machine with wall-clock cooldown and anti-poisoning."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import math
import time

from bplock.config import AppConfig, PRESET_THRESHOLDS
from bplock.types import (
    DeviceClass,
    DeviceKey,
    DetectionResult,
    FeatureWindow,
    Modality,
    ProtectionState,
)

WARN_STREAK_REQUIRED = 2
DUAL_LOCK_STREAK_REQUIRED = 2
SINGLE_LOCK_STREAK_REQUIRED = 3
UNTRAINED_DEVICE_EVENT_THRESHOLD = 5
UNTRAINED_DEVICE_WINDOW_SECONDS = 3.0

_ARMED_STATES = frozenset(
    (
        ProtectionState.WATCHING,
        ProtectionState.CHALLENGE_POPUP,
        ProtectionState.NEW_DEVICE_PROMPT,
        ProtectionState.COOLDOWN,
        ProtectionState.PAUSED_GUEST,
    )
)


@dataclass(frozen=True)
class LockOS:
    """Request the orchestrator to trigger the native OS lock screen."""

    reason: str


@dataclass(frozen=True)
class ShowChallengePopup:
    """Open the borderline anomaly countdown PIN challenge dialog."""

    timeout_seconds: int
    max_attempts: int
    score: float
    modality: Modality
    device_id: str
    reason: str = "anomaly"


@dataclass(frozen=True)
class ShowNewDevicePrompt:
    """Open the one-time approval prompt for an untrained input device."""

    device_key: DeviceKey
    device_class: DeviceClass
    timeout_seconds: int
    max_attempts: int


@dataclass(frozen=True)
class EmitDryRunAlert:
    """Emit a non-blocking alert while in DRY_RUN_WATCHING instead of locking."""

    score: float
    zone: str
    modality: Modality
    device_id: str
    dual_modality: bool


@dataclass(frozen=True)
class StageSafeWindow:
    """Stage a low-anomaly window into the delayed anti-poisoning commit buffer."""

    window: FeatureWindow


@dataclass(frozen=True)
class DiscardStagedWindows:
    """Drop all unmatured windows from the delayed commit buffer."""

    reason: str


@dataclass(frozen=True)
class ApproveDevice:
    """Approve an input device for passive background feature collection."""

    device_key: DeviceKey
    device_class: DeviceClass


@dataclass(frozen=True)
class ClearInputBuffers:
    """Flush transient extractor buffers and rolling scoring context."""

    reason: str


@dataclass(frozen=True)
class NotifyLearningComplete:
    """Notify the user that initial learning finished and Dry-Run is active."""


@dataclass(frozen=True)
class LockFailureAlert:
    """Surface an OS lock failure without entering silent cooldown."""

    error: str


EngineAction = (
    LockOS
    | ShowChallengePopup
    | ShowNewDevicePrompt
    | EmitDryRunAlert
    | StageSafeWindow
    | DiscardStagedWindows
    | ApproveDevice
    | ClearInputBuffers
    | NotifyLearningComplete
    | LockFailureAlert
)


class ProtectionStateMachine:
    """Pure decision engine managing onboarding, 3-zone locking, cooldown, and guest mode."""

    def __init__(
        self,
        config: AppConfig,
        now_wall: Callable[[], float] = time.time,
    ) -> None:
        self.config = config
        self._now_wall = now_wall
        has_pin = bool(config.pin_hash and config.pin_hash.strip())
        self._state = ProtectionState.LEARNING if has_pin else ProtectionState.UNCONFIGURED
        self._warn_streak = 0
        self._lock_streak = 0
        self._grace_until: float | None = None
        self._challenge_deadline: float | None = None
        self._challenge_attempts = 0
        self._new_device_deadline: float | None = None
        self._new_device_attempts = 0
        self._pending_device: tuple[DeviceKey, DeviceClass] | None = None
        self._cooldown_until: float | None = None
        self._guest_until: float | None = None
        self._untrained_activity: dict[DeviceKey, deque[tuple[float, int]]] = {}

    @property
    def state(self) -> ProtectionState:
        """Current protection state."""
        return self._state

    @property
    def cooldown_remaining_seconds(self) -> float:
        """Remaining wall-clock cooldown time in seconds (0.0 when inactive)."""
        if self._state != ProtectionState.COOLDOWN or self._cooldown_until is None:
            return 0.0
        return max(0.0, self._cooldown_until - self._now_wall())

    @property
    def guest_remaining_seconds(self) -> float | None:
        """Remaining wall-clock time for timed guest mode, or None if indefinite/inactive."""
        if self._state != ProtectionState.PAUSED_GUEST or self._guest_until is None:
            return None
        return max(0.0, self._guest_until - self._now_wall())

    @property
    def challenge_attempts_remaining(self) -> int:
        """Remaining PIN attempts in an active challenge popup."""
        if self._state != ProtectionState.CHALLENGE_POPUP:
            return 0
        return max(0, self.config.max_pin_attempts - self._challenge_attempts)

    @property
    def new_device_attempts_remaining(self) -> int:
        """Remaining PIN attempts in an active new-device approval prompt."""
        if self._state != ProtectionState.NEW_DEVICE_PROMPT:
            return 0
        return max(0, self.config.max_pin_attempts - self._new_device_attempts)

    @property
    def pending_device(self) -> tuple[DeviceKey, DeviceClass] | None:
        """Pending untrained device awaiting approval, if any."""
        return self._pending_device

    def snapshot_streaks(self) -> tuple[int, int]:
        """Return current (warn_streak, lock_streak) for same-bucket dual-modality fusion."""
        return (self._warn_streak, self._lock_streak)

    def restore_streaks(self, snapshot: tuple[int, int]) -> None:
        """Restore previously captured (warn_streak, lock_streak) counters."""
        self._warn_streak, self._lock_streak = snapshot

    def _reset_transient_timers(self) -> None:
        self._warn_streak = 0
        self._lock_streak = 0
        self._grace_until = None
        self._challenge_deadline = None
        self._challenge_attempts = 0
        self._new_device_deadline = None
        self._new_device_attempts = 0
        self._pending_device = None
        self._cooldown_until = None
        self._guest_until = None
        self._untrained_activity.clear()

    def _clear_popup_state(self) -> None:
        self._challenge_deadline = None
        self._challenge_attempts = 0
        self._new_device_deadline = None
        self._new_device_attempts = 0
        self._pending_device = None

    def _trigger_lock(self, reason: str) -> list[EngineAction]:
        # Stay armed in WATCHING until on_lock_succeeded() confirms the OS lock succeeded.
        self._clear_popup_state()
        self._warn_streak = 0
        self._lock_streak = 0
        self._state = ProtectionState.WATCHING
        return [DiscardStagedWindows(reason=reason), LockOS(reason=reason)]

    def configure_pin(self, pin_hash: str) -> None:
        """Store a non-empty hashed PIN and advance UNCONFIGURED into LEARNING."""
        if not isinstance(pin_hash, str) or not pin_hash.strip():
            raise ValueError("pin_hash must be a non-empty string")
        self.config.pin_hash = pin_hash
        if self._state == ProtectionState.UNCONFIGURED:
            self._state = ProtectionState.LEARNING

    def on_learning_ready(self) -> list[EngineAction]:
        """Transition from LEARNING into DRY_RUN_WATCHING after primary models are fit."""
        if self._state != ProtectionState.LEARNING:
            return []
        self._reset_transient_timers()
        self._state = ProtectionState.DRY_RUN_WATCHING
        return [NotifyLearningComplete()]

    def restore_ready_state(self, live_lock_armed: bool) -> None:
        """Restore WATCHING or DRY_RUN_WATCHING after persisted models load on startup."""
        if self._state != ProtectionState.LEARNING:
            return
        self._reset_transient_timers()
        self._state = (
            ProtectionState.WATCHING
            if live_lock_armed
            else ProtectionState.DRY_RUN_WATCHING
        )

    def reset_to_learning(self) -> None:
        """Reset protection state back to LEARNING (or UNCONFIGURED if no PIN is set)."""
        self._reset_transient_timers()
        has_pin = bool(self.config.pin_hash and self.config.pin_hash.strip())
        self._state = ProtectionState.LEARNING if has_pin else ProtectionState.UNCONFIGURED

    def enable_live_lock(self) -> bool:
        """Arm live locking from DRY_RUN_WATCHING into WATCHING."""
        if self._state != ProtectionState.DRY_RUN_WATCHING:
            return False
        self._reset_transient_timers()
        self._state = ProtectionState.WATCHING
        return True

    def set_dry_run(self, enabled: bool, *, pin_verified: bool = False) -> bool:
        """Toggle Dry-Run mode; disarming once armed strictly requires a verified PIN."""
        if enabled:
            if self._state == ProtectionState.DRY_RUN_WATCHING:
                return True
            if self._state not in _ARMED_STATES or not pin_verified:
                return False
            self._reset_transient_timers()
            self._state = ProtectionState.DRY_RUN_WATCHING
            return True

        if self._state == ProtectionState.WATCHING:
            return True
        return self.enable_live_lock()

    def on_window_scored(
        self,
        result: DetectionResult,
        window: FeatureWindow,
        *,
        dual_modality: bool = False,
    ) -> list[EngineAction]:
        """Evaluate a calibrated anomaly score against the dynamic 3-zone thresholds."""
        if self._state not in (ProtectionState.DRY_RUN_WATCHING, ProtectionState.WATCHING):
            return []

        thresholds = PRESET_THRESHOLDS[self.config.sensitivity]
        score = result.score
        required_lock = (
            DUAL_LOCK_STREAK_REQUIRED if dual_modality else SINGLE_LOCK_STREAK_REQUIRED
        )

        if self._state == ProtectionState.DRY_RUN_WATCHING:
            if score < thresholds.t_warn:
                self._warn_streak = 0
                self._lock_streak = 0
                return [StageSafeWindow(window)] if score < thresholds.t_safe else []
            if score < thresholds.t_lock:
                self._lock_streak = 0
                self._warn_streak += 1
                if self._warn_streak >= WARN_STREAK_REQUIRED:
                    return [
                        EmitDryRunAlert(
                            score=score,
                            zone="warn",
                            modality=result.modality,
                            device_id=result.device_id,
                            dual_modality=dual_modality,
                        )
                    ]
                return []
            self._lock_streak += 1
            self._warn_streak += 1
            if self._lock_streak >= required_lock:
                return [
                    EmitDryRunAlert(
                        score=score,
                        zone="lock",
                        modality=result.modality,
                        device_id=result.device_id,
                        dual_modality=dual_modality,
                    )
                ]
            return []

        # ProtectionState.WATCHING
        now = self._now_wall()
        if self._grace_until is not None:
            if now < self._grace_until:
                self._warn_streak = 0
                self._lock_streak = 0
                return [StageSafeWindow(window)] if score < thresholds.t_safe else []
            self._grace_until = None

        if score < thresholds.t_warn:
            self._warn_streak = 0
            self._lock_streak = 0
            return [StageSafeWindow(window)] if score < thresholds.t_safe else []

        if score < thresholds.t_lock:
            self._lock_streak = 0
            self._warn_streak += 1
            if self._warn_streak >= WARN_STREAK_REQUIRED:
                self._warn_streak = 0
                self._lock_streak = 0
                self._challenge_attempts = 0
                self._challenge_deadline = now + float(self.config.challenge_timeout_seconds)
                self._state = ProtectionState.CHALLENGE_POPUP
                return [
                    DiscardStagedWindows(reason="challenge_popup"),
                    ShowChallengePopup(
                        timeout_seconds=self.config.challenge_timeout_seconds,
                        max_attempts=self.config.max_pin_attempts,
                        score=score,
                        modality=result.modality,
                        device_id=result.device_id,
                    ),
                ]
            return []

        # score >= thresholds.t_lock
        self._lock_streak += 1
        self._warn_streak += 1
        if self._lock_streak >= required_lock:
            return self._trigger_lock("instant_lock")
        return []

    def on_challenge_pin_attempt(self, valid: bool) -> list[EngineAction]:
        """Handle a PIN attempt during CHALLENGE_POPUP."""
        if self._state != ProtectionState.CHALLENGE_POPUP:
            return []

        if valid:
            self._clear_popup_state()
            self._warn_streak = 0
            self._lock_streak = 0
            self._grace_until = self._now_wall() + float(self.config.grace_reset_seconds)
            self._state = ProtectionState.WATCHING
            return [ClearInputBuffers(reason="challenge_passed")]

        self._challenge_attempts += 1
        if self._challenge_attempts >= self.config.max_pin_attempts:
            return self._trigger_lock("challenge_max_attempts")
        return []

    def on_challenge_closed(self) -> list[EngineAction]:
        """Force-closing an active challenge popup triggers an immediate OS lock."""
        if self._state != ProtectionState.CHALLENGE_POPUP:
            return []
        return self._trigger_lock("challenge_closed")

    def on_untrained_device_activity(
        self,
        key: DeviceKey,
        device_class: DeviceClass,
        event_count: int = 1,
    ) -> list[EngineAction]:
        """Track untrained device events with a 3s sliding window to ignore stray touches."""
        if event_count <= 0:
            return []

        if self._state in (ProtectionState.LEARNING, ProtectionState.DRY_RUN_WATCHING):
            return [ApproveDevice(device_key=key, device_class=device_class)]

        if self._state != ProtectionState.WATCHING:
            return []

        now = self._now_wall()
        cutoff = now - UNTRAINED_DEVICE_WINDOW_SECONDS
        entries = self._untrained_activity.setdefault(key, deque())
        while entries and entries[0][0] < cutoff:
            entries.popleft()
        entries.append((now, int(event_count)))

        total_events = sum(count for _, count in entries)
        if total_events < UNTRAINED_DEVICE_EVENT_THRESHOLD:
            return []

        self._untrained_activity.pop(key, None)
        self._warn_streak = 0
        self._lock_streak = 0
        self._pending_device = (key, device_class)
        self._new_device_attempts = 0
        self._new_device_deadline = now + float(self.config.new_device_timeout_seconds)
        self._state = ProtectionState.NEW_DEVICE_PROMPT
        return [
            DiscardStagedWindows(reason="new_device_prompt"),
            ShowNewDevicePrompt(
                device_key=key,
                device_class=device_class,
                timeout_seconds=self.config.new_device_timeout_seconds,
                max_attempts=self.config.max_pin_attempts,
            ),
        ]

    def on_new_device_pin_attempt(self, valid: bool) -> list[EngineAction]:
        """Handle a PIN attempt during NEW_DEVICE_PROMPT."""
        if self._state != ProtectionState.NEW_DEVICE_PROMPT:
            return []

        if valid:
            pending = self._pending_device
            self._clear_popup_state()
            self._warn_streak = 0
            self._lock_streak = 0
            self._state = ProtectionState.WATCHING
            if pending is not None:
                return [ApproveDevice(device_key=pending[0], device_class=pending[1])]
            return []

        self._new_device_attempts += 1
        if self._new_device_attempts >= self.config.max_pin_attempts:
            return self._trigger_lock("new_device_max_attempts")
        return []

    def on_new_device_closed(self) -> list[EngineAction]:
        """Force-closing an active new-device prompt triggers an immediate OS lock."""
        if self._state != ProtectionState.NEW_DEVICE_PROMPT:
            return []
        return self._trigger_lock("new_device_closed")

    def on_lock_succeeded(self) -> list[EngineAction]:
        """Enter wall-clock COOLDOWN after the OS locker reports success."""
        if self._state not in _ARMED_STATES:
            return []
        self._reset_transient_timers()
        self._cooldown_until = self._now_wall() + float(self.config.cooldown_seconds)
        self._state = ProtectionState.COOLDOWN
        return [
            DiscardStagedWindows(reason="lock_cooldown"),
            ClearInputBuffers(reason="lock_cooldown"),
        ]

    def on_lock_failed(self, error: str) -> list[EngineAction]:
        """Keep armed state and emit an alert when OS locking fails (never enter COOLDOWN)."""
        if self._state in (ProtectionState.CHALLENGE_POPUP, ProtectionState.NEW_DEVICE_PROMPT):
            self._clear_popup_state()
            self._warn_streak = 0
            self._lock_streak = 0
            self._state = ProtectionState.WATCHING
        return [LockFailureAlert(error=error)]

    def pause_guest(
        self,
        duration_seconds: float | None = None,
        *,
        pin_verified: bool = False,
    ) -> list[EngineAction]:
        """Enter PIN-gated PAUSED_GUEST mode, optionally auto-resuming after duration_seconds."""
        if duration_seconds is not None and (
            not math.isfinite(duration_seconds) or duration_seconds <= 0.0
        ):
            raise ValueError("duration_seconds must be a finite positive number or None")
        if not pin_verified or self._state not in (
            ProtectionState.WATCHING,
            ProtectionState.COOLDOWN,
            ProtectionState.PAUSED_GUEST,
        ):
            return []

        self._reset_transient_timers()
        if duration_seconds is not None:
            self._guest_until = self._now_wall() + float(duration_seconds)
        self._state = ProtectionState.PAUSED_GUEST
        return [
            DiscardStagedWindows(reason="paused_guest"),
            ClearInputBuffers(reason="paused_guest"),
        ]

    def resume_from_guest(self, *, pin_verified: bool = False) -> list[EngineAction]:
        """Exit PAUSED_GUEST back to WATCHING after PIN verification."""
        if self._state != ProtectionState.PAUSED_GUEST or not pin_verified:
            return []
        self._reset_transient_timers()
        self._state = ProtectionState.WATCHING
        return [ClearInputBuffers(reason="resume_from_guest")]

    def tick(self) -> list[EngineAction]:
        """Advance wall-clock deadlines for popups, 10-minute cooldown, and timed guest mode."""
        now = self._now_wall()

        if self._state == ProtectionState.CHALLENGE_POPUP:
            if self._challenge_deadline is not None and now >= self._challenge_deadline:
                return self._trigger_lock("challenge_timeout")
            return []

        if self._state == ProtectionState.NEW_DEVICE_PROMPT:
            if self._new_device_deadline is not None and now >= self._new_device_deadline:
                return self._trigger_lock("new_device_timeout")
            return []

        if self._state == ProtectionState.COOLDOWN:
            if self._cooldown_until is not None and now >= self._cooldown_until:
                self._reset_transient_timers()
                self._state = ProtectionState.WATCHING
                return [ClearInputBuffers(reason="cooldown_expired")]
            return []

        if self._state == ProtectionState.PAUSED_GUEST:
            if self._guest_until is not None and now >= self._guest_until:
                self._reset_transient_timers()
                self._state = ProtectionState.WATCHING
                return [ClearInputBuffers(reason="guest_expired")]
            return []

        return []
