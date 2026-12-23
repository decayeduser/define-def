"""Offline owner-vs-outsider evaluation harness for behavioral lock calibration."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import statistics

from bplock.config import AppConfig, PRESET_THRESHOLDS
from bplock.engine.state_machine import LockOS, ProtectionStateMachine, ShowChallengePopup
from bplock.ml import BehaviorDetector
from bplock.types import FeatureWindow, SensitivityPreset

BALANCED_MAX_FALSE_INSTANT_LOCKS = 0
BALANCED_MAX_FALSE_POPUPS_PER_8H = 1.0
BALANCED_MIN_OUTSIDER_CATCH_RATE = 0.80
BALANCED_MAX_MEDIAN_DETECTION_SECONDS = 90.0


@dataclass(frozen=True)
class SessionDataset:
    """Chronological owner train/val/test splits paired with outsider sessions."""

    owner_train: Sequence[FeatureWindow]
    owner_val: Sequence[FeatureWindow]
    owner_test_sessions: Sequence[Sequence[FeatureWindow]]
    outsider_sessions: Sequence[Sequence[FeatureWindow]]


@dataclass(frozen=True)
class EvaluationReport:
    """Quantitative calibration report evaluated against the Balanced targets."""

    false_instant_locks: int
    false_popups_per_8h: float
    outsider_catch_rate: float
    median_detection_seconds: float
    passes_balanced_targets: bool
    recommended_fallback: str | None
    false_popups: int = 0
    owner_active_hours: float = 0.0
    owner_sessions_evaluated: int = 0
    outsider_sessions_evaluated: int = 0
    outsider_sessions_caught: int = 0
    preset: SensitivityPreset = SensitivityPreset.BALANCED


class _ManualClock:
    """Deterministic wall-clock stub advanced per replayed feature window."""

    def __init__(self, initial: float = 0.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _new_armed_state_machine(
    preset: SensitivityPreset,
    window_seconds: float,
    clock: _ManualClock,
) -> ProtectionStateMachine:
    config = AppConfig(
        sensitivity=preset,
        window_seconds=window_seconds,
        pin_hash="offline_eval_pin_hash",
    )
    sm = ProtectionStateMachine(config, now_wall=clock)
    sm.on_learning_ready()
    sm.enable_live_lock()
    return sm


def _replay_owner_session(
    detector: BehaviorDetector,
    session: Sequence[FeatureWindow],
    preset: SensitivityPreset,
    window_seconds: float,
) -> tuple[int, int]:
    clock = _ManualClock()
    sm = _new_armed_state_machine(preset, window_seconds, clock)
    false_instant_locks = 0
    false_popups = 0

    for window in session:
        clock.advance(window_seconds)
        sm.tick()
        result = detector.score(window)
        actions = sm.on_window_scored(result, window)

        if any(isinstance(action, LockOS) for action in actions):
            false_instant_locks += 1
            sm.on_lock_succeeded()
        if any(isinstance(action, ShowChallengePopup) for action in actions):
            false_popups += 1
            # Simulate the owner canceling a false popup with a valid PIN so replay continues.
            sm.on_challenge_pin_attempt(valid=True)

    return false_instant_locks, false_popups


def _replay_outsider_session(
    detector: BehaviorDetector,
    session: Sequence[FeatureWindow],
    preset: SensitivityPreset,
    window_seconds: float,
) -> float | None:
    clock = _ManualClock()
    sm = _new_armed_state_machine(preset, window_seconds, clock)

    for step_idx, window in enumerate(session, start=1):
        clock.advance(window_seconds)
        sm.tick()
        result = detector.score(window)
        actions = sm.on_window_scored(result, window)

        if any(isinstance(action, (ShowChallengePopup, LockOS)) for action in actions):
            return step_idx * window_seconds

    return None


def split_sessions_by_gap(
    windows: Sequence[FeatureWindow],
    *,
    max_bucket_gap: int = 2,
) -> list[list[FeatureWindow]]:
    """Split chronological feature windows into sessions at timestamp bucket resets or gaps."""
    if max_bucket_gap < 1:
        raise ValueError("max_bucket_gap must be >= 1")
    if not windows:
        return []

    sessions: list[list[FeatureWindow]] = [[windows[0]]]
    for window in windows[1:]:
        prev_bucket = sessions[-1][-1].timestamp_bucket
        if window.timestamp_bucket <= prev_bucket or (
            window.timestamp_bucket - prev_bucket
        ) > max_bucket_gap:
            sessions.append([window])
        else:
            sessions[-1].append(window)
    return sessions


def evaluate_sessions(
    detector_factory: Callable[[], BehaviorDetector],
    dataset: SessionDataset,
    preset: SensitivityPreset = SensitivityPreset.BALANCED,
    window_seconds: float = 15.0,
) -> EvaluationReport:
    """Fit a fresh detector and replay owner/outsider sessions through ProtectionStateMachine."""
    if not math.isfinite(window_seconds) or window_seconds <= 0.0:
        raise ValueError("window_seconds must be a finite positive float")
    if preset not in PRESET_THRESHOLDS:
        raise ValueError(f"Unsupported sensitivity preset: {preset!r}")

    detector = detector_factory()
    detector.fit(dataset.owner_train, dataset.owner_val)

    false_instant_locks = 0
    false_popups = 0
    total_owner_windows = 0

    for session in dataset.owner_test_sessions:
        total_owner_windows += len(session)
        locks, popups = _replay_owner_session(detector, session, preset, window_seconds)
        false_instant_locks += locks
        false_popups += popups

    owner_active_hours = (total_owner_windows * window_seconds) / 3600.0
    if owner_active_hours > 0.0:
        false_popups_per_8h = false_popups * (8.0 / owner_active_hours)
    elif false_popups == 0:
        false_popups_per_8h = 0.0
    else:
        false_popups_per_8h = float("inf")

    detection_latencies: list[float] = []
    for session in dataset.outsider_sessions:
        latency = _replay_outsider_session(detector, session, preset, window_seconds)
        if latency is not None:
            detection_latencies.append(latency)

    total_outsider_sessions = len(dataset.outsider_sessions)
    outsider_sessions_caught = len(detection_latencies)
    if total_outsider_sessions > 0:
        outsider_catch_rate = outsider_sessions_caught / total_outsider_sessions
    else:
        outsider_catch_rate = 0.0

    median_detection_seconds = (
        float(statistics.median(detection_latencies))
        if detection_latencies
        else float("inf")
    )

    passes_balanced_targets = (
        false_instant_locks == BALANCED_MAX_FALSE_INSTANT_LOCKS
        and false_popups_per_8h <= BALANCED_MAX_FALSE_POPUPS_PER_8H
        and outsider_catch_rate >= BALANCED_MIN_OUTSIDER_CATCH_RATE
        and median_detection_seconds <= BALANCED_MAX_MEDIAN_DETECTION_SECONDS
    )

    lock_failed = false_instant_locks > BALANCED_MAX_FALSE_INSTANT_LOCKS
    popup_failed = false_popups_per_8h > BALANCED_MAX_FALSE_POPUPS_PER_8H
    if lock_failed and popup_failed:
        recommended_fallback: str | None = "challenge_only_warmup"
    elif lock_failed or popup_failed:
        recommended_fallback = "widen_instant_lock_window"
    else:
        recommended_fallback = None

    return EvaluationReport(
        false_instant_locks=false_instant_locks,
        false_popups_per_8h=false_popups_per_8h,
        outsider_catch_rate=outsider_catch_rate,
        median_detection_seconds=median_detection_seconds,
        passes_balanced_targets=passes_balanced_targets,
        recommended_fallback=recommended_fallback,
        false_popups=false_popups,
        owner_active_hours=owner_active_hours,
        owner_sessions_evaluated=len(dataset.owner_test_sessions),
        outsider_sessions_evaluated=total_outsider_sessions,
        outsider_sessions_caught=outsider_sessions_caught,
        preset=preset,
    )
