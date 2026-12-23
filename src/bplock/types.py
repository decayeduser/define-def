"""Core domain enums and immutable data structures for bplock."""

from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple


class Modality(StrEnum):
    """Input modality category."""

    KEYBOARD = "keyboard"
    POINTER = "pointer"


class DeviceClass(StrEnum):
    """Coarse physical input device category."""

    KEYBOARD = "keyboard"
    MOUSE = "mouse"
    TOUCHPAD = "touchpad"
    UNKNOWN = "unknown"


class KeyClass(StrEnum):
    """Coarse anonymous key classification for transient in-memory features only."""

    MODIFIER = "modifier"
    NAVIGATION = "navigation"
    CHARACTER = "character"


class EventKind(StrEnum):
    """Normalized timing-only input event kind."""

    KEY_DOWN = "key_down"
    KEY_UP = "key_up"
    POINTER_MOVE = "pointer_move"
    BUTTON_DOWN = "button_down"
    BUTTON_UP = "button_up"
    SCROLL = "scroll"


class ProtectionState(StrEnum):
    """States of the behavioral lock protection loop."""

    UNCONFIGURED = "unconfigured"
    LEARNING = "learning"
    DRY_RUN_WATCHING = "dry_run_watching"
    WATCHING = "watching"
    CHALLENGE_POPUP = "challenge_popup"
    NEW_DEVICE_PROMPT = "new_device_prompt"
    COOLDOWN = "cooldown"
    PAUSED_GUEST = "paused_guest"


class SensitivityPreset(StrEnum):
    """User-selectable detection sensitivity presets."""

    RELAXED = "relaxed"
    BALANCED = "balanced"
    STRICT = "strict"


class DeviceKey(NamedTuple):
    """Composite identifier partitioning models and buffers by modality and device."""

    modality: Modality
    device_id: str


@dataclass(frozen=True)
class RawInputEvent:
    """Transient timing-only input event; never carries characters, key names, or titles."""

    timestamp: float
    modality: Modality
    device_id: str
    device_class: DeviceClass
    kind: EventKind
    ephemeral_key_token: int | None = None
    key_class: KeyClass | None = None
    dx: float = 0.0
    dy: float = 0.0
    button: int = 0
    scroll_delta: float = 0.0


@dataclass(frozen=True)
class FeatureWindow:
    """Aggregated numeric timing feature vector for a single device window."""

    timestamp_bucket: int
    modality: Modality
    device_id: str
    device_class: DeviceClass
    event_count: int
    features: tuple[float, ...]


@dataclass(frozen=True)
class DetectionResult:
    """Calibrated and raw anomaly score produced by a BehaviorDetector."""

    score: float
    raw_score: float
    modality: Modality
    device_id: str


@dataclass(frozen=True)
class SensitivityThresholds:
    """Calibrated score thresholds controlling safe-commit, challenge, and lock zones."""

    t_safe: float
    t_warn: float
    t_lock: float


@dataclass(frozen=True)
class DeviceProgress:
    """Per-device enrollment progress and detector fit status."""

    device_key: DeviceKey
    device_class: DeviceClass
    approved: bool
    window_count: int
    fast_ml_target: int
    deep_nn_target: int
    model_fitted: bool


@dataclass(frozen=True)
class EngineStatusSnapshot:
    """Immutable point-in-time status snapshot for desktop UI display."""

    state: ProtectionState
    engine_id: str
    sensitivity: SensitivityPreset
    cooldown_remaining_seconds: float
    guest_remaining_seconds: float | None
    last_score: float | None
    last_modality: Modality | None
    last_device_id: str | None
    devices: tuple[DeviceProgress, ...]
