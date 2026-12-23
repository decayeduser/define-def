"""Per-device timing-only window aggregator and feature extractor."""

from collections.abc import Callable
from dataclasses import dataclass, field
import math

import numpy as np

from bplock.types import (
    DeviceClass,
    DeviceKey,
    EventKind,
    FeatureWindow,
    KeyClass,
    Modality,
    RawInputEvent,
)

KEYBOARD_FEATURE_NAMES: tuple[str, ...] = (
    "hold_median",
    "hold_iqr",
    "hold_std",
    "dd_flight_median",
    "dd_flight_iqr",
    "ud_flight_median",
    "ud_flight_iqr",
    "burst_rate",
    "pause_ratio",
    "rollover_ratio",
    "modifier_ratio",
    "nav_ratio",
)

POINTER_FEATURE_NAMES: tuple[str, ...] = (
    "speed_p50",
    "speed_p90",
    "accel_p50",
    "accel_p90",
    "jerk_p90",
    "straightness_ratio",
    "micro_pause_ratio",
    "click_hold_median",
    "click_hold_iqr",
    "dbl_click_median",
    "scroll_rate",
    "move_event_rate",
)

_KEYBOARD_KINDS = frozenset((EventKind.KEY_DOWN, EventKind.KEY_UP))
_POINTER_KINDS = frozenset(
    (EventKind.POINTER_MOVE, EventKind.BUTTON_DOWN, EventKind.BUTTON_UP, EventKind.SCROLL)
)
_KEYBOARD_PAUSE_SECONDS = 0.5
_POINTER_MICRO_PAUSE_SECONDS = 0.15
_DOUBLE_CLICK_MAX_SECONDS = 0.6


def _finite(value: float) -> float:
    return value if math.isfinite(value) else 0.0


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    return _finite(float(np.median(values)))


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return _finite(float(np.percentile(values, q)))


def _iqr(values: list[float]) -> float:
    if not values:
        return 0.0
    q75, q25 = np.percentile(values, [75.0, 25.0])
    return _finite(float(q75 - q25))


def _std(values: list[float]) -> float:
    if not values:
        return 0.0
    return _finite(float(np.std(values)))


@dataclass
class _KeyboardBuffer:
    """Transient per-device keyboard timing state for a single window."""

    device_id: str
    device_class: DeviceClass
    window_start: float
    last_event_ts: float | None = None
    last_down_ts: float | None = None
    last_up_ts: float | None = None
    active_duration: float = 0.0
    event_count: int = 0
    key_down_count: int = 0
    pause_count: int = 0
    rollover_count: int = 0
    modifier_count: int = 0
    nav_count: int = 0
    held_keys: dict[int, float] = field(default_factory=dict)
    hold_times: list[float] = field(default_factory=list)
    dd_flights: list[float] = field(default_factory=list)
    ud_flights: list[float] = field(default_factory=list)

    def _update_device_class(self, device_class: DeviceClass) -> None:
        if self.device_class == DeviceClass.UNKNOWN and device_class != DeviceClass.UNKNOWN:
            self.device_class = device_class

    def _advance_active_duration(self, timestamp: float, gap_cap: float) -> None:
        if self.last_event_ts is not None:
            dt = timestamp - self.last_event_ts
            if 0.0 < dt <= gap_cap:
                self.active_duration += dt
            if timestamp > self.last_event_ts:
                self.last_event_ts = timestamp
        else:
            self.last_event_ts = timestamp

    def add(self, event: RawInputEvent, gap_cap: float) -> None:
        if event.kind not in (EventKind.KEY_DOWN, EventKind.KEY_UP):
            return

        t = event.timestamp
        token = event.ephemeral_key_token
        self._update_device_class(event.device_class)

        if event.kind == EventKind.KEY_DOWN:
            # Review Focus #1: ignore OS auto-repeat KEY_DOWN while key token is held.
            if token is not None and token in self.held_keys:
                return

            if self.held_keys:
                self.rollover_count += 1

            if self.last_down_ts is not None:
                dt_dd = t - self.last_down_ts
                if 0.0 < dt_dd <= gap_cap:
                    self.dd_flights.append(dt_dd)
                    if dt_dd >= _KEYBOARD_PAUSE_SECONDS:
                        self.pause_count += 1
            if self.last_down_ts is None or t > self.last_down_ts:
                self.last_down_ts = t

            if self.last_up_ts is not None:
                dt_ud = t - self.last_up_ts
                if 0.0 < dt_ud <= gap_cap:
                    self.ud_flights.append(dt_ud)

            if token is not None:
                self.held_keys[token] = t

            self.key_down_count += 1
            if event.key_class == KeyClass.MODIFIER:
                self.modifier_count += 1
            elif event.key_class == KeyClass.NAVIGATION:
                self.nav_count += 1

            self.event_count += 1
            self._advance_active_duration(t, gap_cap)
            return

        # EventKind.KEY_UP
        if token is not None:
            down_ts = self.held_keys.pop(token, None)
            if down_ts is not None:
                hold = t - down_ts
                if 0.0 < hold <= gap_cap:
                    self.hold_times.append(hold)

        if self.last_up_ts is None or t > self.last_up_ts:
            self.last_up_ts = t

        self.event_count += 1
        self._advance_active_duration(t, gap_cap)

    def to_window(
        self,
        window_seconds: float,
        min_events: int,
        to_wall_time: Callable[[float], float] | None = None,
    ) -> FeatureWindow | None:
        if self.event_count < min_events:
            return None

        burst_rate = self.key_down_count / self.active_duration if self.active_duration > 0.0 else 0.0
        pause_ratio = self.pause_count / len(self.dd_flights) if self.dd_flights else 0.0
        rollover_ratio = self.rollover_count / self.key_down_count if self.key_down_count > 0 else 0.0
        modifier_ratio = self.modifier_count / self.key_down_count if self.key_down_count > 0 else 0.0
        nav_ratio = self.nav_count / self.key_down_count if self.key_down_count > 0 else 0.0

        features = (
            _median(self.hold_times),
            _iqr(self.hold_times),
            _std(self.hold_times),
            _median(self.dd_flights),
            _iqr(self.dd_flights),
            _median(self.ud_flights),
            _iqr(self.ud_flights),
            _finite(burst_rate),
            _finite(pause_ratio),
            _finite(rollover_ratio),
            _finite(modifier_ratio),
            _finite(nav_ratio),
        )
        bucket_ts = (
            to_wall_time(self.window_start) if to_wall_time is not None else self.window_start
        )
        return FeatureWindow(
            timestamp_bucket=int(math.floor(bucket_ts / window_seconds)),
            modality=Modality.KEYBOARD,
            device_id=self.device_id,
            device_class=self.device_class,
            event_count=self.event_count,
            features=features,
        )


@dataclass
class _PointerBuffer:
    """Transient per-device pointer kinematic and click timing state for a single window."""

    device_id: str
    device_class: DeviceClass
    window_start: float
    last_event_ts: float | None = None
    last_move_ts: float | None = None
    prev_speed: float | None = None
    prev_signed_accel: float | None = None
    active_duration: float = 0.0
    move_active_duration: float = 0.0
    event_count: int = 0
    move_dt_count: int = 0
    micro_pause_count: int = 0
    scroll_count: int = 0
    seg_dx: float = 0.0
    seg_dy: float = 0.0
    seg_path: float = 0.0
    total_net_disp: float = 0.0
    total_path: float = 0.0
    held_buttons: dict[int, float] = field(default_factory=dict)
    last_click_down_ts: dict[int, float] = field(default_factory=dict)
    speeds: list[float] = field(default_factory=list)
    accels: list[float] = field(default_factory=list)
    jerks: list[float] = field(default_factory=list)
    click_holds: list[float] = field(default_factory=list)
    dbl_click_gaps: list[float] = field(default_factory=list)

    def _update_device_class(self, device_class: DeviceClass) -> None:
        if self.device_class == DeviceClass.UNKNOWN and device_class != DeviceClass.UNKNOWN:
            self.device_class = device_class

    def _advance_active_duration(self, timestamp: float, gap_cap: float) -> None:
        if self.last_event_ts is not None:
            dt = timestamp - self.last_event_ts
            if 0.0 < dt <= gap_cap:
                self.active_duration += dt
            if timestamp > self.last_event_ts:
                self.last_event_ts = timestamp
        else:
            self.last_event_ts = timestamp

    def _close_segment(self) -> None:
        if self.seg_path > 0.0:
            self.total_net_disp += math.hypot(self.seg_dx, self.seg_dy)
            self.total_path += self.seg_path
        self.seg_dx = 0.0
        self.seg_dy = 0.0
        self.seg_path = 0.0

    def add(self, event: RawInputEvent, gap_cap: float) -> None:
        t = event.timestamp
        if event.kind == EventKind.POINTER_MOVE:
            if not (math.isfinite(event.dx) and math.isfinite(event.dy)):
                return
            self._update_device_class(event.device_class)
            dist = math.hypot(event.dx, event.dy)

            if self.last_move_ts is None:
                self.last_move_ts = t
                self.prev_speed = None
                self.prev_signed_accel = None
            else:
                dt = t - self.last_move_ts
                if dt <= 0.0:
                    # Drop zero/backward gaps from kinematic chain without rewinding timestamp.
                    self.prev_speed = None
                    self.prev_signed_accel = None
                elif dt > gap_cap:
                    # Review Focus #2: exclude pauses/sleep gaps and reset kinematic derivatives.
                    self._close_segment()
                    self.prev_speed = None
                    self.prev_signed_accel = None
                    self.last_move_ts = t
                else:
                    speed = dist / dt
                    if math.isfinite(speed):
                        self.speeds.append(speed)
                        self.move_dt_count += 1
                        self.move_active_duration += dt
                        if dt >= _POINTER_MICRO_PAUSE_SECONDS:
                            self.micro_pause_count += 1
                        self.seg_dx += event.dx
                        self.seg_dy += event.dy
                        self.seg_path += dist

                        if self.prev_speed is not None:
                            signed_accel = (speed - self.prev_speed) / dt
                            if math.isfinite(signed_accel):
                                self.accels.append(abs(signed_accel))
                                if self.prev_signed_accel is not None:
                                    jerk = abs(signed_accel - self.prev_signed_accel) / dt
                                    if math.isfinite(jerk):
                                        self.jerks.append(jerk)
                                self.prev_signed_accel = signed_accel
                            else:
                                self.prev_signed_accel = None
                        else:
                            self.prev_signed_accel = None
                        self.prev_speed = speed
                    else:
                        self.prev_speed = None
                        self.prev_signed_accel = None
                    self.last_move_ts = t

            self.event_count += 1
            self._advance_active_duration(t, gap_cap)
            return

        if event.kind == EventKind.BUTTON_DOWN:
            self._update_device_class(event.device_class)
            if event.button in self.held_buttons:
                return
            prev_down = self.last_click_down_ts.get(event.button)
            dbl_cap = min(_DOUBLE_CLICK_MAX_SECONDS, gap_cap)
            if prev_down is not None:
                dt_click = t - prev_down
                if 0.0 < dt_click <= dbl_cap:
                    self.dbl_click_gaps.append(dt_click)
            if prev_down is None or t > prev_down:
                self.last_click_down_ts[event.button] = t
            self.held_buttons[event.button] = t
            self.event_count += 1
            self._advance_active_duration(t, gap_cap)
            return

        if event.kind == EventKind.BUTTON_UP:
            self._update_device_class(event.device_class)
            down_ts = self.held_buttons.pop(event.button, None)
            if down_ts is not None:
                hold = t - down_ts
                if 0.0 < hold <= gap_cap:
                    self.click_holds.append(hold)
            self.event_count += 1
            self._advance_active_duration(t, gap_cap)
            return

        if event.kind == EventKind.SCROLL:
            if not math.isfinite(event.scroll_delta):
                return
            self._update_device_class(event.device_class)
            self.scroll_count += 1
            self.event_count += 1
            self._advance_active_duration(t, gap_cap)

    def to_window(
        self,
        window_seconds: float,
        min_events: int,
        to_wall_time: Callable[[float], float] | None = None,
    ) -> FeatureWindow | None:
        if self.event_count < min_events:
            return None

        self._close_segment()
        if self.total_path > 0.0:
            straightness_ratio = min(1.0, max(0.0, self.total_net_disp / self.total_path))
        else:
            straightness_ratio = 0.0
        micro_pause_ratio = (
            self.micro_pause_count / self.move_dt_count if self.move_dt_count > 0 else 0.0
        )
        scroll_rate = self.scroll_count / self.active_duration if self.active_duration > 0.0 else 0.0
        move_event_rate = (
            self.move_dt_count / self.move_active_duration
            if self.move_active_duration > 0.0
            else 0.0
        )

        features = (
            _percentile(self.speeds, 50.0),
            _percentile(self.speeds, 90.0),
            _percentile(self.accels, 50.0),
            _percentile(self.accels, 90.0),
            _percentile(self.jerks, 90.0),
            _finite(straightness_ratio),
            _finite(micro_pause_ratio),
            _median(self.click_holds),
            _iqr(self.click_holds),
            _median(self.dbl_click_gaps),
            _finite(scroll_rate),
            _finite(move_event_rate),
        )
        bucket_ts = (
            to_wall_time(self.window_start) if to_wall_time is not None else self.window_start
        )
        return FeatureWindow(
            timestamp_bucket=int(math.floor(bucket_ts / window_seconds)),
            modality=Modality.POINTER,
            device_id=self.device_id,
            device_class=self.device_class,
            event_count=self.event_count,
            features=features,
        )


class FeatureExtractor:
    """Aggregates raw timing events into per-device finite FeatureWindow vectors."""

    def __init__(
        self,
        window_seconds: float = 15.0,
        idle_gap_cap_seconds: float = 5.0,
        min_keyboard_events: int = 12,
        min_pointer_events: int = 25,
        to_wall_time: Callable[[float], float] | None = None,
    ) -> None:
        if not math.isfinite(window_seconds) or window_seconds <= 0.0:
            raise ValueError("window_seconds must be a finite positive number")
        if not math.isfinite(idle_gap_cap_seconds) or idle_gap_cap_seconds <= 0.0:
            raise ValueError("idle_gap_cap_seconds must be a finite positive number")
        if min_keyboard_events < 1:
            raise ValueError("min_keyboard_events must be >= 1")
        if min_pointer_events < 1:
            raise ValueError("min_pointer_events must be >= 1")

        self.window_seconds = window_seconds
        self.idle_gap_cap_seconds = idle_gap_cap_seconds
        self.min_keyboard_events = min_keyboard_events
        self.min_pointer_events = min_pointer_events
        self._to_wall_time = to_wall_time
        self._buffers: dict[DeviceKey, _KeyboardBuffer | _PointerBuffer] = {}

    def _new_buffer(self, event: RawInputEvent) -> _KeyboardBuffer | _PointerBuffer:
        if event.modality == Modality.KEYBOARD:
            return _KeyboardBuffer(
                device_id=event.device_id,
                device_class=event.device_class,
                window_start=event.timestamp,
            )
        return _PointerBuffer(
            device_id=event.device_id,
            device_class=event.device_class,
            window_start=event.timestamp,
        )

    def _min_events_for(self, modality: Modality) -> int:
        return self.min_keyboard_events if modality == Modality.KEYBOARD else self.min_pointer_events

    def _flush_key(self, key: DeviceKey) -> FeatureWindow | None:
        # Remove raw buffer immediately on flush to enforce strict timing-only privacy.
        buf = self._buffers.pop(key, None)
        if buf is None:
            return None
        return buf.to_window(
            self.window_seconds,
            self._min_events_for(key.modality),
            to_wall_time=self._to_wall_time,
        )

    def push(self, event: RawInputEvent) -> list[FeatureWindow]:
        """Ingest one RawInputEvent and return any completed per-device FeatureWindows."""
        if not math.isfinite(event.timestamp):
            return []
        valid_kinds = _KEYBOARD_KINDS if event.modality == Modality.KEYBOARD else _POINTER_KINDS
        if event.kind not in valid_kinds:
            return []

        key = DeviceKey(event.modality, event.device_id)
        emitted: list[FeatureWindow] = []
        buf = self._buffers.get(key)

        if buf is not None:
            if event.timestamp < buf.window_start:
                return []
            if event.timestamp - buf.window_start >= self.window_seconds:
                flushed = self._flush_key(key)
                if flushed is not None:
                    emitted.append(flushed)
                buf = None

        if buf is None:
            buf = self._new_buffer(event)
            self._buffers[key] = buf

        buf.add(event, self.idle_gap_cap_seconds)
        return emitted

    def flush_all(self, now: float) -> list[FeatureWindow]:
        """Flush and discard all active device buffers, returning qualifying windows."""
        del now
        emitted: list[FeatureWindow] = []
        for key in list(self._buffers.keys()):
            flushed = self._flush_key(key)
            if flushed is not None:
                emitted.append(flushed)
        return emitted

    def clear(self) -> None:
        """Discard all buffered transient event state without emitting windows."""
        self._buffers.clear()
