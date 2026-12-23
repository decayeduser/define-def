import math

from bplock.features.extractor import (
    KEYBOARD_FEATURE_NAMES,
    POINTER_FEATURE_NAMES,
    FeatureExtractor,
)
from bplock.types import DeviceClass, EventKind, KeyClass, Modality, RawInputEvent


def _kb_press_release(
    t_down: float,
    hold: float,
    token: int,
    device_id: str = "kb1",
    key_class: KeyClass = KeyClass.CHARACTER,
) -> list[RawInputEvent]:
    return [
        RawInputEvent(
            t_down,
            Modality.KEYBOARD,
            device_id,
            DeviceClass.KEYBOARD,
            EventKind.KEY_DOWN,
            ephemeral_key_token=token,
            key_class=key_class,
        ),
        RawInputEvent(
            t_down + hold,
            Modality.KEYBOARD,
            device_id,
            DeviceClass.KEYBOARD,
            EventKind.KEY_UP,
            ephemeral_key_token=token,
            key_class=key_class,
        ),
    ]


def test_keyboard_window_extracts_finite_features_and_skips_idle():
    ex = FeatureExtractor(window_seconds=15.0, min_keyboard_events=6)
    windows = []
    # 8 keystrokes spaced at 2.2s span 15.4s, crossing window_seconds=15.0 on push()
    for i in range(8):
        for ev in _kb_press_release(100.0 + i * 2.2, 0.09, token=i):
            windows.extend(ex.push(ev))
    assert len(windows) == 1
    w = windows[0]
    assert w.modality == Modality.KEYBOARD
    assert len(KEYBOARD_FEATURE_NAMES) == 12
    assert len(w.features) == len(KEYBOARD_FEATURE_NAMES)
    assert all(math.isfinite(x) for x in w.features)
    # Idle window (only 2 events) produces nothing on flush
    ex2 = FeatureExtractor(window_seconds=15.0, min_keyboard_events=6)
    for ev in _kb_press_release(200.0, 0.1, token=1):
        ex2.push(ev)
    assert ex2.flush_all(220.0) == []


def test_key_autorepeat_does_not_corrupt_hold_or_flight_times():
    """Review Focus #1: holding a key triggers repeated KEY_DOWNs without KEY_UP."""
    ex = FeatureExtractor(window_seconds=15.0, min_keyboard_events=4)
    # Normal typing baseline: 0.10s hold, 0.30s down-to-down flight
    for i in range(5):
        for ev in _kb_press_release(10.0 + i * 0.30, 0.10, token=i):
            ex.push(ev)
    # Held key token=99 with 20 OS auto-repeat KEY_DOWNs before one KEY_UP at +0.60s
    for r in range(20):
        ex.push(
            RawInputEvent(
                12.0 + r * 0.03,
                Modality.KEYBOARD,
                "kb1",
                DeviceClass.KEYBOARD,
                EventKind.KEY_DOWN,
                ephemeral_key_token=99,
                key_class=KeyClass.NAVIGATION,
            )
        )
    ex.push(
        RawInputEvent(
            12.60,
            Modality.KEYBOARD,
            "kb1",
            DeviceClass.KEYBOARD,
            EventKind.KEY_UP,
            ephemeral_key_token=99,
            key_class=KeyClass.NAVIGATION,
        )
    )
    windows = ex.flush_all(30.0)
    assert len(windows) == 1
    hold_median = windows[0].features[0]
    dd_flight_median = windows[0].features[3]
    # Auto-repeats must not pull median down-to-down flight near 0.03s
    assert 0.08 <= hold_median <= 0.25
    assert dd_flight_median >= 0.20


def test_long_pause_or_sleep_gap_does_not_corrupt_window_stats():
    """Review Focus #2: a 3600s sleep gap must be excluded from kinematic/flight stats."""
    ex = FeatureExtractor(
        window_seconds=4000.0,
        idle_gap_cap_seconds=5.0,
        min_pointer_events=6,
    )
    for i in range(6):
        ex.push(
            RawInputEvent(
                100.0 + i * 0.05,
                Modality.POINTER,
                "m1",
                DeviceClass.MOUSE,
                EventKind.POINTER_MOVE,
                dx=10.0,
                dy=0.0,
            )
        )
    # Simulate sleep jump of 3600s followed by normal movement
    for i in range(6):
        ex.push(
            RawInputEvent(
                3700.0 + i * 0.05,
                Modality.POINTER,
                "m1",
                DeviceClass.MOUSE,
                EventKind.POINTER_MOVE,
                dx=10.0,
                dy=0.0,
            )
        )
    windows = ex.flush_all(4200.0)
    assert len(windows) == 1
    speed_p50 = windows[0].features[0]
    assert 150.0 <= speed_p50 <= 250.0  # ~200 px/s, unaffected by 3600s gap
    assert len(windows[0].features) == len(POINTER_FEATURE_NAMES)
    assert all(math.isfinite(x) for x in windows[0].features)


def test_events_from_different_devices_never_mix_deltas():
    """Review Focus #4: interleaved touchpad and external mouse stay partitioned."""
    ex = FeatureExtractor(window_seconds=10.0, min_pointer_events=5)
    for i in range(6):
        ex.push(
            RawInputEvent(
                10.0 + i * 0.1,
                Modality.POINTER,
                "mouse_a",
                DeviceClass.MOUSE,
                EventKind.POINTER_MOVE,
                dx=50.0,
                dy=0.0,
            )
        )
        ex.push(
            RawInputEvent(
                10.05 + i * 0.1,
                Modality.POINTER,
                "pad_b",
                DeviceClass.TOUCHPAD,
                EventKind.POINTER_MOVE,
                dx=5.0,
                dy=0.0,
            )
        )
    windows = {w.device_id: w for w in ex.flush_all(25.0)}
    assert set(windows.keys()) == {"mouse_a", "pad_b"}
    assert windows["mouse_a"].device_class == DeviceClass.MOUSE
    assert windows["pad_b"].device_class == DeviceClass.TOUCHPAD
    assert windows["mouse_a"].features[0] > windows["pad_b"].features[0] * 5.0


def test_non_positive_dt_and_non_finite_values_are_ignored():
    """Review Focus #2: zero/negative dt and non-finite inputs never corrupt stats."""
    ex = FeatureExtractor(window_seconds=15.0, min_pointer_events=4)
    events = [
        RawInputEvent(10.0, Modality.POINTER, "m1", DeviceClass.MOUSE, EventKind.POINTER_MOVE, dx=10.0, dy=0.0),
        RawInputEvent(10.05, Modality.POINTER, "m1", DeviceClass.MOUSE, EventKind.POINTER_MOVE, dx=10.0, dy=0.0),
        # Zero dt and backward dt must not pollute speed/accel/jerk
        RawInputEvent(10.05, Modality.POINTER, "m1", DeviceClass.MOUSE, EventKind.POINTER_MOVE, dx=9999.0, dy=0.0),
        RawInputEvent(10.02, Modality.POINTER, "m1", DeviceClass.MOUSE, EventKind.POINTER_MOVE, dx=9999.0, dy=0.0),
        RawInputEvent(10.10, Modality.POINTER, "m1", DeviceClass.MOUSE, EventKind.POINTER_MOVE, dx=10.0, dy=0.0),
        RawInputEvent(10.15, Modality.POINTER, "m1", DeviceClass.MOUSE, EventKind.POINTER_MOVE, dx=10.0, dy=0.0),
        # Non-finite payload ignored safely
        RawInputEvent(10.20, Modality.POINTER, "m1", DeviceClass.MOUSE, EventKind.POINTER_MOVE, dx=math.inf, dy=0.0),
        RawInputEvent(math.nan, Modality.POINTER, "m1", DeviceClass.MOUSE, EventKind.POINTER_MOVE, dx=10.0, dy=0.0),
    ]
    for ev in events:
        ex.push(ev)
    windows = ex.flush_all(20.0)
    assert len(windows) == 1
    assert all(math.isfinite(x) for x in windows[0].features)
    pf = dict(zip(POINTER_FEATURE_NAMES, windows[0].features, strict=True))
    assert 150.0 <= pf["speed_p50"] <= 250.0
    assert math.isclose(pf["move_event_rate"], 20.0, abs_tol=1e-6)
    # Mismatched modality/event kind is ignored and does not open a buffer
    ex.push(RawInputEvent(30.0, Modality.KEYBOARD, "bad", DeviceClass.KEYBOARD, EventKind.POINTER_MOVE, dx=5.0))
    assert ex.flush_all(40.0) == []


def test_flush_discards_buffers_and_clear_empties_state():
    ex = FeatureExtractor(window_seconds=15.0, min_keyboard_events=4)
    for i in range(4):
        for ev in _kb_press_release(10.0 + i * 0.2, 0.1, token=i):
            ex.push(ev)
    assert len(ex.flush_all(20.0)) == 1
    # Second flush emits nothing because buffer was discarded immediately
    assert ex.flush_all(25.0) == []

    for i in range(4):
        for ev in _kb_press_release(30.0 + i * 0.2, 0.1, token=i):
            ex.push(ev)
    ex.clear()
    assert ex.flush_all(40.0) == []


def test_pointer_clicks_double_click_scroll_and_keyboard_class_ratios():
    ex = FeatureExtractor(window_seconds=15.0, min_keyboard_events=4, min_pointer_events=4)
    # Pointer clicks (double click at 0.25s spacing, 0.08s hold) + scroll
    ptr_events = [
        RawInputEvent(1.0, Modality.POINTER, "m1", DeviceClass.MOUSE, EventKind.POINTER_MOVE, dx=10.0, dy=0.0),
        RawInputEvent(1.1, Modality.POINTER, "m1", DeviceClass.MOUSE, EventKind.POINTER_MOVE, dx=10.0, dy=0.0),
        RawInputEvent(1.2, Modality.POINTER, "m1", DeviceClass.MOUSE, EventKind.BUTTON_DOWN, button=1),
        RawInputEvent(1.28, Modality.POINTER, "m1", DeviceClass.MOUSE, EventKind.BUTTON_UP, button=1),
        RawInputEvent(1.45, Modality.POINTER, "m1", DeviceClass.MOUSE, EventKind.BUTTON_DOWN, button=1),
        RawInputEvent(1.53, Modality.POINTER, "m1", DeviceClass.MOUSE, EventKind.BUTTON_UP, button=1),
        RawInputEvent(1.8, Modality.POINTER, "m1", DeviceClass.MOUSE, EventKind.SCROLL, scroll_delta=1.0),
        RawInputEvent(2.0, Modality.POINTER, "m1", DeviceClass.MOUSE, EventKind.SCROLL, scroll_delta=-1.0),
    ]
    for ev in ptr_events:
        ex.push(ev)

    # Keyboard with modifier, navigation, and rollover
    kb_events = [
        RawInputEvent(1.0, Modality.KEYBOARD, "k1", DeviceClass.KEYBOARD, EventKind.KEY_DOWN, ephemeral_key_token=1, key_class=KeyClass.MODIFIER),
        RawInputEvent(1.05, Modality.KEYBOARD, "k1", DeviceClass.KEYBOARD, EventKind.KEY_DOWN, ephemeral_key_token=2, key_class=KeyClass.CHARACTER),
        RawInputEvent(1.12, Modality.KEYBOARD, "k1", DeviceClass.KEYBOARD, EventKind.KEY_UP, ephemeral_key_token=2, key_class=KeyClass.CHARACTER),
        RawInputEvent(1.18, Modality.KEYBOARD, "k1", DeviceClass.KEYBOARD, EventKind.KEY_UP, ephemeral_key_token=1, key_class=KeyClass.MODIFIER),
        RawInputEvent(1.40, Modality.KEYBOARD, "k1", DeviceClass.KEYBOARD, EventKind.KEY_DOWN, ephemeral_key_token=3, key_class=KeyClass.NAVIGATION),
        RawInputEvent(1.50, Modality.KEYBOARD, "k1", DeviceClass.KEYBOARD, EventKind.KEY_UP, ephemeral_key_token=3, key_class=KeyClass.NAVIGATION),
        RawInputEvent(1.70, Modality.KEYBOARD, "k1", DeviceClass.KEYBOARD, EventKind.KEY_DOWN, ephemeral_key_token=4, key_class=KeyClass.CHARACTER),
        RawInputEvent(1.80, Modality.KEYBOARD, "k1", DeviceClass.KEYBOARD, EventKind.KEY_UP, ephemeral_key_token=4, key_class=KeyClass.CHARACTER),
    ]
    for ev in kb_events:
        ex.push(ev)

    by_mod = {w.modality: w for w in ex.flush_all(10.0)}
    assert set(by_mod.keys()) == {Modality.POINTER, Modality.KEYBOARD}

    pf = dict(zip(POINTER_FEATURE_NAMES, by_mod[Modality.POINTER].features, strict=True))
    assert math.isclose(pf["click_hold_median"], 0.08, abs_tol=1e-6)
    assert math.isclose(pf["dbl_click_median"], 0.25, abs_tol=1e-6)
    assert pf["scroll_rate"] > 0.0
    assert pf["straightness_ratio"] == 1.0
    assert all(math.isfinite(v) for v in pf.values())

    kf = dict(zip(KEYBOARD_FEATURE_NAMES, by_mod[Modality.KEYBOARD].features, strict=True))
    assert math.isclose(kf["rollover_ratio"], 0.25, abs_tol=1e-6)
    assert math.isclose(kf["modifier_ratio"], 0.25, abs_tol=1e-6)
    assert math.isclose(kf["nav_ratio"], 0.25, abs_tol=1e-6)
    assert all(math.isfinite(v) for v in kf.values())


def test_keyboard_sleep_gap_does_not_corrupt_hold_or_flight_times():
    """Review Focus #2: a 3600s sleep gap in keyboard stream is excluded from stats."""
    ex = FeatureExtractor(
        window_seconds=4000.0,
        idle_gap_cap_seconds=5.0,
        min_keyboard_events=6,
    )
    for i in range(4):
        for ev in _kb_press_release(10.0 + i * 0.30, 0.10, token=i):
            ex.push(ev)
    # 3600s sleep jump, plus a key held across sleep (token=99)
    ex.push(RawInputEvent(12.0, Modality.KEYBOARD, "kb1", DeviceClass.KEYBOARD, EventKind.KEY_DOWN, ephemeral_key_token=99, key_class=KeyClass.CHARACTER))
    ex.push(RawInputEvent(3612.0, Modality.KEYBOARD, "kb1", DeviceClass.KEYBOARD, EventKind.KEY_UP, ephemeral_key_token=99, key_class=KeyClass.CHARACTER))
    for i in range(4):
        for ev in _kb_press_release(3620.0 + i * 0.30, 0.10, token=10 + i):
            ex.push(ev)
    windows = ex.flush_all(3700.0)
    assert len(windows) == 1
    kf = dict(zip(KEYBOARD_FEATURE_NAMES, windows[0].features, strict=True))
    assert math.isclose(kf["hold_median"], 0.10, abs_tol=1e-6)
    assert math.isclose(kf["dd_flight_median"], 0.30, abs_tol=1e-6)
    assert math.isclose(kf["ud_flight_median"], 0.20, abs_tol=1e-6)
    assert all(math.isfinite(v) for v in kf.values())


def test_to_wall_time_converts_bucket_only_while_keeping_monotonic_deltas():
    wall_offset = 1_700_000_000.0
    ex = FeatureExtractor(
        window_seconds=15.0,
        min_keyboard_events=6,
        to_wall_time=lambda mono_ts: mono_ts + wall_offset,
    )
    for i in range(6):
        for ev in _kb_press_release(100.0 + i * 0.30, 0.10, token=i):
            ex.push(ev)
    windows = ex.flush_all(120.0)
    assert len(windows) == 1
    w = windows[0]
    assert w.timestamp_bucket == int(math.floor((wall_offset + 100.0) / 15.0))
    kf = dict(zip(KEYBOARD_FEATURE_NAMES, w.features, strict=True))
    assert math.isclose(kf["hold_median"], 0.10, abs_tol=1e-6)
    assert math.isclose(kf["dd_flight_median"], 0.30, abs_tol=1e-6)
    assert math.isclose(kf["ud_flight_median"], 0.20, abs_tol=1e-6)
