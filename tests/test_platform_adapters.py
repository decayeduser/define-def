import ctypes
import math
import os
import queue
import signal
import stat
import subprocess
import time
from pathlib import Path

import pytest

from bplock import cli_record
from bplock.platform.base import (
    PlatformAdapter,
    ScreenLockError,
    enqueue_event_nowait,
)
from bplock.platform.factory import create_platform_adapter
from bplock.platform.linux_x11 import (
    LinuxX11InputCapture,
    LinuxX11ScreenLocker,
    XEvent,
    XGenericEventCookie,
    XIDeviceInfo,
    XIEventMask,
    XIRawEvent,
    XIValuatorState,
    _XI_ALL_DEVICES,
    _XI_ALL_MASTER_DEVICES,
    _XI_HIERARCHY_CHANGED,
    _XI_KEY_REPEAT,
    _XI_RAW_BUTTON_PRESS,
    _XI_RAW_BUTTON_RELEASE,
    _XI_RAW_KEY_PRESS,
    _XI_RAW_KEY_RELEASE,
    _XI_RAW_MOTION,
    _extract_xy_deltas,
    _select_xi_events,
    classify_x11_device,
    classify_x11_keysym,
)
from bplock.platform.windows import (
    MSG,
    RAWINPUT,
    RAWINPUTDEVICE,
    RAWINPUTHEADER,
    RAWKEYBOARD,
    RAWMOUSE,
    RID_DEVICE_INFO,
    WNDCLASSEXW,
    WindowsRawInputCapture,
    WindowsScreenLocker,
    _HID_USAGE_DIGITIZER_TOUCHPAD,
    _HID_USAGE_GENERIC_KEYBOARD,
    _HID_USAGE_GENERIC_MOUSE,
    _HID_USAGE_PAGE_DIGITIZER,
    _HID_USAGE_PAGE_GENERIC,
    _MOUSE_MOVE_ABSOLUTE,
    _RIDI_DEVICEINFO,
    _RIDI_DEVICENAME,
    _RI_KEY_BREAK,
    _RI_MOUSE_WHEEL,
    _RIM_TYPEKEYBOARD,
    _RIM_TYPEMOUSE,
    classify_win32_device,
    classify_win32_vk,
)
from bplock.storage.archive import FeatureArchive
from bplock.types import DeviceClass, EventKind, KeyClass, Modality, RawInputEvent


def test_linux_locker_falls_back_when_first_command_fails():
    """Review Focus #5: fall back across desktop lockers and verify exit code == 0."""
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        rc = 0 if cmd[0] == "gnome-screensaver-command" else 1
        return subprocess.CompletedProcess(cmd, rc)

    locker = LinuxX11ScreenLocker(runner=fake_run)
    locker.lock()
    assert calls[0] == ["cinnamon-screensaver-command", "-l"]
    assert calls[1] == ["gnome-screensaver-command", "-l"]
    assert len(calls) == 2


def test_linux_locker_tries_all_commands_in_priority_order():
    calls = []
    timeouts = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        timeouts.append(kwargs.get("timeout"))
        if cmd[0] == "xdg-screensaver":
            raise subprocess.TimeoutExpired(cmd, timeout=5)
        rc = 0 if cmd[0] == "loginctl" else 1
        return subprocess.CompletedProcess(cmd, rc)

    locker = LinuxX11ScreenLocker(runner=fake_run)
    locker.lock()
    assert calls == [
        ["cinnamon-screensaver-command", "-l"],
        ["gnome-screensaver-command", "-l"],
        ["xdg-screensaver", "lock"],
        ["dm-tool", "lock"],
        ["loginctl", "lock-session"],
    ]
    assert all(t == 5 for t in timeouts)


def test_linux_locker_raises_when_all_commands_fail():
    def always_fail(cmd, **kwargs):
        raise FileNotFoundError(cmd[0])

    locker = LinuxX11ScreenLocker(runner=always_fail)
    with pytest.raises(ScreenLockError):
        locker.lock()


def test_windows_locker_checks_win32_return_value():
    WindowsScreenLocker(user32_lock=lambda: 1).lock()
    with pytest.raises(ScreenLockError):
        WindowsScreenLocker(user32_lock=lambda: 0).lock()


def test_device_and_key_classifiers_are_coarse_and_cross_platform():
    assert classify_x11_device("SynPS/2 Synaptics TouchPad") == DeviceClass.TOUCHPAD
    assert classify_x11_device("Logitech G Pro Wireless Mouse") == DeviceClass.MOUSE
    assert classify_x11_device("AT Translated Set 2 keyboard") == DeviceClass.KEYBOARD
    assert classify_x11_device("Generic HID Widget") == DeviceClass.UNKNOWN
    assert classify_win32_device(r"\\?\HID#VID_06CB", is_touchpad_usage=True) == DeviceClass.TOUCHPAD
    assert classify_win32_device(r"\\?\HID#VID_046D", is_touchpad_usage=False) == DeviceClass.MOUSE
    # Modifiers (Shift/Ctrl/Alt) vs Navigation (Arrows/Home/End/Tab) vs Character ('a')
    assert classify_x11_keysym(0xFFE1) == KeyClass.MODIFIER    # XK_Shift_L
    assert classify_x11_keysym(0xFFE3) == KeyClass.MODIFIER    # XK_Control_L
    assert classify_x11_keysym(0xFFE9) == KeyClass.MODIFIER    # XK_Alt_L
    assert classify_x11_keysym(0xFF51) == KeyClass.NAVIGATION  # XK_Left
    assert classify_x11_keysym(0xFF50) == KeyClass.NAVIGATION  # XK_Home
    assert classify_x11_keysym(0xFF57) == KeyClass.NAVIGATION  # XK_End
    assert classify_x11_keysym(0xFF09) == KeyClass.NAVIGATION  # XK_Tab
    assert classify_x11_keysym(0x0061) == KeyClass.CHARACTER   # 'a' -> coarse class only
    assert classify_win32_vk(0x10) == KeyClass.MODIFIER        # VK_SHIFT
    assert classify_win32_vk(0x11) == KeyClass.MODIFIER        # VK_CONTROL
    assert classify_win32_vk(0x12) == KeyClass.MODIFIER        # VK_MENU
    assert classify_win32_vk(0x25) == KeyClass.NAVIGATION      # VK_LEFT
    assert classify_win32_vk(0x24) == KeyClass.NAVIGATION      # VK_HOME
    assert classify_win32_vk(0x23) == KeyClass.NAVIGATION      # VK_END
    assert classify_win32_vk(0x09) == KeyClass.NAVIGATION      # VK_TAB
    assert classify_win32_vk(0x41) == KeyClass.CHARACTER       # 'A' -> coarse class only


def test_factory_selects_adapter_by_platform():
    linux_adapter = create_platform_adapter("salt", "linux")
    win_adapter = create_platform_adapter("salt", "win32")
    assert linux_adapter.platform_name == "linux"
    assert win_adapter.platform_name == "win32"
    with pytest.raises(NotImplementedError):
        create_platform_adapter("salt", "darwin")


def test_enqueue_event_nowait_drops_when_queue_full():
    q: queue.Queue[RawInputEvent] = queue.Queue(maxsize=1)
    ev = RawInputEvent(
        timestamp=1.0,
        modality=Modality.KEYBOARD,
        device_id="abc123",
        device_class=DeviceClass.KEYBOARD,
        kind=EventKind.KEY_DOWN,
        ephemeral_key_token=99,
        key_class=KeyClass.CHARACTER,
    )
    assert enqueue_event_nowait(q, ev) is True
    assert enqueue_event_nowait(q, ev) is False
    assert q.qsize() == 1


@pytest.mark.skipif(ctypes.sizeof(ctypes.c_void_p) != 8, reason="64-bit ABI layout check")
def test_xinput2_and_win32_ctypes_struct_layouts_64bit():
    # Linux LP64 XInput2 layouts
    assert ctypes.sizeof(XGenericEventCookie) == 56
    assert XGenericEventCookie.data.offset == 48
    assert ctypes.sizeof(XEvent) == 192
    assert ctypes.sizeof(XIEventMask) == 16
    assert ctypes.sizeof(XIValuatorState) == 24
    assert XIValuatorState.mask.offset == 8
    assert XIValuatorState.values.offset == 16
    assert ctypes.sizeof(XIRawEvent) == 96
    assert XIRawEvent.time.offset == 40
    assert XIRawEvent.deviceid.offset == 48
    assert XIRawEvent.sourceid.offset == 52
    assert XIRawEvent.detail.offset == 56
    assert XIRawEvent.flags.offset == 60
    assert XIRawEvent.valuators.offset == 64
    assert XIRawEvent.raw_values.offset == 88
    assert ctypes.sizeof(XIDeviceInfo) == 40
    assert XIDeviceInfo.classes.offset == 32

    # Windows LLP64 Raw Input layouts
    assert ctypes.sizeof(RAWINPUTHEADER) == 24
    assert RAWINPUTHEADER.hDevice.offset == 8
    assert RAWINPUTHEADER.wParam.offset == 16
    assert ctypes.sizeof(RAWMOUSE) == 24
    assert RAWMOUSE.lLastX.offset == 12
    assert RAWMOUSE.lLastY.offset == 16
    assert ctypes.sizeof(RAWKEYBOARD) == 16
    assert RAWKEYBOARD.VKey.offset == 6
    assert RAWKEYBOARD.Message.offset == 8
    assert ctypes.sizeof(RAWINPUT) == 48
    assert RAWINPUT.data.offset == 24
    assert ctypes.sizeof(RAWINPUTDEVICE) == 16
    assert RAWINPUTDEVICE.hwndTarget.offset == 8
    assert ctypes.sizeof(RID_DEVICE_INFO) == 32
    assert ctypes.sizeof(WNDCLASSEXW) == 80
    assert ctypes.sizeof(MSG) == 48


def test_cli_record_test_lock_and_failure(monkeypatch, capsys):
    calls = []

    class OkLocker:
        def lock(self) -> None:
            calls.append("lock")

    class FailLocker:
        def lock(self) -> None:
            raise ScreenLockError("boom")

    class DummyCapture:
        def start(self, event_queue) -> None:
            pass

        def stop(self) -> None:
            pass

    monkeypatch.setattr(
        cli_record,
        "create_platform_adapter",
        lambda salt: PlatformAdapter("test", DummyCapture(), OkLocker()),
    )
    assert cli_record.main(["--test-lock"]) == 0
    assert calls == ["lock"]

    monkeypatch.setattr(
        cli_record,
        "create_platform_adapter",
        lambda salt: PlatformAdapter("test", DummyCapture(), FailLocker()),
    )
    assert cli_record.main(["--test-lock"]) == 1
    captured = capsys.readouterr()
    assert "boom" in captured.err


def test_cli_record_persists_windows_and_prints_counts(tmp_path: Path, monkeypatch, capsys):
    db_path = tmp_path / "rec.db"
    stopped = []

    class FakeCapture:
        def start(self, event_queue: queue.Queue[RawInputEvent]) -> None:
            t0 = time.monotonic()
            for i in range(14):
                kind = EventKind.KEY_DOWN if i % 2 == 0 else EventKind.KEY_UP
                event_queue.put_nowait(
                    RawInputEvent(
                        timestamp=t0 + i * 0.05,
                        modality=Modality.KEYBOARD,
                        device_id="deadbeefcafebabe",
                        device_class=DeviceClass.KEYBOARD,
                        kind=kind,
                        ephemeral_key_token=42 ^ (i // 2),
                        key_class=KeyClass.CHARACTER,
                    )
                )

        def stop(self) -> None:
            stopped.append(True)

    class OkLocker:
        def lock(self) -> None:
            pass

    monkeypatch.setattr(
        cli_record,
        "create_platform_adapter",
        lambda salt: PlatformAdapter("test", FakeCapture(), OkLocker()),
    )

    rc = cli_record.main(["--record", "0.2", "--db", str(db_path)])
    assert rc == 0
    assert stopped == [True]
    out = capsys.readouterr().out
    assert "keyboard" in out
    assert "deadbeefcafebabe" in out
    assert "1" in out

    archive = FeatureArchive(db_path)
    try:
        devices = archive.list_devices()
        # Even if devices table isn't populated, feature_windows holds the window
        from bplock.types import DeviceKey

        count = archive.count_windows(DeviceKey(Modality.KEYBOARD, "deadbeefcafebabe"))
        assert count == 1
        assert isinstance(devices, list)
    finally:
        archive.close()


def _mask_has_event(mask_entry: XIEventMask, evtype: int) -> bool:
    byte_idx = evtype >> 3
    if byte_idx >= mask_entry.mask_len:
        return False
    return bool(mask_entry.mask[byte_idx] & (1 << (evtype & 7)))


def test_linux_xi_select_events_uses_separate_hierarchy_and_raw_masks():
    captured = {}

    class FakeXi:
        def __init__(self, rc: int = 0):
            self.rc = rc

        def XISelectEvents(self, display, root, masks, num_masks):
            captured["display"] = display
            captured["root"] = root
            captured["num_masks"] = num_masks
            captured["items"] = [
                (
                    masks[i].deviceid,
                    [
                        ev
                        for ev in (
                            _XI_HIERARCHY_CHANGED,
                            _XI_RAW_KEY_PRESS,
                            _XI_RAW_KEY_RELEASE,
                            _XI_RAW_BUTTON_PRESS,
                            _XI_RAW_BUTTON_RELEASE,
                            _XI_RAW_MOTION,
                        )
                        if _mask_has_event(masks[i], ev)
                    ],
                )
                for i in range(num_masks)
            ]
            return self.rc

    _select_xi_events(FakeXi(rc=0), 11, 22)
    assert captured["display"] == 11
    assert captured["root"] == 22
    assert captured["num_masks"] == 2
    assert captured["items"] == [
        (_XI_ALL_DEVICES, [_XI_HIERARCHY_CHANGED]),
        (
            _XI_ALL_MASTER_DEVICES,
            [
                _XI_RAW_KEY_PRESS,
                _XI_RAW_KEY_RELEASE,
                _XI_RAW_BUTTON_PRESS,
                _XI_RAW_BUTTON_RELEASE,
                _XI_RAW_MOTION,
            ],
        ),
    ]

    with pytest.raises(RuntimeError):
        _select_xi_events(FakeXi(rc=1), 11, 22)


def test_linux_extract_xy_deltas_and_handle_raw_event():
    # X+Y from raw_values
    mask_xy = (ctypes.c_ubyte * 1)(0x03)
    raw_xy = (ctypes.c_double * 2)(3.5, -2.0)
    ev_xy = XIRawEvent()
    ev_xy.valuators = XIValuatorState(1, ctypes.cast(mask_xy, ctypes.POINTER(ctypes.c_ubyte)), None)
    ev_xy.raw_values = ctypes.cast(raw_xy, ctypes.POINTER(ctypes.c_double))
    assert _extract_xy_deltas(ev_xy) == (3.5, -2.0)

    # Y-only (bit 0 unset, bit 1 set) reads values[0] fallback when raw_values is null
    mask_y = (ctypes.c_ubyte * 1)(0x02)
    vals_y = (ctypes.c_double * 1)(7.25)
    ev_y = XIRawEvent()
    ev_y.valuators = XIValuatorState(
        1,
        ctypes.cast(mask_y, ctypes.POINTER(ctypes.c_ubyte)),
        ctypes.cast(vals_y, ctypes.POINTER(ctypes.c_double)),
    )
    assert _extract_xy_deltas(ev_y) == (0.0, 7.25)

    # Neither X nor Y set, NaN, and (0.0, 0.0) are dropped
    mask_scroll = (ctypes.c_ubyte * 1)(0x04)
    ev_scroll = XIRawEvent()
    ev_scroll.valuators = XIValuatorState(
        1,
        ctypes.cast(mask_scroll, ctypes.POINTER(ctypes.c_ubyte)),
        ctypes.cast(vals_y, ctypes.POINTER(ctypes.c_double)),
    )
    assert _extract_xy_deltas(ev_scroll) is None

    raw_nan = (ctypes.c_double * 2)(float("nan"), 1.0)
    ev_nan = XIRawEvent()
    ev_nan.valuators = XIValuatorState(1, ctypes.cast(mask_xy, ctypes.POINTER(ctypes.c_ubyte)), None)
    ev_nan.raw_values = ctypes.cast(raw_nan, ctypes.POINTER(ctypes.c_double))
    assert _extract_xy_deltas(ev_nan) is None

    raw_zero = (ctypes.c_double * 2)(0.0, 0.0)
    ev_zero = XIRawEvent()
    ev_zero.valuators = XIValuatorState(1, ctypes.cast(mask_xy, ctypes.POINTER(ctypes.c_ubyte)), None)
    ev_zero.raw_values = ctypes.cast(raw_zero, ctypes.POINTER(ctypes.c_double))
    assert _extract_xy_deltas(ev_zero) is None

    # End-to-end _handle_raw_event parsing
    capture = LinuxX11InputCapture("salt")
    capture._session_xor = 0x55AA
    q: queue.Queue[RawInputEvent] = queue.Queue()
    device_map = {
        7: ("kbhash", DeviceClass.KEYBOARD),
        9: ("mhash", DeviceClass.MOUSE),
    }

    class FakeX11:
        def __init__(self, keysym_map: dict[int, int]):
            self.keysym_map = keysym_map

        def XkbKeycodeToKeysym(self, _display, keycode, _group, _level):
            return self.keysym_map.get(keycode, 0)

    fake_x11 = FakeX11({38: 0x0061, 50: 0xFFE1})  # 'a', XK_Shift_L

    def dispatch(raw_ev: XIRawEvent, evtype: int) -> None:
        cookie = XGenericEventCookie(evtype=evtype, data=ctypes.addressof(raw_ev))
        capture._handle_raw_event(fake_x11, 1, device_map, q, cookie)

    dispatch(XIRawEvent(sourceid=7, detail=38, flags=0), _XI_RAW_KEY_PRESS)
    dispatch(XIRawEvent(sourceid=7, detail=38, flags=_XI_KEY_REPEAT), _XI_RAW_KEY_PRESS)
    dispatch(XIRawEvent(sourceid=7, detail=50, flags=0), _XI_RAW_KEY_RELEASE)

    ev_xy.sourceid = 9
    dispatch(ev_xy, _XI_RAW_MOTION)
    dispatch(XIRawEvent(sourceid=9, detail=4), _XI_RAW_BUTTON_PRESS)
    dispatch(XIRawEvent(sourceid=9, detail=4), _XI_RAW_BUTTON_RELEASE)  # wheel release ignored
    dispatch(XIRawEvent(sourceid=9, detail=5), _XI_RAW_BUTTON_PRESS)
    dispatch(XIRawEvent(sourceid=9, detail=1), _XI_RAW_BUTTON_PRESS)
    dispatch(XIRawEvent(sourceid=9, detail=1), _XI_RAW_BUTTON_RELEASE)

    events = []
    while not q.empty():
        events.append(q.get_nowait())

    assert len(events) == 7
    assert (events[0].kind, events[0].key_class, events[0].ephemeral_key_token) == (
        EventKind.KEY_DOWN,
        KeyClass.CHARACTER,
        38 ^ 0x55AA,
    )
    assert (events[1].kind, events[1].key_class, events[1].ephemeral_key_token) == (
        EventKind.KEY_UP,
        KeyClass.MODIFIER,
        50 ^ 0x55AA,
    )
    assert (events[2].kind, events[2].device_id, events[2].dx, events[2].dy) == (
        EventKind.POINTER_MOVE,
        "mhash",
        3.5,
        -2.0,
    )
    assert (events[3].kind, events[3].scroll_delta) == (EventKind.SCROLL, 1.0)
    assert (events[4].kind, events[4].scroll_delta) == (EventKind.SCROLL, -1.0)
    assert (events[5].kind, events[5].button) == (EventKind.BUTTON_DOWN, 1)
    assert (events[6].kind, events[6].button) == (EventKind.BUTTON_UP, 1)


def test_windows_handle_wm_input_keyboard_absolute_move_and_wheel():
    capture = WindowsRawInputCapture("salt")
    capture._session_xor = 0x13579
    q: queue.Queue[RawInputEvent] = queue.Queue()
    capture._event_queue = q
    device_cache: dict[int, tuple[str, DeviceClass]] = {}
    last_abs_pos: dict[str, tuple[int, int]] = {}
    current = {"raw": None}

    class FakeUser32:
        def GetRawInputData(self, _hraw, _cmd, buf, size_ptr, _header_size):
            raw = current["raw"]
            sz = ctypes.sizeof(RAWINPUT)
            if buf is None:
                size_ptr._obj.value = sz
                return 0
            ctypes.memmove(buf, ctypes.byref(raw), sz)
            size_ptr._obj.value = sz
            return sz

        def GetRawInputDeviceInfoW(self, _hdev, cmd, buf, size_ptr):
            if cmd == _RIDI_DEVICEINFO:
                info = RID_DEVICE_INFO()
                info.cbSize = ctypes.sizeof(RID_DEVICE_INFO)
                info.dwType = _RIM_TYPEMOUSE
                ctypes.memmove(buf, ctypes.byref(info), ctypes.sizeof(RID_DEVICE_INFO))
                return ctypes.sizeof(RID_DEVICE_INFO)
            if cmd == _RIDI_DEVICENAME:
                name = r"\\?\HID#VID_046D&PID_C08B"
                if buf is None:
                    size_ptr._obj.value = len(name) + 1
                    return 0
                buf.value = name
                return len(name) + 1
            return 0xFFFFFFFF

    fake_user32 = FakeUser32()

    def send(raw: RAWINPUT) -> None:
        current["raw"] = raw
        capture._handle_wm_input(fake_user32, device_cache, last_abs_pos, 999)

    # Keyboard key down (VK_SHIFT) + key up (RI_KEY_BREAK, 'A')
    kbd_down = RAWINPUT()
    kbd_down.header = RAWINPUTHEADER(_RIM_TYPEKEYBOARD, ctypes.sizeof(RAWINPUT), 10, 0)
    kbd_down.data.keyboard = RAWKEYBOARD(MakeCode=0x2A, Flags=0, Reserved=0, VKey=0x10, Message=0x0100, ExtraInformation=0)
    send(kbd_down)

    kbd_up = RAWINPUT()
    kbd_up.header = RAWINPUTHEADER(_RIM_TYPEKEYBOARD, ctypes.sizeof(RAWINPUT), 10, 0)
    kbd_up.data.keyboard = RAWKEYBOARD(
        MakeCode=0x1E, Flags=_RI_KEY_BREAK, Reserved=0, VKey=0x41, Message=0x0101, ExtraInformation=0
    )
    send(kbd_up)

    # Absolute pointer move: first seeds position (no event), second emits delta
    m_abs1 = RAWINPUT()
    m_abs1.header = RAWINPUTHEADER(_RIM_TYPEMOUSE, ctypes.sizeof(RAWINPUT), 20, 0)
    m_abs1.data.mouse.usFlags = _MOUSE_MOVE_ABSOLUTE
    m_abs1.data.mouse.lLastX = 1000
    m_abs1.data.mouse.lLastY = 2000
    send(m_abs1)

    m_abs2 = RAWINPUT()
    m_abs2.header = RAWINPUTHEADER(_RIM_TYPEMOUSE, ctypes.sizeof(RAWINPUT), 20, 0)
    m_abs2.data.mouse.usFlags = _MOUSE_MOVE_ABSOLUTE
    m_abs2.data.mouse.lLastX = 1125
    m_abs2.data.mouse.lLastY = 1950
    send(m_abs2)

    # Mouse wheel (-120 encoded as uint16 65416) + left button down
    m_wheel = RAWINPUT()
    m_wheel.header = RAWINPUTHEADER(_RIM_TYPEMOUSE, ctypes.sizeof(RAWINPUT), 20, 0)
    m_wheel.data.mouse.buttons.b.usButtonFlags = _RI_MOUSE_WHEEL | 0x0001
    m_wheel.data.mouse.buttons.b.usButtonData = ctypes.c_uint16(-120).value
    send(m_wheel)

    events = []
    while not q.empty():
        events.append(q.get_nowait())

    assert len(events) == 5
    assert (events[0].kind, events[0].device_class, events[0].key_class) == (
        EventKind.KEY_DOWN,
        DeviceClass.KEYBOARD,
        KeyClass.MODIFIER,
    )
    assert events[0].ephemeral_key_token == ((0x10 << 16) | (0x2A << 1) | 0) ^ 0x13579
    assert (events[1].kind, events[1].key_class) == (EventKind.KEY_UP, KeyClass.CHARACTER)
    assert (events[2].kind, events[2].device_class, events[2].dx, events[2].dy) == (
        EventKind.POINTER_MOVE,
        DeviceClass.MOUSE,
        125.0,
        -50.0,
    )
    assert (events[3].kind, events[3].button) == (EventKind.BUTTON_DOWN, 1)
    assert (events[4].kind, events[4].scroll_delta) == (EventKind.SCROLL, -1.0)


def test_windows_run_loop_skips_hid_touchpad_registration_and_records_post_start_error(caplog):
    registered = []

    class FakeKernel32:
        def GetModuleHandleW(self, _name):
            return 1

    class FakeUser32:
        def RegisterClassExW(self, _wc):
            return 1

        def CreateWindowExW(self, *_args):
            return 42

        def RegisterRawInputDevices(self, devices, count, _size):
            for i in range(count):
                registered.append((devices[i].usUsagePage, devices[i].usUsage))
            return 1

        def GetMessageW(self, *_args):
            raise RuntimeError("win32 loop boom")

        def DestroyWindow(self, _hwnd):
            return 1

        def UnregisterClassW(self, _name, _hinst):
            return 1

    capture = WindowsRawInputCapture("salt")
    with caplog.at_level("ERROR"):
        capture._run_loop(FakeUser32(), FakeKernel32())

    assert registered == [
        (_HID_USAGE_PAGE_GENERIC, _HID_USAGE_GENERIC_MOUSE),
        (_HID_USAGE_PAGE_GENERIC, _HID_USAGE_GENERIC_KEYBOARD),
    ]
    assert (_HID_USAGE_PAGE_DIGITIZER, _HID_USAGE_DIGITIZER_TOUCHPAD) not in registered
    assert isinstance(capture.last_error, RuntimeError)
    assert "win32 loop boom" in str(capture.last_error)
    assert "Windows Raw Input capture loop failed" in caplog.text


def test_linux_run_loop_records_and_logs_post_start_error(caplog):
    class FakeX11:
        def XOpenDisplay(self, _name):
            return 1

        def XQueryExtension(self, _d, _n, opcode_ptr, _e, _err):
            opcode_ptr._obj.value = 131
            return 1

        def XDefaultRootWindow(self, _d):
            return 100

        def XSync(self, _d, _discard):
            return 0

        def XConnectionNumber(self, _d):
            return 5

        def XPending(self, _d):
            raise RuntimeError("x11 loop boom")

        def XCloseDisplay(self, _d):
            return 0

    class FakeXi:
        def XIQueryVersion(self, _d, _maj, _min):
            return 0

        def XISelectEvents(self, _d, _r, _masks, _count):
            return 0

        def XIQueryDevice(self, _d, _id, count_ptr):
            count_ptr._obj.value = 0
            return None

    capture = LinuxX11InputCapture("salt")
    with caplog.at_level("ERROR"):
        capture._run_loop(FakeX11(), FakeXi())

    assert isinstance(capture.last_error, RuntimeError)
    assert "x11 loop boom" in str(capture.last_error)
    assert "Linux XInput2 capture loop failed" in caplog.text


def test_cli_record_persists_sidecar_salt_and_respects_salt_flag(tmp_path: Path, monkeypatch):
    from bplock.security import hash_device_id

    db_path = tmp_path / "multi.db"
    seen_salts: list[str] = []

    class DummyCapture:
        def start(self, _q) -> None:
            pass

        def stop(self) -> None:
            pass

    class OkLocker:
        def lock(self) -> None:
            pass

    def fake_factory(salt: str) -> PlatformAdapter:
        seen_salts.append(salt)
        return PlatformAdapter("test", DummyCapture(), OkLocker())

    monkeypatch.setattr(cli_record, "create_platform_adapter", fake_factory)

    assert cli_record.main(["--record", "0.02", "--db", str(db_path)]) == 0
    assert cli_record.main(["--record", "0.02", "--db", str(db_path)]) == 0
    assert len(seen_salts) == 2
    assert seen_salts[0] == seen_salts[1]
    assert hash_device_id("phys-dev-1", seen_salts[0]) == hash_device_id("phys-dev-1", seen_salts[1])

    salt_path = db_path.with_name(f"{db_path.name}.salt")
    assert salt_path.exists()
    assert salt_path.read_text(encoding="utf-8").strip() == seen_salts[0]
    if os.name == "posix":
        assert stat.S_IMODE(salt_path.stat().st_mode) == 0o600

    assert cli_record.main(["--record", "0.02", "--db", str(db_path), "--salt", "explicit-salt"]) == 0
    assert seen_salts[2] == "explicit-salt"


def test_cli_record_writes_wall_clock_timestamp_bucket(tmp_path: Path, monkeypatch):
    from bplock.types import DeviceKey

    db_path = tmp_path / "wall.db"
    expected_wall_bucket = int(math.floor(time.time() / 15.0))

    class FakeCapture:
        def start(self, event_queue: queue.Queue[RawInputEvent]) -> None:
            t0 = time.monotonic()
            for i in range(14):
                kind = EventKind.KEY_DOWN if i % 2 == 0 else EventKind.KEY_UP
                event_queue.put_nowait(
                    RawInputEvent(
                        timestamp=t0 + i * 0.02,
                        modality=Modality.KEYBOARD,
                        device_id="wallkb01",
                        device_class=DeviceClass.KEYBOARD,
                        kind=kind,
                        ephemeral_key_token=7 ^ (i // 2),
                        key_class=KeyClass.CHARACTER,
                    )
                )

        def stop(self) -> None:
            pass

    class OkLocker:
        def lock(self) -> None:
            pass

    monkeypatch.setattr(
        cli_record,
        "create_platform_adapter",
        lambda salt: PlatformAdapter("test", FakeCapture(), OkLocker()),
    )

    assert cli_record.main(["--record", "0.05", "--db", str(db_path)]) == 0
    archive = FeatureArchive(db_path)
    try:
        windows = archive.get_windows(DeviceKey(Modality.KEYBOARD, "wallkb01"))
        assert len(windows) == 1
        assert abs(windows[0].timestamp_bucket - expected_wall_bucket) <= 1
    finally:
        archive.close()


def test_cli_record_cleanup_runs_archive_close_and_restores_sigint_when_stop_raises(
    tmp_path: Path,
    monkeypatch,
):
    db_path = tmp_path / "cleanup.db"
    closed: list[bool] = []
    real_archive = cli_record.FeatureArchive

    class TrackingArchive(real_archive):
        def close(self) -> None:
            closed.append(True)
            super().close()

    class RaisingStopCapture:
        def start(self, _q) -> None:
            pass

        def stop(self) -> None:
            raise RuntimeError("stop boom")

    class OkLocker:
        def lock(self) -> None:
            pass

    monkeypatch.setattr(cli_record, "FeatureArchive", TrackingArchive)
    monkeypatch.setattr(
        cli_record,
        "create_platform_adapter",
        lambda salt: PlatformAdapter("test", RaisingStopCapture(), OkLocker()),
    )

    prev_handler = signal.getsignal(signal.SIGINT)
    with pytest.raises(RuntimeError, match="stop boom"):
        cli_record.main(["--record", "0.02", "--db", str(db_path)])

    assert closed == [True]
    assert signal.getsignal(signal.SIGINT) is prev_handler


def test_windows_wm_close_destroys_window_at_most_once():
    from bplock.platform.windows import _WM_CLOSE, _WM_DESTROY

    destroy_calls: list[int] = []
    capture = WindowsRawInputCapture("salt")

    class FakeKernel32:
        def GetModuleHandleW(self, _name):
            return 1

    class FakeUser32:
        def __init__(self) -> None:
            self._quit = False
            self._sent_close = False

        def RegisterClassExW(self, _wc):
            return 1

        def CreateWindowExW(self, *_args):
            return 42

        def RegisterRawInputDevices(self, _devices, _count, _size):
            return 1

        def GetMessageW(self, msg_ptr, *_args):
            if self._quit:
                return 0
            if not self._sent_close:
                self._sent_close = True
                msg_ptr._obj.hwnd = 42
                msg_ptr._obj.message = _WM_CLOSE
                msg_ptr._obj.wParam = 0
                msg_ptr._obj.lParam = 0
                return 1
            return 0

        def TranslateMessage(self, _msg_ptr):
            return 1

        def DispatchMessageW(self, msg_ptr):
            msg = msg_ptr._obj
            assert capture._wndproc_ref is not None
            return capture._wndproc_ref(msg.hwnd, msg.message, msg.wParam, msg.lParam)

        def DestroyWindow(self, hwnd):
            destroy_calls.append(int(hwnd))
            assert capture._wndproc_ref is not None
            capture._wndproc_ref(hwnd, _WM_DESTROY, 0, 0)
            return 1

        def PostQuitMessage(self, _code):
            self._quit = True

        def UnregisterClassW(self, _name, _hinst):
            return 1

    capture._run_loop(FakeUser32(), FakeKernel32())
    assert destroy_calls == [42]


def test_windows_ignores_synthetic_vk_zero_and_0xff():
    capture = WindowsRawInputCapture("salt")
    capture._session_xor = 0x13579
    q: queue.Queue[RawInputEvent] = queue.Queue()
    capture._event_queue = q
    device_cache: dict[int, tuple[str, DeviceClass]] = {}
    last_abs_pos: dict[str, tuple[int, int]] = {}
    current = {"raw": None}

    class FakeUser32:
        def GetRawInputData(self, _hraw, _cmd, buf, size_ptr, _header_size):
            raw = current["raw"]
            sz = ctypes.sizeof(RAWINPUT)
            if buf is None:
                size_ptr._obj.value = sz
                return 0
            ctypes.memmove(buf, ctypes.byref(raw), sz)
            size_ptr._obj.value = sz
            return sz

        def GetRawInputDeviceInfoW(self, _hdev, cmd, buf, size_ptr):
            if cmd == _RIDI_DEVICEINFO:
                info = RID_DEVICE_INFO()
                info.cbSize = ctypes.sizeof(RID_DEVICE_INFO)
                info.dwType = _RIM_TYPEKEYBOARD
                ctypes.memmove(buf, ctypes.byref(info), ctypes.sizeof(RID_DEVICE_INFO))
                return ctypes.sizeof(RID_DEVICE_INFO)
            if cmd == _RIDI_DEVICENAME:
                name = r"\\?\HID#VID_046D&PID_C31C"
                if buf is None:
                    size_ptr._obj.value = len(name) + 1
                    return 0
                buf.value = name
                return len(name) + 1
            return 0xFFFFFFFF

    fake_user32 = FakeUser32()
    for vk in (0, 0xFF):
        for flags in (0, _RI_KEY_BREAK):
            raw = RAWINPUT()
            raw.header = RAWINPUTHEADER(_RIM_TYPEKEYBOARD, ctypes.sizeof(RAWINPUT), 10, 0)
            raw.data.keyboard = RAWKEYBOARD(
                MakeCode=0, Flags=flags, Reserved=0, VKey=vk, Message=0x0100, ExtraInformation=0
            )
            current["raw"] = raw
            capture._handle_wm_input(fake_user32, device_cache, last_abs_pos, 123)

    assert q.empty() is True
