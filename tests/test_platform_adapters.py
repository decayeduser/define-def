import ctypes
import queue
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
    LinuxX11ScreenLocker,
    XEvent,
    XGenericEventCookie,
    XIDeviceInfo,
    XIEventMask,
    XIRawEvent,
    XIValuatorState,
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
    WindowsScreenLocker,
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
        rc = 0 if cmd[0] == "cinnamon-screensaver-command" else 1
        return subprocess.CompletedProcess(cmd, rc)

    locker = LinuxX11ScreenLocker(runner=fake_run)
    locker.lock()
    assert calls[0] == ["loginctl", "lock-session"]
    assert calls[1] == ["cinnamon-screensaver-command", "-l"]
    assert len(calls) == 2


def test_linux_locker_tries_all_commands_in_priority_order():
    calls = []
    timeouts = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        timeouts.append(kwargs.get("timeout"))
        if cmd[0] == "xdg-screensaver":
            raise subprocess.TimeoutExpired(cmd, timeout=5)
        rc = 0 if cmd[0] == "dm-tool" else 1
        return subprocess.CompletedProcess(cmd, rc)

    locker = LinuxX11ScreenLocker(runner=fake_run)
    locker.lock()
    assert calls == [
        ["loginctl", "lock-session"],
        ["cinnamon-screensaver-command", "-l"],
        ["xdg-screensaver", "lock"],
        ["gnome-screensaver-command", "-l"],
        ["dm-tool", "lock"],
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
