"""Windows Raw Input (WM_INPUT) per-device capture and LockWorkStation screen locker."""

from collections.abc import Callable
import ctypes
import logging
import queue
import secrets
import threading
import time

from bplock.platform.base import ScreenLockError, enqueue_event_nowait
from bplock.security import hash_device_id
from bplock.types import DeviceClass, EventKind, KeyClass, Modality, RawInputEvent

_logger = logging.getLogger(__name__)

# Win32 constants (all ctypes.windll / ctypes.wintypes access stays lazy inside methods).
_HWND_MESSAGE = -3
_WM_DESTROY = 0x0002
_WM_CLOSE = 0x0010
_WM_INPUT = 0x00FF
_RID_INPUT = 0x10000003
_RIDEV_INPUTSINK = 0x00000100
_RIDI_DEVICENAME = 0x20000007
_RIDI_DEVICEINFO = 0x2000000B

_RIM_TYPEMOUSE = 0
_RIM_TYPEKEYBOARD = 1
_RIM_TYPEHID = 2

_RI_KEY_BREAK = 0x0001
_RI_KEY_E0 = 0x0002

_MOUSE_MOVE_ABSOLUTE = 0x01
_RI_MOUSE_BUTTON_FLAGS: tuple[tuple[int, EventKind, int], ...] = (
    (0x0001, EventKind.BUTTON_DOWN, 1),
    (0x0002, EventKind.BUTTON_UP, 1),
    (0x0004, EventKind.BUTTON_DOWN, 2),
    (0x0008, EventKind.BUTTON_UP, 2),
    (0x0010, EventKind.BUTTON_DOWN, 3),
    (0x0020, EventKind.BUTTON_UP, 3),
    (0x0040, EventKind.BUTTON_DOWN, 4),
    (0x0080, EventKind.BUTTON_UP, 4),
    (0x0100, EventKind.BUTTON_DOWN, 5),
    (0x0200, EventKind.BUTTON_UP, 5),
)
_RI_MOUSE_WHEEL = 0x0400
_RI_MOUSE_HWHEEL = 0x0800

_HID_USAGE_PAGE_GENERIC = 0x01
_HID_USAGE_GENERIC_MOUSE = 0x02
_HID_USAGE_GENERIC_KEYBOARD = 0x06
_HID_USAGE_PAGE_DIGITIZER = 0x0D
_HID_USAGE_DIGITIZER_TOUCHPAD = 0x05

_MODIFIER_VKS = frozenset(
    (0x10, 0x11, 0x12, 0x14, 0x5B, 0x5C, 0x5D, 0x90, 0x91, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5)
)
_NAVIGATION_VKS = frozenset(range(0x21, 0x29)) | frozenset(
    (0x08, 0x09, 0x0D, 0x1B, 0x2D, 0x2E)
)

_TOUCHPAD_KEYWORDS = ("touchpad", "trackpad", "synaptics", "glidepoint")
_KEYBOARD_KEYWORDS = ("keyboard", "kbd")
_MOUSE_KEYWORDS = ("mouse", "trackball", "trackpoint", "pointer")

# Win32 LLP64-compatible struct layouts using fixed-width ctypes types so they import cleanly
# and validate identically on both Linux x86_64 CI and Windows x64/x86.
_WNDPROC_FACTORY = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)
_WNDPROC = _WNDPROC_FACTORY(
    ctypes.c_ssize_t,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_size_t,
    ctypes.c_ssize_t,
)


class RAWINPUTHEADER(ctypes.Structure):
    _fields_ = [
        ("dwType", ctypes.c_uint32),
        ("dwSize", ctypes.c_uint32),
        ("hDevice", ctypes.c_void_p),
        ("wParam", ctypes.c_size_t),
    ]


class _RAWMOUSE_BUTTONS(ctypes.Structure):
    _fields_ = [
        ("usButtonFlags", ctypes.c_uint16),
        ("usButtonData", ctypes.c_uint16),
    ]


class _RAWMOUSE_BUTTON_UNION(ctypes.Union):
    _fields_ = [
        ("ulButtons", ctypes.c_uint32),
        ("b", _RAWMOUSE_BUTTONS),
    ]


class RAWMOUSE(ctypes.Structure):
    _fields_ = [
        ("usFlags", ctypes.c_uint16),
        ("buttons", _RAWMOUSE_BUTTON_UNION),
        ("ulRawButtons", ctypes.c_uint32),
        ("lLastX", ctypes.c_int32),
        ("lLastY", ctypes.c_int32),
        ("ulExtraInformation", ctypes.c_uint32),
    ]


class RAWKEYBOARD(ctypes.Structure):
    _fields_ = [
        ("MakeCode", ctypes.c_uint16),
        ("Flags", ctypes.c_uint16),
        ("Reserved", ctypes.c_uint16),
        ("VKey", ctypes.c_uint16),
        ("Message", ctypes.c_uint32),
        ("ExtraInformation", ctypes.c_uint32),
    ]


class RAWHID(ctypes.Structure):
    _fields_ = [
        ("dwSizeHid", ctypes.c_uint32),
        ("dwCount", ctypes.c_uint32),
        ("bRawData", ctypes.c_ubyte * 1),
    ]


class _RAWINPUT_DATA(ctypes.Union):
    _fields_ = [
        ("mouse", RAWMOUSE),
        ("keyboard", RAWKEYBOARD),
        ("hid", RAWHID),
    ]


class RAWINPUT(ctypes.Structure):
    _fields_ = [
        ("header", RAWINPUTHEADER),
        ("data", _RAWINPUT_DATA),
    ]


class RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [
        ("usUsagePage", ctypes.c_uint16),
        ("usUsage", ctypes.c_uint16),
        ("dwFlags", ctypes.c_uint32),
        ("hwndTarget", ctypes.c_void_p),
    ]


class _RID_DEVICE_INFO_MOUSE(ctypes.Structure):
    _fields_ = [
        ("dwId", ctypes.c_uint32),
        ("dwNumberOfButtons", ctypes.c_uint32),
        ("dwSampleRate", ctypes.c_uint32),
        ("fHasHorizontalWheel", ctypes.c_int32),
    ]


class _RID_DEVICE_INFO_KEYBOARD(ctypes.Structure):
    _fields_ = [
        ("dwType", ctypes.c_uint32),
        ("dwSubType", ctypes.c_uint32),
        ("dwKeyboardMode", ctypes.c_uint32),
        ("dwNumberOfFunctionKeys", ctypes.c_uint32),
        ("dwNumberOfIndicators", ctypes.c_uint32),
        ("dwNumberOfKeysTotal", ctypes.c_uint32),
    ]


class _RID_DEVICE_INFO_HID(ctypes.Structure):
    _fields_ = [
        ("dwVendorId", ctypes.c_uint32),
        ("dwProductId", ctypes.c_uint32),
        ("dwVersionNumber", ctypes.c_uint32),
        ("usUsagePage", ctypes.c_uint16),
        ("usUsage", ctypes.c_uint16),
    ]


class _RID_DEVICE_INFO_UNION(ctypes.Union):
    _fields_ = [
        ("mouse", _RID_DEVICE_INFO_MOUSE),
        ("keyboard", _RID_DEVICE_INFO_KEYBOARD),
        ("hid", _RID_DEVICE_INFO_HID),
    ]


class RID_DEVICE_INFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint32),
        ("dwType", ctypes.c_uint32),
        ("info", _RID_DEVICE_INFO_UNION),
    ]


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint32),
        ("style", ctypes.c_uint32),
        ("lpfnWndProc", _WNDPROC),
        ("cbClsExtra", ctypes.c_int32),
        ("cbWndExtra", ctypes.c_int32),
        ("hInstance", ctypes.c_void_p),
        ("hIcon", ctypes.c_void_p),
        ("hCursor", ctypes.c_void_p),
        ("hbrBackground", ctypes.c_void_p),
        ("lpszMenuName", ctypes.c_wchar_p),
        ("lpszClassName", ctypes.c_wchar_p),
        ("hIconSm", ctypes.c_void_p),
    ]


class MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint32),
        ("wParam", ctypes.c_size_t),
        ("lParam", ctypes.c_ssize_t),
        ("time", ctypes.c_uint32),
        ("pt_x", ctypes.c_int32),
        ("pt_y", ctypes.c_int32),
    ]


def classify_win32_device(
    device_name: str,
    is_touchpad_usage: bool,
    *,
    is_keyboard: bool = False,
) -> DeviceClass:
    """Classify a Win32 Raw Input device using HID touchpad usage and coarse name hints."""
    if is_keyboard:
        return DeviceClass.KEYBOARD
    if is_touchpad_usage:
        return DeviceClass.TOUCHPAD

    lowered = device_name.lower()
    if any(token in lowered for token in _TOUCHPAD_KEYWORDS):
        return DeviceClass.TOUCHPAD
    if any(token in lowered for token in _KEYBOARD_KEYWORDS):
        return DeviceClass.KEYBOARD
    if any(token in lowered for token in _MOUSE_KEYWORDS):
        return DeviceClass.MOUSE
    return DeviceClass.MOUSE


def classify_win32_vk(vk_code: int) -> KeyClass:
    """Map a Win32 virtual-key code strictly to one of the three coarse KeyClass categories."""
    if vk_code in _MODIFIER_VKS:
        return KeyClass.MODIFIER
    if vk_code in _NAVIGATION_VKS:
        return KeyClass.NAVIGATION
    return KeyClass.CHARACTER


class WindowsScreenLocker:
    """Locks the Windows workstation and verifies LockWorkStation() returned non-zero."""

    def __init__(self, user32_lock: Callable[[], int] | None = None) -> None:
        self._user32_lock = user32_lock

    def lock(self) -> None:
        if self._user32_lock is not None:
            result = self._user32_lock()
        else:
            try:
                user32 = ctypes.windll.user32  # type: ignore[attr-defined]
                user32.LockWorkStation.restype = ctypes.c_int32
                result = int(user32.LockWorkStation())
            except (AttributeError, OSError) as exc:
                raise ScreenLockError(f"Windows LockWorkStation() unavailable: {exc}") from exc

        if result == 0:
            raise ScreenLockError("Windows LockWorkStation() returned 0")


def _configure_win32_signatures(user32, kernel32) -> None:
    kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel32.GetModuleHandleW.restype = ctypes.c_void_p

    user32.DefWindowProcW.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_size_t,
        ctypes.c_ssize_t,
    ]
    user32.DefWindowProcW.restype = ctypes.c_ssize_t
    user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
    user32.RegisterClassExW.restype = ctypes.c_uint16
    user32.UnregisterClassW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p]
    user32.UnregisterClassW.restype = ctypes.c_int32
    user32.CreateWindowExW.argtypes = [
        ctypes.c_uint32,
        ctypes.c_wchar_p,
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    user32.CreateWindowExW.restype = ctypes.c_void_p
    user32.DestroyWindow.argtypes = [ctypes.c_void_p]
    user32.DestroyWindow.restype = ctypes.c_int32
    user32.RegisterRawInputDevices.argtypes = [
        ctypes.POINTER(RAWINPUTDEVICE),
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    user32.RegisterRawInputDevices.restype = ctypes.c_int32
    user32.GetRawInputData.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
    ]
    user32.GetRawInputData.restype = ctypes.c_uint32
    user32.GetRawInputDeviceInfoW.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    user32.GetRawInputDeviceInfoW.restype = ctypes.c_uint32
    user32.GetMessageW.argtypes = [
        ctypes.POINTER(MSG),
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    user32.GetMessageW.restype = ctypes.c_int32
    user32.TranslateMessage.argtypes = [ctypes.POINTER(MSG)]
    user32.TranslateMessage.restype = ctypes.c_int32
    user32.DispatchMessageW.argtypes = [ctypes.POINTER(MSG)]
    user32.DispatchMessageW.restype = ctypes.c_ssize_t
    user32.PostMessageW.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_size_t,
        ctypes.c_ssize_t,
    ]
    user32.PostMessageW.restype = ctypes.c_int32
    user32.PostQuitMessage.argtypes = [ctypes.c_int32]
    user32.PostQuitMessage.restype = None


class WindowsRawInputCapture:
    """Captures per-device timing-only input events on Windows via WM_INPUT."""

    def __init__(self, device_salt: str) -> None:
        self._device_salt = device_salt
        self._session_xor = 0
        self._hwnd_lock = threading.Lock()
        self._hwnd: int | None = None
        self._ready_event = threading.Event()
        self._start_error: Exception | None = None
        self._last_error: Exception | None = None
        self._thread: threading.Thread | None = None
        self._event_queue: queue.Queue[RawInputEvent] | None = None
        self._wndproc_ref = None
        self._user32 = None

    @property
    def last_error(self) -> Exception | None:
        """Return the last exception captured inside the background Win32 loop, if any."""
        return self._last_error

    def start(self, event_queue: queue.Queue[RawInputEvent]) -> None:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("WindowsRawInputCapture is already running")

        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        except (AttributeError, OSError) as exc:
            raise RuntimeError(f"Win32 Raw Input APIs are unavailable: {exc}") from exc

        _configure_win32_signatures(user32, kernel32)
        self._user32 = user32
        self._session_xor = secrets.randbits(31) | 1
        self._event_queue = event_queue
        self._ready_event.clear()
        self._start_error = None
        self._last_error = None

        self._thread = threading.Thread(
            target=self._run_loop,
            args=(user32, kernel32),
            name="bplock-win32-capture",
            daemon=True,
        )
        self._thread.start()
        self._ready_event.wait(timeout=5.0)
        if self._start_error is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
            raise RuntimeError(str(self._start_error)) from self._start_error
        if not self._ready_event.is_set():
            self.stop()
            raise RuntimeError("Timed out initializing Windows Raw Input capture")

    def stop(self) -> None:
        with self._hwnd_lock:
            hwnd = self._hwnd
        if hwnd and self._user32 is not None:
            self._user32.PostMessageW(ctypes.c_void_p(hwnd), _WM_CLOSE, 0, 0)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if not self._thread.is_alive():
                self._thread = None
                self._wndproc_ref = None
        else:
            self._wndproc_ref = None
        self._event_queue = None

    def _resolve_device(
        self,
        user32,
        device_cache: dict[int, tuple[str, DeviceClass]],
        hdevice: int,
        dw_type: int,
    ) -> tuple[str, DeviceClass]:
        cached = device_cache.get(hdevice)
        if cached is not None:
            return cached

        is_touchpad_usage = False
        is_keyboard = dw_type == _RIM_TYPEKEYBOARD
        raw_name = f"handle:{hdevice}"

        if hdevice:
            dev_info = RID_DEVICE_INFO()
            dev_info.cbSize = ctypes.sizeof(RID_DEVICE_INFO)
            info_size = ctypes.c_uint32(ctypes.sizeof(RID_DEVICE_INFO))
            if (
                user32.GetRawInputDeviceInfoW(
                    ctypes.c_void_p(hdevice),
                    _RIDI_DEVICEINFO,
                    ctypes.byref(dev_info),
                    ctypes.byref(info_size),
                )
                != 0xFFFFFFFF
            ):
                if (
                    dev_info.dwType == _RIM_TYPEHID
                    and dev_info.info.hid.usUsagePage == _HID_USAGE_PAGE_DIGITIZER
                    and dev_info.info.hid.usUsage == _HID_USAGE_DIGITIZER_TOUCHPAD
                ):
                    is_touchpad_usage = True

            name_len = ctypes.c_uint32(0)
            user32.GetRawInputDeviceInfoW(
                ctypes.c_void_p(hdevice),
                _RIDI_DEVICENAME,
                None,
                ctypes.byref(name_len),
            )
            if name_len.value > 0:
                buf = ctypes.create_unicode_buffer(name_len.value)
                copied = user32.GetRawInputDeviceInfoW(
                    ctypes.c_void_p(hdevice),
                    _RIDI_DEVICENAME,
                    buf,
                    ctypes.byref(name_len),
                )
                if copied != 0xFFFFFFFF and buf.value:
                    raw_name = buf.value

        hashed_id = hash_device_id(f"win32:{raw_name}", self._device_salt)
        device_class = classify_win32_device(
            raw_name,
            is_touchpad_usage=is_touchpad_usage,
            is_keyboard=is_keyboard,
        )
        entry = (hashed_id, device_class)
        device_cache[hdevice] = entry
        return entry

    def _run_loop(self, user32, kernel32) -> None:
        hinstance = kernel32.GetModuleHandleW(None)
        class_name = f"bplock_rawinput_{id(self)}"
        device_cache: dict[int, tuple[str, DeviceClass]] = {}
        last_abs_pos: dict[str, tuple[int, int]] = {}
        hwnd = None
        registered_class = False

        def wnd_proc(win_hwnd, msg, wparam, lparam):
            nonlocal hwnd
            if msg == _WM_INPUT:
                self._handle_wm_input(user32, device_cache, last_abs_pos, lparam)
                return 0
            if msg == _WM_CLOSE:
                hwnd = None
                user32.DestroyWindow(win_hwnd)
                return 0
            if msg == _WM_DESTROY:
                hwnd = None
                user32.PostQuitMessage(0)
                return 0
            return user32.DefWindowProcW(win_hwnd, msg, wparam, lparam)

        self._wndproc_ref = _WNDPROC(wnd_proc)
        try:
            wc = WNDCLASSEXW()
            wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
            wc.lpfnWndProc = self._wndproc_ref
            wc.hInstance = hinstance
            wc.lpszClassName = class_name
            atom = user32.RegisterClassExW(ctypes.byref(wc))
            if atom == 0:
                raise RuntimeError("RegisterClassExW failed")
            registered_class = True

            hwnd = user32.CreateWindowExW(
                0,
                class_name,
                "bplock",
                0,
                0,
                0,
                0,
                0,
                ctypes.c_void_p(_HWND_MESSAGE),
                None,
                hinstance,
                None,
            )
            if not hwnd:
                raise RuntimeError("CreateWindowExW(HWND_MESSAGE) failed")

            # Register mouse and keyboard only in v1; skip (0x0D, 0x05) RIM_TYPEHID until
            # HID report-descriptor decoding is implemented.
            devices = (RAWINPUTDEVICE * 2)()
            devices[0] = RAWINPUTDEVICE(
                _HID_USAGE_PAGE_GENERIC,
                _HID_USAGE_GENERIC_MOUSE,
                _RIDEV_INPUTSINK,
                hwnd,
            )
            devices[1] = RAWINPUTDEVICE(
                _HID_USAGE_PAGE_GENERIC,
                _HID_USAGE_GENERIC_KEYBOARD,
                _RIDEV_INPUTSINK,
                hwnd,
            )
            if not user32.RegisterRawInputDevices(devices, 2, ctypes.sizeof(RAWINPUTDEVICE)):
                raise RuntimeError("RegisterRawInputDevices failed")

            with self._hwnd_lock:
                self._hwnd = int(hwnd)
            self._ready_event.set()

            msg = MSG()
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        except Exception as exc:
            self._last_error = exc
            if not self._ready_event.is_set():
                self._start_error = exc
                self._ready_event.set()
            else:
                _logger.exception("Windows Raw Input capture loop failed")
        finally:
            with self._hwnd_lock:
                self._hwnd = None
            if hwnd:
                user32.DestroyWindow(hwnd)
            if registered_class:
                user32.UnregisterClassW(class_name, hinstance)

    def _handle_wm_input(
        self,
        user32,
        device_cache: dict[int, tuple[str, DeviceClass]],
        last_abs_pos: dict[str, tuple[int, int]],
        lparam: int,
    ) -> None:
        event_queue = self._event_queue
        if event_queue is None:
            return

        size = ctypes.c_uint32(0)
        header_size = ctypes.sizeof(RAWINPUTHEADER)
        if (
            user32.GetRawInputData(
                ctypes.c_void_p(lparam),
                _RID_INPUT,
                None,
                ctypes.byref(size),
                header_size,
            )
            == 0xFFFFFFFF
            or size.value == 0
        ):
            return

        buf_size = max(size.value, ctypes.sizeof(RAWINPUT))
        raw_buf = (ctypes.c_ubyte * buf_size)()
        actual = ctypes.c_uint32(buf_size)
        if (
            user32.GetRawInputData(
                ctypes.c_void_p(lparam),
                _RID_INPUT,
                raw_buf,
                ctypes.byref(actual),
                header_size,
            )
            == 0xFFFFFFFF
        ):
            return

        raw = ctypes.cast(raw_buf, ctypes.POINTER(RAWINPUT)).contents
        hdevice = int(raw.header.hDevice) if raw.header.hDevice else 0
        dw_type = int(raw.header.dwType)
        device_id, device_class = self._resolve_device(user32, device_cache, hdevice, dw_type)
        ts = time.monotonic()

        if dw_type == _RIM_TYPEKEYBOARD:
            kbd = raw.data.keyboard
            vk = int(kbd.VKey)
            if vk in (0, 0xFF):
                return
            flags = int(kbd.Flags)
            make_code = int(kbd.MakeCode)
            is_e0 = 1 if (flags & _RI_KEY_E0) else 0
            key_class = classify_win32_vk(vk)
            ephemeral_token = ((vk << 16) | (make_code << 1) | is_e0) ^ self._session_xor
            kind = EventKind.KEY_UP if (flags & _RI_KEY_BREAK) else EventKind.KEY_DOWN
            enqueue_event_nowait(
                event_queue,
                RawInputEvent(
                    timestamp=ts,
                    modality=Modality.KEYBOARD,
                    device_id=device_id,
                    device_class=device_class,
                    kind=kind,
                    ephemeral_key_token=ephemeral_token,
                    key_class=key_class,
                ),
            )
            return

        if dw_type == _RIM_TYPEMOUSE:
            mouse = raw.data.mouse
            if mouse.usFlags & _MOUSE_MOVE_ABSOLUTE:
                x = int(mouse.lLastX)
                y = int(mouse.lLastY)
                prev = last_abs_pos.get(device_id)
                last_abs_pos[device_id] = (x, y)
                if prev is not None:
                    dx = float(x - prev[0])
                    dy = float(y - prev[1])
                else:
                    dx = 0.0
                    dy = 0.0
            else:
                dx = float(mouse.lLastX)
                dy = float(mouse.lLastY)

            if dx != 0.0 or dy != 0.0:
                enqueue_event_nowait(
                    event_queue,
                    RawInputEvent(
                        timestamp=ts,
                        modality=Modality.POINTER,
                        device_id=device_id,
                        device_class=device_class,
                        kind=EventKind.POINTER_MOVE,
                        dx=dx,
                        dy=dy,
                    ),
                )

            button_flags = int(mouse.buttons.b.usButtonFlags)
            for mask, kind, button in _RI_MOUSE_BUTTON_FLAGS:
                if button_flags & mask:
                    enqueue_event_nowait(
                        event_queue,
                        RawInputEvent(
                            timestamp=ts,
                            modality=Modality.POINTER,
                            device_id=device_id,
                            device_class=device_class,
                            kind=kind,
                            button=button,
                        ),
                    )

            if button_flags & (_RI_MOUSE_WHEEL | _RI_MOUSE_HWHEEL):
                wheel_raw = ctypes.c_int16(mouse.buttons.b.usButtonData).value
                enqueue_event_nowait(
                    event_queue,
                    RawInputEvent(
                        timestamp=ts,
                        modality=Modality.POINTER,
                        device_id=device_id,
                        device_class=device_class,
                        kind=EventKind.SCROLL,
                        scroll_delta=float(wheel_raw) / 120.0,
                    ),
                )
