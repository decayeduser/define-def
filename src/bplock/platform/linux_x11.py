"""Linux X11/XInput2 per-device input capture and desktop locker fallback chain."""

from collections.abc import Callable, Sequence
import ctypes
import logging
import math
import queue
import secrets
import select
import subprocess
import threading
import time

from bplock.platform.base import ScreenLockError, enqueue_event_nowait
from bplock.security import hash_device_id
from bplock.types import DeviceClass, EventKind, KeyClass, Modality, RawInputEvent

_logger = logging.getLogger(__name__)

DEFAULT_LINUX_LOCK_COMMANDS: tuple[tuple[str, ...], ...] = (
    ("cinnamon-screensaver-command", "-l"),
    ("gnome-screensaver-command", "-l"),
    ("xdg-screensaver", "lock"),
    ("dm-tool", "lock"),
    ("loginctl", "lock-session"),
)
_LOCK_TIMEOUT_SECONDS = 5

# X11 / XInput2 protocol constants (client LP64 ABI).
_SUCCESS = 0
_GENERIC_EVENT = 35
_XI_ALL_DEVICES = 0
_XI_ALL_MASTER_DEVICES = 1
_XI_MASTER_POINTER = 1
_XI_MASTER_KEYBOARD = 2
_XI_SLAVE_POINTER = 3
_XI_SLAVE_KEYBOARD = 4
_XI_HIERARCHY_CHANGED = 11
_XI_RAW_KEY_PRESS = 13
_XI_RAW_KEY_RELEASE = 14
_XI_RAW_BUTTON_PRESS = 15
_XI_RAW_BUTTON_RELEASE = 16
_XI_RAW_MOTION = 17
_XI_KEY_REPEAT = 1 << 16
_SCROLL_BUTTONS = frozenset((4, 5, 6, 7))
_XI_MASK_LEN = 4

# X11 keysym ranges for coarse classification only (never persisted or logged).
_MODIFIER_KEYSYMS = frozenset(range(0xFFE1, 0xFFEF)) | frozenset(
    (0xFE03, 0xFE08, 0xFE0A, 0xFE0E, 0xFE0F, 0xFF14, 0xFF7E, 0xFF7F)
)
_NAVIGATION_KEYSYMS = (
    frozenset(range(0xFF50, 0xFF59))
    | frozenset(range(0xFF95, 0xFFA0))
    | frozenset((0xFE20, 0xFF08, 0xFF09, 0xFF0D, 0xFF1B, 0xFF63, 0xFF89, 0xFF8D, 0xFFFF))
)

_TOUCHPAD_KEYWORDS = ("touchpad", "trackpad", "synaptics", "glidepoint")
_KEYBOARD_KEYWORDS = ("keyboard", "kbd", "keypad")
_MOUSE_KEYWORDS = ("mouse", "trackball", "trackpoint", "pointer")


class XGenericEventCookie(ctypes.Structure):
    """LP64 X11 XGenericEventCookie layout."""

    _fields_ = [
        ("type", ctypes.c_int),
        ("serial", ctypes.c_ulong),
        ("send_event", ctypes.c_int),
        ("display", ctypes.c_void_p),
        ("extension", ctypes.c_int),
        ("evtype", ctypes.c_int),
        ("cookie", ctypes.c_uint),
        ("data", ctypes.c_void_p),
    ]


class XEvent(ctypes.Union):
    """LP64 X11 XEvent union (192 bytes)."""

    _fields_ = [
        ("type", ctypes.c_int),
        ("xcookie", XGenericEventCookie),
        ("pad", ctypes.c_long * 24),
    ]


class XIEventMask(ctypes.Structure):
    """LP64 XInput2 XIEventMask layout."""

    _fields_ = [
        ("deviceid", ctypes.c_int),
        ("mask_len", ctypes.c_int),
        ("mask", ctypes.POINTER(ctypes.c_ubyte)),
    ]


class XIValuatorState(ctypes.Structure):
    """LP64 XInput2 XIValuatorState layout."""

    _fields_ = [
        ("mask_len", ctypes.c_int),
        ("mask", ctypes.POINTER(ctypes.c_ubyte)),
        ("values", ctypes.POINTER(ctypes.c_double)),
    ]


class XIRawEvent(ctypes.Structure):
    """LP64 XInput2 XIRawEvent layout."""

    _fields_ = [
        ("type", ctypes.c_int),
        ("serial", ctypes.c_ulong),
        ("send_event", ctypes.c_int),
        ("display", ctypes.c_void_p),
        ("extension", ctypes.c_int),
        ("evtype", ctypes.c_int),
        ("time", ctypes.c_ulong),
        ("deviceid", ctypes.c_int),
        ("sourceid", ctypes.c_int),
        ("detail", ctypes.c_int),
        ("flags", ctypes.c_int),
        ("valuators", XIValuatorState),
        ("raw_values", ctypes.POINTER(ctypes.c_double)),
    ]


class XIAnyClassInfo(ctypes.Structure):
    """LP64 XInput2 XIAnyClassInfo header."""

    _fields_ = [
        ("type", ctypes.c_int),
        ("sourceid", ctypes.c_int),
    ]


class XIDeviceInfo(ctypes.Structure):
    """LP64 XInput2 XIDeviceInfo layout."""

    _fields_ = [
        ("deviceid", ctypes.c_int),
        ("name", ctypes.c_char_p),
        ("use", ctypes.c_int),
        ("attachment", ctypes.c_int),
        ("enabled", ctypes.c_int),
        ("num_classes", ctypes.c_int),
        ("classes", ctypes.POINTER(ctypes.POINTER(XIAnyClassInfo))),
    ]


def classify_x11_device(name: str, use: int | None = None) -> DeviceClass:
    """Classify an XInput2 device name (and optional XI use enum) into a coarse DeviceClass."""
    if use in (_XI_MASTER_KEYBOARD, _XI_SLAVE_KEYBOARD):
        return DeviceClass.KEYBOARD

    lowered = name.lower()
    if any(token in lowered for token in _TOUCHPAD_KEYWORDS):
        return DeviceClass.TOUCHPAD
    if any(token in lowered for token in _KEYBOARD_KEYWORDS):
        return DeviceClass.KEYBOARD
    if any(token in lowered for token in _MOUSE_KEYWORDS):
        return DeviceClass.MOUSE
    if use in (_XI_MASTER_POINTER, _XI_SLAVE_POINTER):
        return DeviceClass.MOUSE
    return DeviceClass.UNKNOWN


def classify_x11_keysym(keysym: int) -> KeyClass:
    """Map an X11 keysym strictly to one of the three coarse KeyClass categories."""
    if keysym in _MODIFIER_KEYSYMS:
        return KeyClass.MODIFIER
    if keysym in _NAVIGATION_KEYSYMS:
        return KeyClass.NAVIGATION
    return KeyClass.CHARACTER


def _xi_set_mask(buf: ctypes.Array, event: int) -> None:
    buf[event >> 3] |= 1 << (event & 7)


def _extract_xy_deltas(raw_event: XIRawEvent) -> tuple[float, float] | None:
    mask_len = raw_event.valuators.mask_len
    mask_ptr = raw_event.valuators.mask
    vals_ptr = raw_event.raw_values if raw_event.raw_values else raw_event.valuators.values
    if mask_len <= 0 or not mask_ptr or not vals_ptr:
        return None

    first_byte = mask_ptr[0]
    has_x = bool(first_byte & 0x01)
    has_y = bool(first_byte & 0x02)
    if not has_x and not has_y:
        return None

    dx = float(vals_ptr[0]) if has_x else 0.0
    dy = float(vals_ptr[1 if has_x else 0]) if has_y else 0.0
    if not (math.isfinite(dx) and math.isfinite(dy)):
        return None
    if dx == 0.0 and dy == 0.0:
        return None
    return dx, dy


class LinuxX11ScreenLocker:
    """Locks the Linux desktop session by trying known screen lockers in priority order."""

    def __init__(
        self,
        runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        commands: Sequence[Sequence[str]] = DEFAULT_LINUX_LOCK_COMMANDS,
        timeout_seconds: float = _LOCK_TIMEOUT_SECONDS,
    ) -> None:
        self._runner = runner
        self._commands = tuple(tuple(cmd) for cmd in commands)
        self._timeout_seconds = timeout_seconds

    def lock(self) -> None:
        failures: list[str] = []
        for cmd in self._commands:
            cmd_list = list(cmd)
            try:
                result = self._runner(
                    cmd_list,
                    timeout=self._timeout_seconds,
                    capture_output=True,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                failures.append(f"{cmd_list[0]} ({type(exc).__name__})")
                continue

            if result.returncode == 0:
                return
            failures.append(f"{cmd_list[0]} (exit {result.returncode})")

        detail = ", ".join(failures) if failures else "no commands configured"
        raise ScreenLockError(f"All Linux screen lock commands failed: {detail}")


def _select_xi_events(xi, display: int, root: int) -> None:
    """Register hierarchy events on XIAllDevices and raw input events on XIAllMasterDevices."""
    hierarchy_mask_buf = (ctypes.c_ubyte * _XI_MASK_LEN)()
    _xi_set_mask(hierarchy_mask_buf, _XI_HIERARCHY_CHANGED)

    raw_mask_buf = (ctypes.c_ubyte * _XI_MASK_LEN)()
    for evtype in (
        _XI_RAW_KEY_PRESS,
        _XI_RAW_KEY_RELEASE,
        _XI_RAW_BUTTON_PRESS,
        _XI_RAW_BUTTON_RELEASE,
        _XI_RAW_MOTION,
    ):
        _xi_set_mask(raw_mask_buf, evtype)

    masks = (XIEventMask * 2)()
    masks[0].deviceid = _XI_ALL_DEVICES
    masks[0].mask_len = _XI_MASK_LEN
    masks[0].mask = ctypes.cast(hierarchy_mask_buf, ctypes.POINTER(ctypes.c_ubyte))
    masks[1].deviceid = _XI_ALL_MASTER_DEVICES
    masks[1].mask_len = _XI_MASK_LEN
    masks[1].mask = ctypes.cast(raw_mask_buf, ctypes.POINTER(ctypes.c_ubyte))

    if xi.XISelectEvents(display, root, masks, 2) != _SUCCESS:
        raise RuntimeError("XISelectEvents failed for XInput2 event masks")


def _configure_x11_signatures(x11: ctypes.CDLL, xi: ctypes.CDLL) -> None:
    x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
    x11.XCloseDisplay.restype = ctypes.c_int
    x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
    x11.XDefaultRootWindow.restype = ctypes.c_ulong
    x11.XQueryExtension.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    x11.XQueryExtension.restype = ctypes.c_int
    x11.XConnectionNumber.argtypes = [ctypes.c_void_p]
    x11.XConnectionNumber.restype = ctypes.c_int
    x11.XPending.argtypes = [ctypes.c_void_p]
    x11.XPending.restype = ctypes.c_int
    x11.XNextEvent.argtypes = [ctypes.c_void_p, ctypes.POINTER(XEvent)]
    x11.XNextEvent.restype = ctypes.c_int
    x11.XGetEventData.argtypes = [ctypes.c_void_p, ctypes.POINTER(XGenericEventCookie)]
    x11.XGetEventData.restype = ctypes.c_int
    x11.XFreeEventData.argtypes = [ctypes.c_void_p, ctypes.POINTER(XGenericEventCookie)]
    x11.XFreeEventData.restype = None
    x11.XFlush.argtypes = [ctypes.c_void_p]
    x11.XFlush.restype = ctypes.c_int
    x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
    x11.XSync.restype = ctypes.c_int
    x11.XkbKeycodeToKeysym.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ubyte,
        ctypes.c_uint,
        ctypes.c_uint,
    ]
    x11.XkbKeycodeToKeysym.restype = ctypes.c_ulong

    xi.XIQueryVersion.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    xi.XIQueryVersion.restype = ctypes.c_int
    xi.XIQueryDevice.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    xi.XIQueryDevice.restype = ctypes.POINTER(XIDeviceInfo)
    xi.XIFreeDeviceInfo.argtypes = [ctypes.POINTER(XIDeviceInfo)]
    xi.XIFreeDeviceInfo.restype = None
    xi.XISelectEvents.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.POINTER(XIEventMask),
        ctypes.c_int,
    ]
    xi.XISelectEvents.restype = ctypes.c_int


class LinuxX11InputCapture:
    """Captures per-device timing-only input events on Linux via XInput2 raw events."""

    def __init__(self, device_salt: str) -> None:
        self._device_salt = device_salt
        self._session_xor = 0
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._start_error: Exception | None = None
        self._last_error: Exception | None = None
        self._thread: threading.Thread | None = None
        self._event_queue: queue.Queue[RawInputEvent] | None = None

    @property
    def last_error(self) -> Exception | None:
        """Return the last exception captured inside the background X11 loop, if any."""
        return self._last_error

    def start(self, event_queue: queue.Queue[RawInputEvent]) -> None:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("LinuxX11InputCapture is already running")

        try:
            x11 = ctypes.CDLL("libX11.so.6")
            xi = ctypes.CDLL("libXi.so.6")
        except OSError as exc:
            raise RuntimeError(f"Failed to load X11/XInput2 libraries: {exc}") from exc

        _configure_x11_signatures(x11, xi)

        self._session_xor = secrets.randbits(31) | 1
        self._event_queue = event_queue
        self._stop_event.clear()
        self._ready_event.clear()
        self._start_error = None
        self._last_error = None

        self._thread = threading.Thread(
            target=self._run_loop,
            args=(x11, xi),
            name="bplock-x11-capture",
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
            raise RuntimeError("Timed out initializing Linux XInput2 capture")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._event_queue = None

    def _query_device_map(
        self,
        xi: ctypes.CDLL,
        display: int,
    ) -> dict[int, tuple[str, DeviceClass]]:
        device_map: dict[int, tuple[str, DeviceClass]] = {}
        count = ctypes.c_int(0)
        info_ptr = xi.XIQueryDevice(display, _XI_ALL_DEVICES, ctypes.byref(count))
        if not info_ptr:
            return device_map
        try:
            for idx in range(count.value):
                info = info_ptr[idx]
                raw_name = info.name.decode("utf-8", errors="replace") if info.name else "unknown"
                hashed_id = hash_device_id(f"x11:{raw_name}:{info.use}", self._device_salt)
                device_class = classify_x11_device(raw_name, use=info.use)
                device_map[int(info.deviceid)] = (hashed_id, device_class)
        finally:
            xi.XIFreeDeviceInfo(info_ptr)
        return device_map

    def _lookup_device(
        self,
        device_map: dict[int, tuple[str, DeviceClass]],
        source_id: int,
        fallback_class: DeviceClass,
    ) -> tuple[str, DeviceClass]:
        entry = device_map.get(source_id)
        if entry is not None:
            return entry
        hashed_id = hash_device_id(f"x11:unknown:{source_id}", self._device_salt)
        return hashed_id, fallback_class

    def _run_loop(self, x11: ctypes.CDLL, xi: ctypes.CDLL) -> None:
        display = None
        try:
            display = x11.XOpenDisplay(None)
            if not display:
                raise RuntimeError("XOpenDisplay returned NULL (is DISPLAY set?)")

            xi_opcode = ctypes.c_int(0)
            first_event = ctypes.c_int(0)
            first_error = ctypes.c_int(0)
            if not x11.XQueryExtension(
                display,
                b"XInputExtension",
                ctypes.byref(xi_opcode),
                ctypes.byref(first_event),
                ctypes.byref(first_error),
            ):
                raise RuntimeError("XInputExtension is not available on this X server")

            major = ctypes.c_int(2)
            minor = ctypes.c_int(2)
            status = xi.XIQueryVersion(display, ctypes.byref(major), ctypes.byref(minor))
            if status != _SUCCESS or major.value < 2:
                raise RuntimeError(f"XInput2 is unavailable (status={status}, version={major.value}.{minor.value})")

            root = x11.XDefaultRootWindow(display)
            _select_xi_events(xi, display, root)
            x11.XSync(display, 0)

            device_map = self._query_device_map(xi, display)
            xfd = x11.XConnectionNumber(display)
            event_queue = self._event_queue
            opcode = xi_opcode.value
            self._ready_event.set()

            event = XEvent()
            while not self._stop_event.is_set():
                while x11.XPending(display) > 0:
                    x11.XNextEvent(display, ctypes.byref(event))
                    if event.type != _GENERIC_EVENT:
                        continue
                    if event.xcookie.extension != opcode:
                        continue
                    if not x11.XGetEventData(display, ctypes.byref(event.xcookie)):
                        continue
                    try:
                        if event.xcookie.evtype == _XI_HIERARCHY_CHANGED:
                            device_map = self._query_device_map(xi, display)
                            continue
                        if event_queue is None or not event.xcookie.data:
                            continue
                        self._handle_raw_event(x11, display, device_map, event_queue, event.xcookie)
                    finally:
                        x11.XFreeEventData(display, ctypes.byref(event.xcookie))

                try:
                    select.select([xfd], [], [], 0.05)
                except (OSError, ValueError):
                    break
        except Exception as exc:
            self._last_error = exc
            if not self._ready_event.is_set():
                self._start_error = exc
                self._ready_event.set()
            else:
                _logger.exception("Linux XInput2 capture loop failed")
        finally:
            if display:
                x11.XCloseDisplay(display)

    def _handle_raw_event(
        self,
        x11: ctypes.CDLL,
        display: int,
        device_map: dict[int, tuple[str, DeviceClass]],
        event_queue: queue.Queue[RawInputEvent],
        cookie: XGenericEventCookie,
    ) -> None:
        raw = ctypes.cast(cookie.data, ctypes.POINTER(XIRawEvent)).contents
        evtype = cookie.evtype
        ts = time.monotonic()

        if evtype in (_XI_RAW_KEY_PRESS, _XI_RAW_KEY_RELEASE):
            if evtype == _XI_RAW_KEY_PRESS and (raw.flags & _XI_KEY_REPEAT):
                return
            keycode = raw.detail
            if not (0 <= keycode <= 255):
                return
            keysym = int(x11.XkbKeycodeToKeysym(display, keycode, 0, 0))
            key_class = classify_x11_keysym(keysym)
            del keysym
            device_id, device_class = self._lookup_device(
                device_map,
                raw.sourceid,
                DeviceClass.KEYBOARD,
            )
            kind = EventKind.KEY_DOWN if evtype == _XI_RAW_KEY_PRESS else EventKind.KEY_UP
            enqueue_event_nowait(
                event_queue,
                RawInputEvent(
                    timestamp=ts,
                    modality=Modality.KEYBOARD,
                    device_id=device_id,
                    device_class=device_class,
                    kind=kind,
                    ephemeral_key_token=keycode ^ self._session_xor,
                    key_class=key_class,
                ),
            )
            return

        if evtype == _XI_RAW_MOTION:
            deltas = _extract_xy_deltas(raw)
            if deltas is None:
                return
            dx, dy = deltas
            device_id, device_class = self._lookup_device(
                device_map,
                raw.sourceid,
                DeviceClass.UNKNOWN,
            )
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
            return

        if evtype in (_XI_RAW_BUTTON_PRESS, _XI_RAW_BUTTON_RELEASE):
            button = raw.detail
            device_id, device_class = self._lookup_device(
                device_map,
                raw.sourceid,
                DeviceClass.UNKNOWN,
            )
            if button in _SCROLL_BUTTONS:
                if evtype == _XI_RAW_BUTTON_PRESS:
                    scroll_delta = 1.0 if button in (4, 6) else -1.0
                    enqueue_event_nowait(
                        event_queue,
                        RawInputEvent(
                            timestamp=ts,
                            modality=Modality.POINTER,
                            device_id=device_id,
                            device_class=device_class,
                            kind=EventKind.SCROLL,
                            scroll_delta=scroll_delta,
                        ),
                    )
                return

            kind = EventKind.BUTTON_DOWN if evtype == _XI_RAW_BUTTON_PRESS else EventKind.BUTTON_UP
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
