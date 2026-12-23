"""Factory selecting the PlatformAdapter for the target operating system."""

import sys

from bplock.platform.base import PlatformAdapter
from bplock.platform.linux_x11 import LinuxX11InputCapture, LinuxX11ScreenLocker
from bplock.platform.windows import WindowsRawInputCapture, WindowsScreenLocker


def create_platform_adapter(
    device_salt: str,
    platform_name: str | None = None,
) -> PlatformAdapter:
    """Create the PlatformAdapter matching platform_name (or sys.platform)."""
    plat = sys.platform if platform_name is None else platform_name

    if plat.startswith("linux"):
        return PlatformAdapter(
            platform_name="linux",
            capture=LinuxX11InputCapture(device_salt=device_salt),
            locker=LinuxX11ScreenLocker(),
        )
    if plat.startswith("win"):
        return PlatformAdapter(
            platform_name="win32",
            capture=WindowsRawInputCapture(device_salt=device_salt),
            locker=WindowsScreenLocker(),
        )

    raise NotImplementedError(f"Unsupported platform: {plat!r}")
