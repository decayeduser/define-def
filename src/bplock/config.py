"""Application configuration, sensitivity presets, and cross-platform data directory resolution."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path, PureWindowsPath
import secrets
import sys

from bplock.types import SensitivityPreset, SensitivityThresholds


PRESET_THRESHOLDS: dict[SensitivityPreset, SensitivityThresholds] = {
    SensitivityPreset.RELAXED: SensitivityThresholds(t_safe=0.45, t_warn=0.85, t_lock=0.96),
    SensitivityPreset.BALANCED: SensitivityThresholds(t_safe=0.40, t_warn=0.78, t_lock=0.93),
    SensitivityPreset.STRICT: SensitivityThresholds(t_safe=0.35, t_warn=0.70, t_lock=0.88),
}


def resolve_data_dir(
    platform_name: str | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve the per-user local data directory for Windows or POSIX platforms."""
    plat = sys.platform if platform_name is None else platform_name
    env_map = os.environ if env is None else env

    if plat.startswith("win"):
        base = env_map.get("APPDATA") or env_map.get("LOCALAPPDATA") or env_map.get("USERPROFILE")
        if base:
            win_path = PureWindowsPath(base) / "bplock"
            return Path(win_path) if os.name == "nt" else win_path  # type: ignore[return-value]
        return Path.home() / "AppData" / "Roaming" / "bplock"

    xdg_data = env_map.get("XDG_DATA_HOME")
    if xdg_data:
        return Path(xdg_data) / "bplock"

    home = env_map.get("HOME")
    base_home = Path(home) if home else Path.home()
    return base_home / ".local" / "share" / "bplock"


@dataclass
class AppConfig:
    """Persistent configuration and operational thresholds for bplock."""

    data_dir: Path = field(default_factory=resolve_data_dir)
    pin_hash: str = ""
    device_salt: str = field(default_factory=lambda: secrets.token_hex(16))
    sensitivity: SensitivityPreset = SensitivityPreset.BALANCED
    engine_id: str = "fast_ml"
    cooldown_seconds: int = 600
    challenge_timeout_seconds: int = 10
    new_device_timeout_seconds: int = 15
    max_pin_attempts: int = 3
    grace_reset_seconds: int = 60
    delayed_commit_seconds: int = 300
    archive_cap_per_device: int = 2000
    fast_ml_min_windows: int = 100
    deep_nn_min_windows: int = 400
    window_seconds: float = 15.0
    idle_gap_cap_seconds: float = 5.0

    def save(self, path: Path) -> None:
        """Persist configuration as JSON with owner-only (0o600) permissions on POSIX."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        payload["data_dir"] = str(self.data_dir)
        payload["sensitivity"] = self.sensitivity.value
        serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"

        if os.name == "posix":
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
            os.chmod(path, 0o600)
        else:
            path.write_text(serialized, encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "AppConfig":
        """Load configuration from a JSON file created by save()."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            data_dir=Path(raw["data_dir"]) if "data_dir" in raw else resolve_data_dir(),
            pin_hash=str(raw.get("pin_hash", "")),
            device_salt=str(raw.get("device_salt") or secrets.token_hex(16)),
            sensitivity=SensitivityPreset(raw.get("sensitivity", SensitivityPreset.BALANCED)),
            engine_id=str(raw.get("engine_id", "fast_ml")),
            cooldown_seconds=int(raw.get("cooldown_seconds", 600)),
            challenge_timeout_seconds=int(raw.get("challenge_timeout_seconds", 10)),
            new_device_timeout_seconds=int(raw.get("new_device_timeout_seconds", 15)),
            max_pin_attempts=int(raw.get("max_pin_attempts", 3)),
            grace_reset_seconds=int(raw.get("grace_reset_seconds", 60)),
            delayed_commit_seconds=int(raw.get("delayed_commit_seconds", 300)),
            archive_cap_per_device=int(raw.get("archive_cap_per_device", 2000)),
            fast_ml_min_windows=int(raw.get("fast_ml_min_windows", 100)),
            deep_nn_min_windows=int(raw.get("deep_nn_min_windows", 400)),
            window_seconds=float(raw.get("window_seconds", 15.0)),
            idle_gap_cap_seconds=float(raw.get("idle_gap_cap_seconds", 5.0)),
        )
