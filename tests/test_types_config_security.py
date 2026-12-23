from pathlib import Path
import dataclasses
import os
import stat
from bplock.types import (
    DeviceClass, DeviceKey, EventKind, FeatureWindow, KeyClass,
    Modality, ProtectionState, RawInputEvent, SensitivityPreset,
)
from bplock.config import AppConfig, PRESET_THRESHOLDS, resolve_data_dir
from bplock.security import hash_device_id, hash_pin, verify_pin


def test_raw_input_event_schema_forbids_raw_text_fields():
    field_names = {f.name for f in dataclasses.fields(RawInputEvent)}
    forbidden = {"char", "character", "key_char", "key_name", "text", "scancode", "window_title"}
    assert field_names.isdisjoint(forbidden)


def test_preset_thresholds_are_ordered_and_bounded():
    for preset in SensitivityPreset:
        t = PRESET_THRESHOLDS[preset]
        assert 0.0 < t.t_safe < t.t_warn < t.t_lock < 1.0
    assert PRESET_THRESHOLDS[SensitivityPreset.STRICT].t_lock < PRESET_THRESHOLDS[SensitivityPreset.BALANCED].t_lock
    assert PRESET_THRESHOLDS[SensitivityPreset.BALANCED].t_lock < PRESET_THRESHOLDS[SensitivityPreset.RELAXED].t_lock


def test_resolve_data_dir_cross_platform():
    win_dir = resolve_data_dir("win32", {"APPDATA": r"C:\Users\Alice\AppData\Roaming"})
    assert str(win_dir).endswith("bplock")
    assert "AppData" in str(win_dir)
    linux_dir = resolve_data_dir("linux", {"HOME": "/home/alice", "XDG_DATA_HOME": "/home/alice/.local/share"})
    assert linux_dir == Path("/home/alice/.local/share/bplock")


def test_pin_hash_verify_and_salting():
    h1 = hash_pin("4829")
    h2 = hash_pin("4829")
    assert h1 != h2
    assert "4829" not in h1
    assert verify_pin("4829", h1) is True
    assert verify_pin("0000", h1) is False
    assert verify_pin("4829", "malformed-hash") is False


def test_device_id_hashing_is_deterministic_and_anonymous():
    raw_serial = r"\\?\HID#VID_046D&PID_C52B#SN99887766"
    d1 = hash_device_id(raw_serial, "salt-a")
    d2 = hash_device_id(raw_serial, "salt-a")
    d3 = hash_device_id(raw_serial, "salt-b")
    assert d1 == d2
    assert d1 != d3
    assert "SN99887766" not in d1
    assert len(d1) == 16


def test_app_config_json_round_trip(tmp_path: Path):
    cfg = AppConfig(data_dir=tmp_path, pin_hash=hash_pin("1234"), sensitivity=SensitivityPreset.STRICT)
    path = tmp_path / "config.json"
    cfg.save(path)
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    loaded = AppConfig.load(path)
    assert loaded.sensitivity == SensitivityPreset.STRICT
    assert loaded.pin_hash == cfg.pin_hash
    assert loaded.cooldown_seconds == 600


def test_app_config_save_creates_owner_only_dirs_and_replaces_atomically(tmp_path: Path, monkeypatch):
    orig_tmp_mode = stat.S_IMODE(tmp_path.stat().st_mode)
    path = tmp_path / "nested" / "sub" / "config.json"
    cfg1 = AppConfig(data_dir=tmp_path, pin_hash=hash_pin("1111"), sensitivity=SensitivityPreset.RELAXED)
    cfg1.save(path)
    if os.name == "posix":
        assert stat.S_IMODE(tmp_path.stat().st_mode) == orig_tmp_mode
        assert stat.S_IMODE((tmp_path / "nested").stat().st_mode) == 0o700
        assert stat.S_IMODE((tmp_path / "nested" / "sub").stat().st_mode) == 0o700
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

    replace_calls: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replace_calls.append((Path(src), Path(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    cfg2 = AppConfig(data_dir=tmp_path, pin_hash=hash_pin("2222"), sensitivity=SensitivityPreset.STRICT)
    cfg2.save(path)

    assert len(replace_calls) == 1
    src, dst = replace_calls[0]
    assert dst == path
    assert src != path
    assert src.parent == path.parent
    assert list(path.parent.glob("*.tmp")) == []
    loaded = AppConfig.load(path)
    assert loaded.sensitivity == SensitivityPreset.STRICT
    assert loaded.pin_hash == cfg2.pin_hash
