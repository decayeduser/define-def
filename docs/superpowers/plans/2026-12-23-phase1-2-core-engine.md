# Behavioral PC Lock — Phase 1 & 2 (Core Engine & Fast ML) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the cross-platform (Linux X11 + Windows), per-device, timing-only behavioral capture pipeline, anti-poisoning local archive, Fast Anomaly ML engine, dynamic 3-zone + 10-minute cooldown state machine, and offline evaluation harness.

**Architecture:** OS-specific per-device capture (Linux XInput2, Windows Win32 Raw Input) and screen lockers sit behind a thin `PlatformAdapter` feeding a non-blocking queue into a pure-Python `FeatureExtractor` partitioned by `(modality, device_id)`. Aggregated numeric windows flow into a pluggable `BehaviorDetector` (`fast_ml` first, with `DetectorRegistry` ready for Phase 4 `deep_nn`), a deterministic clock-injected `ProtectionStateMachine`, and an owner-only SQLite `FeatureArchive` guarded by a 5-minute `DelayedCommitBuffer`.

**Tech Stack:** Python 3.12+, `numpy`, `scikit-learn`, `joblib`, `sqlite3` (stdlib), `ctypes` (Win32 Raw Input / `LockWorkStation` & Linux `libX11`/`libXi`), `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-23-behavioral-pc-lock-design.md`

## Global Constraints

- **Python floor:** Python 3.12+; zero heavy deep-learning dependencies in Phases 1–2 (`numpy`, `scikit-learn`, `joblib` only).
- **Strict timing-only privacy:** Zero characters, key names, scan codes, typed strings, device serial numbers, or window titles persisted to disk or emitted to logs. Transient in-memory capture may use only 3 coarse anonymous key classes (`modifier`, `navigation`, `character`) and an ephemeral per-session token to pair key-down/key-up.
- **Per-device separation in v1:** Input events and models are keyed by `(modality, device_id)` using Win32 Raw Input (`WM_INPUT`) on Windows and XInput2 (`libXi`) on Linux X11; `device_id` is an anonymous salted hash.
- **Non-blocking OS callbacks:** OS input listeners never run ML math or disk I/O inside capture callbacks; they only push compact structs onto a bounded queue.
- **Dynamic 3-zone lock & 10-minute cooldown:** `s < T_warn` silently moves on; `T_warn <= s < T_lock` opens 10s `CHALLENGE_POPUP` (3 PIN attempts, 60s grace reset on valid PIN); `s >= T_lock` triggers instant OS lock. Single-modality instant lock requires 1 extra consecutive anomalous window beyond dual-modality. Any lock triggers a 600s wall-clock `COOLDOWN`.
- **Dry-Run first onboarding:** Initial `LEARNING` transitions into `DRY_RUN_WATCHING` (never straight to live locking) once both primary pointer and primary keyboard reach `fast_ml_min_windows` (default 100 each). Disarming back to Dry-Run once armed requires verified PIN.
- **Anti-poisoning archive:** Safe windows (`s < T_safe`) enter a 300s delayed commit buffer discarded on any challenge, new-device prompt, lock, or Guest pause; rolling cap 2,000 windows per `(modality, device_id)`; owner-only file permissions (`0600` on POSIX).
- **`Balanced` offline targets:** 0 false instant locks on held-out owner test sessions, <= 1.0 false countdown popup per 8h workday, >= 80% outsider catch rate within 60–90s.

## Review Focus

1. **OS key auto-repeat flood (holding Backspace/arrows):** Repeated `KEY_DOWN` events for an already-held ephemeral key token must be deduplicated until its matching `KEY_UP`, never corrupting hold-time or flight-time statistics (pinned in Task 2).
2. **System sleep / long pause mid-window or during 10-min cooldown:** Inter-event gaps exceeding `idle_gap_cap_seconds` (5.0s) must be excluded from kinematic/flight stats rather than blowing up window variance, and `COOLDOWN` expiration must use wall-clock elapsed time so waking after >10 minutes resumes `WATCHING` cleanly (pinned in Tasks 2 & 6).
3. **Zero-variance / degenerate feature columns during training or live scoring:** Constant columns (`IQR == 0`) or extreme outliers must never cause `NaN`/`Inf` scores or crash `FastMLDetector`; `score()` must always return a finite float in `[0.0, 1.0]` (pinned in Task 5).
4. **Rapid multi-device interleaving & accidental touchpad palm brush:** Events from different `device_id`s must never leak across kinematic delta calculations, and a stray palm tap (<5 events in 3s) on an untrained device while armed must not trigger `NEW_DEVICE_PROMPT` (pinned in Tasks 2 & 6).
5. **Silent OS lock failure on Linux desktops:** `LinuxX11ScreenLocker` must verify exit code `== 0` and fall back across desktop locker commands before raising `ScreenLockError`; if OS lock raises `ScreenLockError`, `ProtectionStateMachine` must NOT silently enter 10-minute `COOLDOWN` (pinned in Tasks 4 & 6).

---

## File Structure

- `pyproject.toml`, `.gitignore` — package config (`bplock`), dependencies, pytest setup.
- `src/bplock/__init__.py` — package version.
- `src/bplock/types.py` — enums, `RawInputEvent`, `DeviceKey`, `FeatureWindow`, `DetectionResult`, `ProtectionState`, `SensitivityPreset`, `SensitivityThresholds`.
- `src/bplock/config.py` — `AppConfig`, `PRESET_THRESHOLDS`, cross-platform `resolve_data_dir`.
- `src/bplock/security.py` — salted PBKDF2-HMAC-SHA256 PIN hashing/verification and anonymous HMAC-SHA256 `hash_device_id`.
- `src/bplock/features/extractor.py` — `FeatureExtractor` (per-device transient buffers, auto-repeat dedup, idle gap cap, 12 keyboard + 12 pointer timing features).
- `src/bplock/storage/archive.py` — `FeatureArchive` (SQLite, `0600` perms, 2,000-window FIFO cap, device approval table) and `DelayedCommitBuffer` (300s staging + rollback).
- `src/bplock/platform/base.py` — `InputCapture`, `ScreenLocker`, `PlatformAdapter`, `ScreenLockError`.
- `src/bplock/platform/linux_x11.py` — XInput2 (`libX11`/`libXi`) per-device capture + fallback locker + pure classifier helpers.
- `src/bplock/platform/windows.py` — Win32 Raw Input (`WM_INPUT`) per-device capture + `LockWorkStation` + pure classifier helpers.
- `src/bplock/platform/factory.py` — `create_platform_adapter`.
- `src/bplock/cli_record.py` — headless CLI recorder (`--record`, `--test-lock`).
- `src/bplock/ml/base.py` — `BehaviorDetector` protocol and `DetectorMetadata`.
- `src/bplock/ml/calibration.py` — `QuantileCalibrator` mapping raw scores to `[0.0, 1.0]`.
- `src/bplock/ml/fast_ml.py` — `FastMLDetector` (`RobustScaler` + `IsolationForest` + `QuantileCalibrator`, versioned persistence).
- `src/bplock/ml/registry.py` — `DetectorRegistry` (`fast_ml` registered; extensible for Phase 4 `deep_nn`).
- `src/bplock/engine/state_machine.py` — pure deterministic `ProtectionStateMachine` and `EngineAction` union.
- `src/bplock/engine/orchestrator.py` — `ProtectionOrchestrator` connecting adapter queue, extractor, detectors, archive, buffer, locker, and state machine.
- `src/bplock/eval/harness.py` & `scripts/evaluate_sessions.py` — offline owner-vs-outsider evaluation harness and CLI runner.

---

### Task 1: Project Scaffolding, Domain Types, Config & Security Primitives

**Files:**
- Create: `pyproject.toml`, `.gitignore`
- Create: `src/bplock/__init__.py`, `src/bplock/types.py`, `src/bplock/config.py`, `src/bplock/security.py`
- Test: `tests/test_types_config_security.py`

**Interfaces:**
- Consumes: none (foundation task).
- Produces:
  - `Modality`, `DeviceClass`, `KeyClass`, `EventKind`, `ProtectionState`, `SensitivityPreset` (`StrEnum`s in `bplock.types`)
  - `DeviceKey(NamedTuple): modality: Modality; device_id: str`
  - `RawInputEvent`, `FeatureWindow`, `DetectionResult`, `SensitivityThresholds` (frozen dataclasses in `bplock.types`)
  - `PRESET_THRESHOLDS: dict[SensitivityPreset, SensitivityThresholds]` and `AppConfig` dataclass (`save(path: Path) -> None`, `load(cls, path: Path) -> AppConfig`) + `resolve_data_dir(platform_name: str | None = None, env: Mapping[str, str] | None = None) -> Path` in `bplock.config`
  - `hash_pin(pin: str, salt: bytes | None = None) -> str`, `verify_pin(pin: str, stored_hash: str) -> bool`, `hash_device_id(raw_os_identifier: str, salt: str) -> str` in `bplock.security`

- [ ] **Step 1: Initialize git repo, virtual environment, and `pyproject.toml`**

Initialize git in the workspace (committing the existing spec and roadmap docs first), create `.gitignore` (`.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `dist/`, `build/`), write `pyproject.toml` for `bplock` (`requires-python = ">=3.12"`, runtime deps `numpy`, `scikit-learn`, `joblib`, dev dep `pytest`, `src` layout), create `.venv`, and install editable with dev deps:

Run: `git init && python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"`
Expected: editable install succeeds and `.venv/bin/pytest --version` exits 0.

- [ ] **Step 2: Write the failing tests for domain types, config resolution, and PIN/device hashing**

Create `tests/test_types_config_security.py`:

```python
from pathlib import Path
import dataclasses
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
    loaded = AppConfig.load(path)
    assert loaded.sensitivity == SensitivityPreset.STRICT
    assert loaded.pin_hash == cfg.pin_hash
    assert loaded.cooldown_seconds == 600
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_types_config_security.py -v`
Expected: FAIL with `ModuleNotFoundError` for `bplock.types`.

- [ ] **Step 4: Implement `src/bplock/__init__.py`, `types.py`, `config.py`, and `security.py`**

- In `src/bplock/types.py`, define the enums and frozen dataclasses matching the exact names in **Interfaces**. `RawInputEvent` fields: `timestamp: float`, `modality: Modality`, `device_id: str`, `device_class: DeviceClass`, `kind: EventKind`, `ephemeral_key_token: int | None = None`, `key_class: KeyClass | None = None`, `dx: float = 0.0`, `dy: float = 0.0`, `button: int = 0`, `scroll_delta: float = 0.0`.
- In `src/bplock/config.py`, define `PRESET_THRESHOLDS` (`RELAXED: (0.45, 0.85, 0.96)`, `BALANCED: (0.40, 0.78, 0.93)`, `STRICT: (0.35, 0.70, 0.88)`), `AppConfig` with all Global Constraints defaults (`cooldown_seconds=600`, `challenge_timeout_seconds=10`, `new_device_timeout_seconds=15`, `max_pin_attempts=3`, `grace_reset_seconds=60`, `delayed_commit_seconds=300`, `archive_cap_per_device=2000`, `fast_ml_min_windows=100`, `deep_nn_min_windows=400`, `window_seconds=15.0`, `idle_gap_cap_seconds=5.0`) plus JSON `save(path)`/`load(path)` with `0o600` POSIX permissions, and `resolve_data_dir(...) -> Path` (using `PureWindowsPath`/`Path` cleanly so Windows paths work when tested on Linux).
- In `src/bplock/security.py`, implement `hash_pin` using `hashlib.pbkdf2_hmac("sha256", ..., iterations=200_000)` with 16 random salt bytes (`pbkdf2_sha256$200000$<salt_hex>$<digest_hex>`), `verify_pin` using `hmac.compare_digest` (returning `False` on malformed strings), and `hash_device_id` using `hmac.new(salt.encode(), raw_os_identifier.encode(), "sha256").hexdigest()[:16]`.

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_types_config_security.py -v`
Expected: 6 passed.

- [ ] **Step 6: Commit**

```bash
git add docs/ .gitignore pyproject.toml src/bplock/ tests/test_types_config_security.py
git commit -m "feat: scaffold bplock package with domain types, config, and security primitives"
```

---

### Task 2: Timing-Only Window Aggregator & Per-Device Feature Extractor

**Files:**
- Create: `src/bplock/features/__init__.py`, `src/bplock/features/extractor.py`
- Test: `tests/test_feature_extractor.py`

**Interfaces:**
- Consumes: `DeviceClass`, `DeviceKey`, `EventKind`, `FeatureWindow`, `KeyClass`, `Modality`, `RawInputEvent` from `bplock.types`.
- Produces:
  - `KEYBOARD_FEATURE_NAMES: tuple[str, ...]` (12 features)
  - `POINTER_FEATURE_NAMES: tuple[str, ...]` (12 features)
  - `FeatureExtractor(window_seconds: float = 15.0, idle_gap_cap_seconds: float = 5.0, min_keyboard_events: int = 12, min_pointer_events: int = 25)` with:
    - `push(event: RawInputEvent) -> list[FeatureWindow]`
    - `flush_all(now: float) -> list[FeatureWindow]`
    - `clear() -> None`

- [ ] **Step 1: Write the failing tests (including Review Focus #1, #2, #4 and idle/privacy checks)**

Create `tests/test_feature_extractor.py`:

```python
import math
from bplock.features.extractor import (
    FeatureExtractor, KEYBOARD_FEATURE_NAMES, POINTER_FEATURE_NAMES,
)
from bplock.types import DeviceClass, EventKind, KeyClass, Modality, RawInputEvent


def _kb_press_release(t_down: float, hold: float, token: int, device_id: str = "kb1",
                      key_class: KeyClass = KeyClass.CHARACTER) -> list[RawInputEvent]:
    return [
        RawInputEvent(t_down, Modality.KEYBOARD, device_id, DeviceClass.KEYBOARD,
                      EventKind.KEY_DOWN, ephemeral_key_token=token, key_class=key_class),
        RawInputEvent(t_down + hold, Modality.KEYBOARD, device_id, DeviceClass.KEYBOARD,
                      EventKind.KEY_UP, ephemeral_key_token=token, key_class=key_class),
    ]


def test_keyboard_window_extracts_finite_features_and_skips_idle():
    ex = FeatureExtractor(window_seconds=15.0, min_keyboard_events=6)
    windows = []
    # 8 keystrokes across 16s -> produces 1 window
    for i in range(8):
        for ev in _kb_press_release(100.0 + i * 2.1, 0.09, token=i):
            windows.extend(ex.push(ev))
    assert len(windows) == 1
    w = windows[0]
    assert w.modality == Modality.KEYBOARD
    assert len(w.features) == len(KEYBOARD_FEATURE_NAMES)
    assert all(math.isfinite(x) for x in w.features)
    # Idle window (only 2 keystrokes) produces nothing on flush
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
        ex.push(RawInputEvent(12.0 + r * 0.03, Modality.KEYBOARD, "kb1",
                              DeviceClass.KEYBOARD, EventKind.KEY_DOWN,
                              ephemeral_key_token=99, key_class=KeyClass.NAVIGATION))
    ex.push(RawInputEvent(12.60, Modality.KEYBOARD, "kb1",
                          DeviceClass.KEYBOARD, EventKind.KEY_UP,
                          ephemeral_key_token=99, key_class=KeyClass.NAVIGATION))
    windows = ex.flush_all(30.0)
    assert len(windows) == 1
    hold_median = windows[0].features[0]
    dd_flight_median = windows[0].features[3]
    # Auto-repeats must not pull median down-to-down flight near 0.03s
    assert 0.08 <= hold_median <= 0.25
    assert dd_flight_median >= 0.20


def test_long_pause_or_sleep_gap_does_not_corrupt_window_stats():
    """Review Focus #2: a 3600s sleep gap must be excluded from kinematic/flight stats."""
    ex = FeatureExtractor(window_seconds=4000.0, idle_gap_cap_seconds=5.0, min_pointer_events=6)
    for i in range(6):
        ex.push(RawInputEvent(100.0 + i * 0.05, Modality.POINTER, "m1",
                              DeviceClass.MOUSE, EventKind.POINTER_MOVE, dx=10.0, dy=0.0))
    # Simulate sleep jump of 3600s followed by normal movement
    for i in range(6):
        ex.push(RawInputEvent(3700.0 + i * 0.05, Modality.POINTER, "m1",
                              DeviceClass.MOUSE, EventKind.POINTER_MOVE, dx=10.0, dy=0.0))
    windows = ex.flush_all(4200.0)
    assert len(windows) == 1
    speed_p50 = windows[0].features[0]
    assert 150.0 <= speed_p50 <= 250.0  # ~200 px/s, unaffected by 3600s gap
    assert all(math.isfinite(x) for x in windows[0].features)


def test_events_from_different_devices_never_mix_deltas():
    """Review Focus #4: interleaved touchpad and external mouse stay partitioned."""
    ex = FeatureExtractor(window_seconds=10.0, min_pointer_events=5)
    for i in range(6):
        ex.push(RawInputEvent(10.0 + i * 0.1, Modality.POINTER, "mouse_a",
                              DeviceClass.MOUSE, EventKind.POINTER_MOVE, dx=50.0, dy=0.0))
        ex.push(RawInputEvent(10.05 + i * 0.1, Modality.POINTER, "pad_b",
                              DeviceClass.TOUCHPAD, EventKind.POINTER_MOVE, dx=5.0, dy=0.0))
    windows = {w.device_id: w for w in ex.flush_all(25.0)}
    assert set(windows.keys()) == {"mouse_a", "pad_b"}
    assert windows["mouse_a"].device_class == DeviceClass.MOUSE
    assert windows["pad_b"].device_class == DeviceClass.TOUCHPAD
    assert windows["mouse_a"].features[0] > windows["pad_b"].features[0] * 5.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_feature_extractor.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `FeatureExtractor` in `src/bplock/features/extractor.py`**

Maintain an independent transient buffer per `DeviceKey(modality, device_id)` storing only current-window timestamps, held `ephemeral_key_token -> down_timestamp` map (ignoring duplicate `KEY_DOWN` while token is already held), key class counts, and bounded pointer motion/click/scroll timestamps. Discard raw buffer immediately when flushing a window. Exclude any inter-event `dt <= 0` or `dt > idle_gap_cap_seconds` from velocity, acceleration, jerk, and flight-time statistics. Return 12 finite floats for keyboard (`hold_median`, `hold_iqr`, `hold_std`, `dd_flight_median`, `dd_flight_iqr`, `ud_flight_median`, `ud_flight_iqr`, `burst_rate`, `pause_ratio`, `rollover_ratio`, `modifier_ratio`, `nav_ratio`) and 12 finite floats for pointer (`speed_p50`, `speed_p90`, `accel_p50`, `accel_p90`, `jerk_p90`, `straightness_ratio`, `micro_pause_ratio`, `click_hold_median`, `click_hold_iqr`, `dbl_click_median`, `scroll_rate`, `move_event_rate`), substituting `0.0` safely when a sub-statistic has no samples (e.g., no scrolls in window).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_feature_extractor.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/bplock/features/ tests/test_feature_extractor.py
git commit -m "feat: add per-device timing-only FeatureExtractor with auto-repeat and sleep guards"
```

---

### Task 3: Owner-Only Local Feature Archive & Delayed Safe-Commit Buffer

**Files:**
- Create: `src/bplock/storage/__init__.py`, `src/bplock/storage/archive.py`
- Test: `tests/test_archive_and_buffer.py`

**Interfaces:**
- Consumes: `DeviceClass`, `DeviceKey`, `FeatureWindow`, `Modality` from `bplock.types`.
- Produces:
  - `DeviceRecord(dataclass(frozen=True)): modality: Modality; device_id: str; device_class: DeviceClass; approved: bool; first_seen_bucket: int`
  - `FeatureArchive(db_path: Path, cap_per_device: int = 2000)` with: `add_windows(windows: Sequence[FeatureWindow]) -> int`, `get_windows(key: DeviceKey, limit: int | None = None) -> list[FeatureWindow]`, `count_windows(key: DeviceKey) -> int`, `list_devices() -> list[DeviceRecord]`, `is_device_approved(key: DeviceKey) -> bool`, `set_device_approved(key: DeviceKey, device_class: DeviceClass, approved: bool, now_bucket: int = 0) -> None`, `wipe() -> None`, `close() -> None`
  - `DelayedCommitBuffer(archive: FeatureArchive, delay_seconds: float = 300.0)` with: `stage(window: FeatureWindow, now: float) -> None`, `flush_mature(now: float) -> int`, `discard_all() -> int`, `pending_count() -> int`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_archive_and_buffer.py`:

```python
import os
import stat
from pathlib import Path
from bplock.storage.archive import DelayedCommitBuffer, FeatureArchive
from bplock.types import DeviceClass, DeviceKey, FeatureWindow, Modality


def _win(bucket: int, device_id: str = "kb1", val: float = 1.0) -> FeatureWindow:
    return FeatureWindow(
        timestamp_bucket=bucket,
        modality=Modality.KEYBOARD,
        device_id=device_id,
        device_class=DeviceClass.KEYBOARD,
        event_count=20,
        features=tuple([val] * 12),
    )


def test_archive_creates_owner_only_file_and_enforces_rolling_cap(tmp_path: Path):
    db_path = tmp_path / "bplock.db"
    archive = FeatureArchive(db_path, cap_per_device=5)
    archive.add_windows([_win(i, val=float(i)) for i in range(8)])
    key = DeviceKey(Modality.KEYBOARD, "kb1")
    assert archive.count_windows(key) == 5
    stored = archive.get_windows(key)
    assert [w.timestamp_bucket for w in stored] == [3, 4, 5, 6, 7]
    if os.name == "posix":
        mode = stat.S_IMODE(db_path.stat().st_mode)
        assert mode == 0o600
    archive.close()


def test_archive_stores_only_numeric_vectors_and_device_approval(tmp_path: Path):
    archive = FeatureArchive(tmp_path / "bplock.db")
    key = DeviceKey(Modality.KEYBOARD, "kb1")
    assert archive.is_device_approved(key) is False
    archive.set_device_approved(key, DeviceClass.KEYBOARD, True, now_bucket=100)
    assert archive.is_device_approved(key) is True
    archive.add_windows([_win(100)])
    archive.wipe()
    assert archive.count_windows(key) == 0
    assert archive.list_devices() == []
    archive.close()


def test_delayed_commit_buffer_commits_after_300s_and_rolls_back_on_discard(tmp_path: Path):
    archive = FeatureArchive(tmp_path / "bplock.db")
    buf = DelayedCommitBuffer(archive, delay_seconds=300.0)
    buf.stage(_win(1), now=1000.0)
    buf.stage(_win(2), now=1100.0)
    assert buf.flush_mature(now=1299.0) == 0
    assert buf.flush_mature(now=1300.0) == 1
    assert archive.count_windows(DeviceKey(Modality.KEYBOARD, "kb1")) == 1
    assert buf.pending_count() == 1
    # Intruder event triggers rollback of remaining unmatured window
    assert buf.discard_all() == 1
    assert buf.pending_count() == 0
    assert buf.flush_mature(now=2000.0) == 0
    archive.close()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_archive_and_buffer.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `FeatureArchive` and `DelayedCommitBuffer` in `src/bplock/storage/archive.py`**

Use `sqlite3` with JSON-encoded float arrays in `feature_windows(id, timestamp_bucket, modality, device_id, device_class, event_count, features_json)` and `devices(modality, device_id, device_class, approved, first_seen_bucket, PRIMARY KEY(modality, device_id))`. On POSIX, set parent dir `0o700` (if created) and DB file `0o600`. On `add_windows`, trim oldest rows per `(modality, device_id)` beyond `cap_per_device` inside the same transaction. `DelayedCommitBuffer` holds `(staged_at, FeatureWindow)` tuples in memory and commits mature entries in FIFO order.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_archive_and_buffer.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/bplock/storage/ tests/test_archive_and_buffer.py
git commit -m "feat: add owner-only SQLite FeatureArchive and DelayedCommitBuffer"
```

---

### Task 4: Cross-Platform Per-Device OS Adapters & Headless CLI Recorder

**Files:**
- Create: `src/bplock/platform/__init__.py`, `src/bplock/platform/base.py`, `src/bplock/platform/linux_x11.py`, `src/bplock/platform/windows.py`, `src/bplock/platform/factory.py`, `src/bplock/cli_record.py`
- Test: `tests/test_platform_adapters.py`

**Interfaces:**
- Consumes: `DeviceClass`, `EventKind`, `KeyClass`, `Modality`, `RawInputEvent` from `bplock.types`; `hash_device_id` from `bplock.security`; `FeatureExtractor` from `bplock.features.extractor`; `FeatureArchive` from `bplock.storage.archive`.
- Produces:
  - `ScreenLockError(RuntimeError)`, `InputCapture(Protocol)`, `ScreenLocker(Protocol)`, `PlatformAdapter(dataclass(frozen=True))` in `bplock.platform.base`
  - `LinuxX11ScreenLocker`, `LinuxX11InputCapture`, `classify_x11_device(name: str) -> DeviceClass`, `classify_x11_keysym(keysym: int) -> KeyClass` in `bplock.platform.linux_x11`
  - `WindowsScreenLocker`, `WindowsRawInputCapture`, `classify_win32_device(device_name: str, is_touchpad_usage: bool) -> DeviceClass`, `classify_win32_vk(vk_code: int) -> KeyClass` in `bplock.platform.windows`
  - `create_platform_adapter(device_salt: str, platform_name: str | None = None) -> PlatformAdapter` in `bplock.platform.factory`
  - `cli_record.main(argv: list[str] | None = None) -> int`

- [ ] **Step 1: Write the failing tests (including Review Focus #5 and pure cross-platform classifier tests)**

Create `tests/test_platform_adapters.py`:

```python
import subprocess
import pytest
from bplock.platform.base import ScreenLockError
from bplock.platform.factory import create_platform_adapter
from bplock.platform.linux_x11 import (
    LinuxX11ScreenLocker, classify_x11_device, classify_x11_keysym,
)
from bplock.platform.windows import (
    WindowsScreenLocker, classify_win32_device, classify_win32_vk,
)
from bplock.types import DeviceClass, KeyClass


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
    assert classify_win32_device(r"\\?\HID#VID_06CB", is_touchpad_usage=True) == DeviceClass.TOUCHPAD
    assert classify_win32_device(r"\\?\HID#VID_046D", is_touchpad_usage=False) == DeviceClass.MOUSE
    # Modifiers (Shift/Ctrl/Alt) vs Navigation (Arrows/Home/End/Tab) vs Character ('a')
    assert classify_x11_keysym(0xFFE1) == KeyClass.MODIFIER   # XK_Shift_L
    assert classify_x11_keysym(0xFF51) == KeyClass.NAVIGATION # XK_Left
    assert classify_x11_keysym(0x0061) == KeyClass.CHARACTER  # 'a' -> coarse class only
    assert classify_win32_vk(0x10) == KeyClass.MODIFIER       # VK_SHIFT
    assert classify_win32_vk(0x25) == KeyClass.NAVIGATION     # VK_LEFT
    assert classify_win32_vk(0x41) == KeyClass.CHARACTER      # 'A' -> coarse class only


def test_factory_selects_adapter_by_platform():
    assert create_platform_adapter("salt", "linux").platform_name == "linux"
    assert create_platform_adapter("salt", "win32").platform_name == "win32"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_platform_adapters.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement OS adapters, factory, and `cli_record.py`**

- `src/bplock/platform/base.py`: define `ScreenLockError`, `InputCapture`, `ScreenLocker`, `PlatformAdapter`.
- `src/bplock/platform/linux_x11.py`:
  - `LinuxX11ScreenLocker` tries `["loginctl", "lock-session"]`, `["cinnamon-screensaver-command", "-l"]`, `["xdg-screensaver", "lock"]`, `["gnome-screensaver-command", "-l"]`, `["dm-tool", "lock"]` with `timeout=5`, catching `OSError`/`subprocess.SubprocessError`, returning on first `returncode == 0`, raising `ScreenLockError` otherwise.
  - `LinuxX11InputCapture` spawns a daemon thread using `ctypes` bindings to `libX11.so.6` and `libXi.so.6` (`XIQueryVersion`, `XIQueryDevice` to map `sourceid -> (hashed_device_id, device_class)`, `XISelectEvents` on root window for `XI_RawMotion`, `XI_RawButtonPress/Release`, `XI_RawKeyPress/Release`, `XkbKeycodeToKeysym` mapped strictly through `classify_x11_keysym` + per-session randomized XOR token for `ephemeral_key_token`), pushing via `queue.put_nowait` (dropping on `queue.Full` so callbacks never block).
- `src/bplock/platform/windows.py`:
  - `WindowsScreenLocker` wraps `ctypes.windll.user32.LockWorkStation()` (injectable for testing on Linux) and raises `ScreenLockError` when result is `0`.
  - `WindowsRawInputCapture` spawns a daemon thread creating a Win32 message-only window (`HWND_MESSAGE`) registering `RIDEV_INPUTSINK` for mouse (`0x01/0x02`), touchpad (`0x0D/0x05`), and keyboard (`0x01/0x06`), reading `WM_INPUT` via `GetRawInputData` and `GetRawInputDeviceInfoW`, hashing the device name via `hash_device_id`, mapping `VKey` strictly through `classify_win32_vk` + per-session ephemeral token, pushing via `queue.put_nowait`.
- `src/bplock/platform/factory.py`: returns the matching `PlatformAdapter` for `"linux"` and `"win32"`, raising `NotImplementedError` for unsupported platforms.
- `src/bplock/cli_record.py`: CLI supporting `--record <seconds> --db <path>` and `--test-lock`, printing per-device window counts and exiting cleanly on `SIGINT`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_platform_adapters.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/bplock/platform/ src/bplock/cli_record.py tests/test_platform_adapters.py
git commit -m "feat: add per-device Linux XInput2 and Windows Raw Input adapters with verified screen lockers"
```

---

### Task 5: `BehaviorDetector` Contract, Quantile Calibration, Fast ML Engine & Registry

**Files:**
- Create: `src/bplock/ml/__init__.py`, `src/bplock/ml/base.py`, `src/bplock/ml/calibration.py`, `src/bplock/ml/fast_ml.py`, `src/bplock/ml/registry.py`
- Test: `tests/test_fast_ml_detector.py`

**Interfaces:**
- Consumes: `DetectionResult`, `FeatureWindow`, `Modality` from `bplock.types`.
- Produces:
  - `DetectorMetadata(dataclass(frozen=True))` and `BehaviorDetector(Protocol)` in `bplock.ml.base`
  - `QuantileCalibrator` (`fit(raw_val_scores: np.ndarray)`, `transform(raw_score: float) -> float`, `to_dict()`, `from_dict()`) in `bplock.ml.calibration`
  - `FastMLDetector` (`engine_id = "fast_ml"`, `display_name = "Fast Anomaly ML"`, `min_windows_required = 100`) implementing `BehaviorDetector` (`fit`, `score`, `save`, `load`) in `bplock.ml.fast_ml`
  - `DetectorRegistry` (`register`, `create`, `list_engines`, `default_registry()`) in `bplock.ml.registry`

- [ ] **Step 1: Write the failing tests (including Review Focus #3)**

Create `tests/test_fast_ml_detector.py`:

```python
import math
from pathlib import Path
import numpy as np
from bplock.ml.fast_ml import FastMLDetector
from bplock.ml.registry import default_registry
from bplock.types import DeviceClass, FeatureWindow, Modality


def _make_windows(rng: np.random.Generator, mean: float, spread: float, n: int) -> list[FeatureWindow]:
    return [
        FeatureWindow(
            timestamp_bucket=i,
            modality=Modality.KEYBOARD,
            device_id="kb1",
            device_class=DeviceClass.KEYBOARD,
            event_count=20,
            features=tuple(rng.normal(mean, spread, size=12).tolist()),
        )
        for i in range(n)
    ]


def test_fast_ml_separates_owner_from_outsider_and_persists(tmp_path: Path):
    rng = np.random.default_rng(42)
    train = _make_windows(rng, mean=0.10, spread=0.015, n=100)
    val = _make_windows(rng, mean=0.10, spread=0.015, n=30)
    owner_test = _make_windows(rng, mean=0.10, spread=0.015, n=25)
    outsider_test = _make_windows(rng, mean=0.35, spread=0.03, n=25)

    det = FastMLDetector(modality=Modality.KEYBOARD, device_id="kb1")
    det.fit(train, val)
    owner_scores = [det.score(w).score for w in owner_test]
    outsider_scores = [det.score(w).score for w in outsider_test]

    assert np.median(owner_scores) < 0.65
    assert np.median(outsider_scores) > 0.85
    assert all(0.0 <= s <= 1.0 for s in owner_scores + outsider_scores)

    save_dir = tmp_path / "fast_ml_kb1"
    det.save(save_dir)
    loaded = FastMLDetector.load(save_dir)
    assert loaded.score(outsider_test[0]).score == det.score(outsider_test[0]).score


def test_zero_variance_features_produce_finite_clamped_scores():
    """Review Focus #3: constant training columns must never produce NaN or crash."""
    const_train = [
        FeatureWindow(i, Modality.POINTER, "m1", DeviceClass.MOUSE, 30, tuple([5.0] * 12))
        for i in range(60)
    ]
    const_val = const_train[:15]
    det = FastMLDetector(modality=Modality.POINTER, device_id="m1")
    det.fit(const_train, const_val)
    same = det.score(const_train[0])
    extreme = det.score(
        FeatureWindow(99, Modality.POINTER, "m1", DeviceClass.MOUSE, 30, tuple([1e6] * 12))
    )
    assert math.isfinite(same.score) and 0.0 <= same.score <= 1.0
    assert math.isfinite(extreme.score) and 0.0 <= extreme.score <= 1.0
    assert extreme.score >= same.score


def test_default_registry_provides_fast_ml():
    reg = default_registry()
    assert "fast_ml" in reg.list_engines()
    det = reg.create("fast_ml", modality=Modality.KEYBOARD, device_id="kb1")
    assert det.engine_id == "fast_ml"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_fast_ml_detector.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `ml/base.py`, `calibration.py`, `fast_ml.py`, and `registry.py`**

- `QuantileCalibrator`: given `raw_val_scores` (higher = more anomalous), records `p50`, `p95`, `p99`, and `scale = max(p99 - p50, 1e-4)`; maps `raw <= p50` linearly/smoothly into `[0.0, 0.35]`, `(p50, p95]` into `(0.35, 0.78]`, and `raw > p95` via smooth saturating curve `0.78 + 0.22 * (1 - exp(-(raw - p95) / scale))` clamped to `[0.0, 1.0]`. Always checks `np.isfinite` and substitutes `1.0` for `+inf`/`NaN` raw anomalies.
- `FastMLDetector`: replaces zero-IQR scales with `1.0` after `RobustScaler.fit`, computes raw anomaly score by blending negated `IsolationForest.decision_function` with clipped robust L2 distance from training median (so constant-feature columns still flag huge jumps cleanly!), and runs `QuantileCalibrator`. Saves `metadata.json`, `calibrator.json`, and `model.joblib`.
- `DetectorRegistry`: maps `engine_id -> factory`; `default_registry()` registers `"fast_ml"`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_fast_ml_detector.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/bplock/ml/ tests/test_fast_ml_detector.py
git commit -m "feat: add BehaviorDetector contract, quantile calibration, FastMLDetector, and registry"
```

---

### Task 6: Dynamic 3-Zone State Machine, 10-Min Cooldown & Headless Orchestrator

**Files:**
- Create: `src/bplock/engine/__init__.py`, `src/bplock/engine/state_machine.py`, `src/bplock/engine/orchestrator.py`
- Test: `tests/test_state_machine_orchestrator.py`

**Interfaces:**
- Consumes: `AppConfig`, `PRESET_THRESHOLDS` from `bplock.config`; `DeviceClass`, `DeviceKey`, `DetectionResult`, `FeatureWindow`, `Modality`, `ProtectionState`, `RawInputEvent`, `SensitivityPreset` from `bplock.types`; `verify_pin` from `bplock.security`; `FeatureExtractor` from `bplock.features.extractor`; `FeatureArchive`, `DelayedCommitBuffer` from `bplock.storage.archive`; `PlatformAdapter`, `ScreenLockError` from `bplock.platform.base`; `BehaviorDetector`, `DetectorRegistry` from `bplock.ml`.
- Produces:
  - `EngineAction` dataclasses (`LockOS`, `ShowChallengePopup`, `ShowNewDevicePrompt`, `EmitDryRunAlert`, `StageSafeWindow`, `DiscardStagedWindows`, `ApproveDevice`, `ClearInputBuffers`, `NotifyLearningComplete`, `LockFailureAlert`) and `ProtectionStateMachine` in `bplock.engine.state_machine`
  - `ProtectionOrchestrator` in `bplock.engine.orchestrator` (exposing `step()`, `start()`, `stop()`, PIN action entrypoints, and observer callbacks ready for Phase 3 UI)

- [ ] **Step 1: Write the failing tests (including Review Focus #2, #4, #5 and every spec transition)**

Create `tests/test_state_machine_orchestrator.py`:

```python
from pathlib import Path
from bplock.config import AppConfig
from bplock.engine.state_machine import (
    ApproveDevice, ClearInputBuffers, DiscardStagedWindows, EmitDryRunAlert,
    LockFailureAlert, LockOS, ProtectionStateMachine, ShowChallengePopup,
    ShowNewDevicePrompt, StageSafeWindow,
)
from bplock.types import (
    DeviceClass, DeviceKey, DetectionResult, FeatureWindow, Modality,
    ProtectionState, SensitivityPreset,
)


class FakeClock:
    def __init__(self, t: float = 1000.0):
        self.t = t
    def __call__(self) -> float:
        return self.t
    def advance(self, dt: float) -> None:
        self.t += dt


def _win(modality: Modality = Modality.KEYBOARD, device_id: str = "kb1") -> FeatureWindow:
    return FeatureWindow(1, modality, device_id, DeviceClass.KEYBOARD, 20, tuple([0.1] * 12))


def _armed_sm(clock: FakeClock, tmp_path: Path) -> ProtectionStateMachine:
    cfg = AppConfig(data_dir=tmp_path, sensitivity=SensitivityPreset.BALANCED)
    sm = ProtectionStateMachine(cfg, now_wall=clock)
    sm.configure_pin("hashed")
    assert sm.state == ProtectionState.LEARNING
    sm.on_learning_ready()
    assert sm.state == ProtectionState.DRY_RUN_WATCHING
    sm.enable_live_lock()
    assert sm.state == ProtectionState.WATCHING
    return sm


def test_onboarding_dry_run_first_and_pin_gated_disarm(tmp_path: Path):
    clock = FakeClock()
    sm = _armed_sm(clock, tmp_path)
    # Cannot disarm back to Dry-Run without verified PIN
    assert sm.set_dry_run(True, pin_verified=False) is False
    assert sm.state == ProtectionState.WATCHING
    assert sm.set_dry_run(True, pin_verified=True) is True
    assert sm.state == ProtectionState.DRY_RUN_WATCHING
    # Dry-Run emits alerts instead of locking
    w = _win()
    sm.on_window_scored(DetectionResult(0.98, 2.0, Modality.KEYBOARD, "kb1"), w, dual_modality=True)
    actions = sm.on_window_scored(DetectionResult(0.98, 2.0, Modality.KEYBOARD, "kb1"), w, dual_modality=True)
    assert any(isinstance(a, EmitDryRunAlert) for a in actions)
    assert not any(isinstance(a, LockOS) for a in actions)


def test_dynamic_3_zone_and_single_modality_extra_confirmation(tmp_path: Path):
    clock = FakeClock()
    sm = _armed_sm(clock, tmp_path)
    w = _win(Modality.POINTER, "m1")
    # Safe window stages into anti-poisoning buffer
    actions = sm.on_window_scored(DetectionResult(0.20, 0.1, Modality.POINTER, "m1"), w, dual_modality=False)
    assert any(isinstance(a, StageSafeWindow) for a in actions)
    # Single-modality high anomaly needs 3 consecutive windows (dual needs 2)
    a1 = sm.on_window_scored(DetectionResult(0.97, 2.0, Modality.POINTER, "m1"), w, dual_modality=False)
    a2 = sm.on_window_scored(DetectionResult(0.97, 2.0, Modality.POINTER, "m1"), w, dual_modality=False)
    assert not any(isinstance(a, LockOS) for a in a1 + a2)
    a3 = sm.on_window_scored(DetectionResult(0.97, 2.0, Modality.POINTER, "m1"), w, dual_modality=False)
    assert any(isinstance(a, DiscardStagedWindows) for a in a3)
    assert any(isinstance(a, LockOS) for a in a3)


def test_challenge_popup_valid_pin_cancels_with_grace_and_3_bad_pins_locks(tmp_path: Path):
    clock = FakeClock()
    sm = _armed_sm(clock, tmp_path)
    w = _win()
    sm.on_window_scored(DetectionResult(0.84, 1.0, Modality.KEYBOARD, "kb1"), w, dual_modality=True)
    a2 = sm.on_window_scored(DetectionResult(0.84, 1.0, Modality.KEYBOARD, "kb1"), w, dual_modality=True)
    assert sm.state == ProtectionState.CHALLENGE_POPUP
    assert any(isinstance(a, ShowChallengePopup) for a in a2)
    # Valid PIN restores WATCHING with 60s grace
    sm.on_challenge_pin_attempt(valid=True)
    assert sm.state == ProtectionState.WATCHING
    # Re-trigger popup after grace, then fail PIN 3 times -> LockOS
    clock.advance(65.0)
    sm.on_window_scored(DetectionResult(0.84, 1.0, Modality.KEYBOARD, "kb1"), w, dual_modality=True)
    sm.on_window_scored(DetectionResult(0.84, 1.0, Modality.KEYBOARD, "kb1"), w, dual_modality=True)
    assert sm.state == ProtectionState.CHALLENGE_POPUP
    assert sm.on_challenge_pin_attempt(valid=False) == []
    assert sm.on_challenge_pin_attempt(valid=False) == []
    third = sm.on_challenge_pin_attempt(valid=False)
    assert any(isinstance(a, LockOS) for a in third)


def test_cooldown_expires_using_wall_clock_across_sleep(tmp_path: Path):
    """Review Focus #2: wall-clock 600s cooldown resumes cleanly after sleep."""
    clock = FakeClock(t=5000.0)
    sm = _armed_sm(clock, tmp_path)
    sm.on_lock_succeeded()
    assert sm.state == ProtectionState.COOLDOWN
    clock.advance(599.0)
    sm.tick()
    assert sm.state == ProtectionState.COOLDOWN
    clock.advance(600.0)  # simulates waking after sleep past 10m
    actions = sm.tick()
    assert sm.state == ProtectionState.WATCHING
    assert any(isinstance(a, ClearInputBuffers) for a in actions)


def test_failed_os_lock_does_not_enter_silent_cooldown(tmp_path: Path):
    """Review Focus #5: OS lock failure must not silently sleep for 10 minutes."""
    clock = FakeClock()
    sm = _armed_sm(clock, tmp_path)
    actions = sm.on_lock_failed("all Linux lockers failed")
    assert sm.state != ProtectionState.COOLDOWN
    assert any(isinstance(a, LockFailureAlert) for a in actions)


def test_single_stray_touch_on_untrained_device_does_not_prompt(tmp_path: Path):
    """Review Focus #4: ignore accidental palm brush; prompt once >=5 events occur."""
    clock = FakeClock()
    sm = _armed_sm(clock, tmp_path)
    key = DeviceKey(Modality.POINTER, "new_pad")
    assert sm.on_untrained_device_activity(key, DeviceClass.TOUCHPAD, event_count=1) == []
    assert sm.state == ProtectionState.WATCHING
    actions = sm.on_untrained_device_activity(key, DeviceClass.TOUCHPAD, event_count=5)
    assert sm.state == ProtectionState.NEW_DEVICE_PROMPT
    assert any(isinstance(a, ShowNewDevicePrompt) for a in actions)
    approve_actions = sm.on_new_device_pin_attempt(valid=True)
    assert sm.state == ProtectionState.WATCHING
    assert any(isinstance(a, ApproveDevice) for a in approve_actions)


def test_guest_pause_requires_pin_discards_staged_and_auto_resumes(tmp_path: Path):
    clock = FakeClock(t=100.0)
    sm = _armed_sm(clock, tmp_path)
    assert sm.pause_guest(duration_seconds=900.0, pin_verified=False) == []
    assert sm.state == ProtectionState.WATCHING
    actions = sm.pause_guest(duration_seconds=900.0, pin_verified=True)
    assert sm.state == ProtectionState.PAUSED_GUEST
    assert any(isinstance(a, DiscardStagedWindows) for a in actions)
    clock.advance(901.0)
    sm.tick()
    assert sm.state == ProtectionState.WATCHING


def test_orchestrator_learns_both_modalities_and_handles_lock_error(tmp_path: Path):
    from queue import Queue
    import numpy as np
    from bplock.engine.orchestrator import ProtectionOrchestrator
    from bplock.platform.base import PlatformAdapter, ScreenLockError
    from bplock.security import hash_pin

    class DummyCapture:
        def start(self, q: Queue) -> None: self.q = q
        def stop(self) -> None: pass

    class FailingLocker:
        def lock(self) -> None: raise ScreenLockError("no locker")

    clock = FakeClock(t=1000.0)
    cfg = AppConfig(data_dir=tmp_path, fast_ml_min_windows=10, pin_hash=hash_pin("4321"))
    adapter = PlatformAdapter("test", DummyCapture(), FailingLocker())
    alerts = []
    orch = ProtectionOrchestrator(cfg, adapter, now_wall=clock, on_action=alerts.append)
    rng = np.random.default_rng(1)
    # Feed 10 keyboard windows only -> must remain in LEARNING until pointer also ready
    for i in range(10):
        orch.ingest_window(FeatureWindow(i, Modality.KEYBOARD, "kb1", DeviceClass.KEYBOARD, 20, tuple(rng.normal(0.1, 0.01, 12))))
    assert orch.state == ProtectionState.LEARNING
    # Feed 10 pointer windows -> both primary modalities ready -> fits and enters DRY_RUN_WATCHING
    for i in range(10):
        orch.ingest_window(FeatureWindow(i, Modality.POINTER, "m1", DeviceClass.MOUSE, 30, tuple(rng.normal(200.0, 10.0, 12))))
    assert orch.state == ProtectionState.DRY_RUN_WATCHING
    orch.enable_live_lock()
    assert orch.state == ProtectionState.WATCHING
    # Trigger instant lock via extreme outsider windows -> locker fails -> must NOT silently enter COOLDOWN
    for i in range(3):
        orch.ingest_window(FeatureWindow(100 + i, Modality.KEYBOARD, "kb1", DeviceClass.KEYBOARD, 20, tuple([9.0] * 12)))
    assert orch.state != ProtectionState.COOLDOWN
    assert any(isinstance(a, LockFailureAlert) for a in alerts)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_state_machine_orchestrator.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `ProtectionStateMachine` and `ProtectionOrchestrator`**

- In `src/bplock/engine/state_machine.py`, implement all states, transitions, and `EngineAction` emissions matching the tests and Global Constraints:
  - Rolling consecutive anomaly counters (`warn_streak`, `lock_streak`): dual-modality requires 2 consecutive windows for `CHALLENGE_POPUP` or `INSTANT_LOCK`; single-modality requires 2 for `CHALLENGE_POPUP` and 3 (`+1`) for `INSTANT_LOCK`.
  - `grace_until` suppresses re-triggering for `config.grace_reset_seconds` (60s) after a valid challenge PIN.
  - `on_untrained_device_activity` tracks per-device event counts within a 3-second sliding window; raises `NEW_DEVICE_PROMPT` (15s) only once count `>= 5` in `WATCHING` (auto-approves during `LEARNING` / `DRY_RUN_WATCHING`).
  - `on_lock_succeeded()` enters `COOLDOWN` for `config.cooldown_seconds` (600s wall-clock); `on_lock_failed()` keeps armed state and emits `LockFailureAlert`.
  - `pause_guest(duration_seconds, pin_verified)` requires `pin_verified=True`, emits `DiscardStagedWindows`, and auto-resumes in `tick()` when timed duration expires.
- In `src/bplock/engine/orchestrator.py`, implement `ProtectionOrchestrator` wiring `PlatformAdapter`, `FeatureExtractor`, `FeatureArchive`, `DelayedCommitBuffer`, `DetectorRegistry`, and `ProtectionStateMachine`:
  - Drains bounded event queue non-blockingly in `step()`, tracks per-device readiness in `LEARNING` (requiring both primary pointer and primary keyboard `>= config.fast_ml_min_windows`, splitting 80/20 chronologically into train/val to fit each `BehaviorDetector` before emitting `on_learning_ready()`), fuses simultaneous pointer+keyboard scores when both flush within the same window bucket, dispatches `EngineAction`s to `ScreenLocker` (catching `ScreenLockError` → `on_lock_failed`), `DelayedCommitBuffer`, `FeatureArchive`, and UI callbacks.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_state_machine_orchestrator.py -v`
Expected: 8 passed.

- [ ] **Step 5: Commit**

```bash
git add src/bplock/engine/ tests/test_state_machine_orchestrator.py
git commit -m "feat: implement dynamic 3-zone ProtectionStateMachine, 10m cooldown, and ProtectionOrchestrator"
```

---

### Task 7: Offline Owner-vs-Outsider Evaluation Harness & Calibration CLI

**Files:**
- Create: `src/bplock/eval/__init__.py`, `src/bplock/eval/harness.py`, `scripts/evaluate_sessions.py`
- Test: `tests/test_eval_harness.py`

**Interfaces:**
- Consumes: `AppConfig`, `PRESET_THRESHOLDS` from `bplock.config`; `BehaviorDetector`, `DetectorRegistry` from `bplock.ml`; `ProtectionStateMachine`, `LockOS`, `ShowChallengePopup` from `bplock.engine.state_machine`; `FeatureArchive` from `bplock.storage.archive`; `DeviceKey`, `FeatureWindow`, `Modality`, `SensitivityPreset` from `bplock.types`.
- Produces:
  - `SessionDataset(dataclass)` and `EvaluationReport(dataclass)` in `bplock.eval.harness`
  - `evaluate_sessions(detector_factory, dataset: SessionDataset, preset: SensitivityPreset = SensitivityPreset.BALANCED, window_seconds: float = 15.0) -> EvaluationReport`
  - `scripts/evaluate_sessions.py` CLI accepting `--owner-db`, `--outsider-db`, `--engine fast_ml`, `--preset balanced`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_eval_harness.py`:

```python
import numpy as np
from bplock.eval.harness import SessionDataset, evaluate_sessions
from bplock.ml.fast_ml import FastMLDetector
from bplock.types import DeviceClass, FeatureWindow, Modality, SensitivityPreset


def _session(rng: np.random.Generator, mean: float, spread: float, n: int) -> list[FeatureWindow]:
    return [
        FeatureWindow(i, Modality.KEYBOARD, "kb1", DeviceClass.KEYBOARD, 20,
                      tuple(rng.normal(mean, spread, size=12).tolist()))
        for i in range(n)
    ]


def test_eval_harness_passes_balanced_targets_on_distinct_sessions():
    rng = np.random.default_rng(7)
    ds = SessionDataset(
        owner_train=_session(rng, 0.10, 0.015, 100),
        owner_val=_session(rng, 0.10, 0.015, 30),
        owner_test_sessions=[_session(rng, 0.10, 0.015, 60) for _ in range(3)],
        outsider_sessions=[_session(rng, 0.35, 0.03, 12) for _ in range(5)],
    )
    report = evaluate_sessions(
        lambda: FastMLDetector(Modality.KEYBOARD, "kb1"),
        ds,
        preset=SensitivityPreset.BALANCED,
        window_seconds=15.0,
    )
    assert report.false_instant_locks == 0
    assert report.false_popups_per_8h <= 1.0
    assert report.outsider_catch_rate >= 0.80
    assert report.median_detection_seconds <= 90.0
    assert report.passes_balanced_targets is True
    assert report.recommended_fallback is None


def test_eval_harness_recommends_fallback_when_false_locks_occur():
    rng = np.random.default_rng(11)
    # Shifted owner test session triggers false instant locks
    ds = SessionDataset(
        owner_train=_session(rng, 0.10, 0.01, 100),
        owner_val=_session(rng, 0.10, 0.01, 30),
        owner_test_sessions=[_session(rng, 0.40, 0.02, 20)],
        outsider_sessions=[_session(rng, 0.45, 0.02, 10)],
    )
    report = evaluate_sessions(
        lambda: FastMLDetector(Modality.KEYBOARD, "kb1"),
        ds,
        preset=SensitivityPreset.BALANCED,
        window_seconds=15.0,
    )
    assert report.passes_balanced_targets is False
    assert report.recommended_fallback in {"widen_instant_lock_window", "challenge_only_warmup"}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_eval_harness.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/bplock/eval/harness.py` and `scripts/evaluate_sessions.py`**

- `evaluate_sessions` fits a fresh detector via `detector_factory()` on `(dataset.owner_train, dataset.owner_val)`, replays each `owner_test_sessions` and `outsider_sessions` through a fresh armed `ProtectionStateMachine` (using the requested preset), counts `false_instant_locks`, normalizes owner popup count to `false_popups_per_8h` using total owner active hours (`len(windows) * window_seconds / 3600.0`), computes `outsider_catch_rate` (fraction of outsider sessions triggering either `ShowChallengePopup` or `LockOS`) and `median_detection_seconds`, and checks exact `Balanced` targets (`false_instant_locks == 0`, `false_popups_per_8h <= 1.0`, `outsider_catch_rate >= 0.80`, `median_detection_seconds <= 90.0`). When `false_instant_locks > 0` or `false_popups_per_8h > 1.0`, sets `recommended_fallback = "widen_instant_lock_window"` (or `"challenge_only_warmup"` if both fail).
- `scripts/evaluate_sessions.py` loads owner & outsider SQLite archives via `FeatureArchive`, splits owner data chronologically (70% train / 15% val / 15% test), runs `evaluate_sessions`, and prints a summary table.

- [ ] **Step 4: Run full Phase 1 & 2 test suite**

Run: `.venv/bin/pytest -v`
Expected: all tests across Tasks 1–7 pass with 0 failures and 0 warnings about NaN/Inf.

- [ ] **Step 5: Commit**

```bash
git add src/bplock/eval/ scripts/evaluate_sessions.py tests/test_eval_harness.py
git commit -m "feat: add offline owner-vs-outsider evaluation harness and calibration CLI"
```
