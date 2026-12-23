# Behavioral PC Lock — Phase 3 (Desktop Tray App, Control Window & Dynamic Popups) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the cross-platform (Windows + Linux X11) PySide6 desktop tray app, first-run PIN setup wizard, compact Obsidian-and-Orange Control Window (Dry-Run → Enable Live Lock, per-device learning progress, live anomaly meter, PIN-gated Guest/Retrain/Wipe/Quit), always-on-top dynamic countdown popups, and persistent detector/armed-state lifecycle on top of Milestone 1's core engine.

**Architecture:** Extend `AppConfig` and `ProtectionOrchestrator` with model persistence, armed-state restart restoration, non-popup PIN lockout backoff, and immutable UI status snapshots (`EngineStatusSnapshot`). Layer a clean, sharp-cornered Obsidian-and-Orange PySide6 UI (`src/bplock/ui/`) on top via a single `QTimer` driving `orchestrator.step()` on the Qt event loop so UI updates, tray notifications, and modal countdown popups remain thread-safe and headlessly testable under `QT_QPA_PLATFORM=offscreen`.

**Tech Stack:** Python 3.12+, `PySide6>=6.7` (optional `[ui]` extra in `pyproject.toml`), existing `bplock` Phase 1–2 core (`numpy`, `scikit-learn`, `joblib`, `sqlite3`, `ctypes`), `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-23-behavioral-pc-lock-design.md`
**Prerequisite Branch:** `beta/phase1-2-core-engine` (PR #1) — branch M2 (`beta/phase3-desktop-ui`) off `beta/phase1-2-core-engine` (or off `main` once PR #1 is merged).

## Global Constraints

- **Python & packaging:** Python 3.12+; add `PySide6>=6.7` under `[project.optional-dependencies] ui = ["PySide6>=6.7"]` and `[project.scripts] bplock-ui = "bplock.ui.app:main"` so headless core installs stay free of Qt.
- **Obsidian-and-Orange brand identity (non-negotiable):**
  - Exact palette only: canvas `#000000`, surface `#1F1F1F` (hover `#2A2A2A`, active `#333333`), foreground `#FFFFFF`, primary/accent `#FF9B22` (hover `#E68612`, fg `#000000`), muted `#262626` / `#8C8C8C`, border `#2B2B2B` / `#404040`, destructive `#D9383A` (hover `#B92B2D`, fg `#FFFFFF`).
  - **Zero green anywhere:** No green, lime, emerald, sage, or teal hex values or named colors anywhere in stylesheets, painted icons, meters, or badges.
  - **Sharp 90-degree corners everywhere:** `border-radius: 0px` on every widget, button, input, progress bar, menu, card, badge, and dialog; square painted tray icons.
  - **Voice & tone:** Active voice, concise labels, zero exclamation points (`!`) in UI copy, explicit status words (`Watching`, `Dry-Run`, `Learning`, `Cooldown`, `Paused`, `Setup Required`, `Verification Required`), short uppercase card kickers (`STATUS`, `ANOMALY SCORE`, `DEVICES`, `AI ENGINE`, `SENSITIVITY`).
- **Security & PIN invariants:**
  - Closing the Control Window hides to tray (never quits); quitting, pausing (Guest Mode), disarming live lock back to Dry-Run, changing sensitivity while armed, retraining, and wiping data all require verified owner PIN.
  - Non-popup PIN verification enforces a 30-second lockout after 5 consecutive wrong attempts.
  - `CHALLENGE_POPUP` (10s, 3 tries) and `NEW_DEVICE_PROMPT` (15s, 3 tries) are always-on-top, auto-focused, and lock the PC on timeout, 3 bad PINs, `Esc`, or window close.
  - Persisted armed state (`live_lock_armed=True`) + saved models restore directly to `WATCHING` on restart (never silently disarming into `DRY_RUN_WATCHING`).
- **Strict timing-only privacy:** Zero raw characters, key names, passwords, or PINs logged anywhere in UI code or Qt debug output.
- **Headless testability:** Every UI test runs deterministically under `QT_QPA_PLATFORM=offscreen` with zero real wall-clock sleeps and zero warnings.

## Review Focus

1. **`Esc` key or window-manager close (`X` / `Alt+F4`) on `CountdownChallengeDialog`:** Closing or rejecting an unresolved countdown popup must route to `on_challenge_closed()` / `on_new_device_closed()` triggering immediate OS lock — never silently dismissing the challenge (pinned in Task 4).
2. **Closing the Control Window accidentally quitting protection:** Clicking the Control Window's `X` button must hide to the system tray and keep `ProtectionOrchestrator` active; only PIN-verified `Quit` exits the app (pinned in Task 5).
3. **Duplicate / stacked challenge popups or orphaned countdown timers:** Repeated `ShowChallengePopup` / `ShowNewDevicePrompt` events must never stack multiple modals or let an old timer fire after valid PIN cancellation (pinned in Task 5).
4. **Restarting the app silently disarming live protection:** Restarting after the owner clicked `"Enable Live Lock"` must reload persisted models + `live_lock_armed=True` and resume `WATCHING` directly rather than falling back to `DRY_RUN_WATCHING` or `LEARNING` (pinned in Task 1).
5. **Default OS/Qt themes leaking rounded corners or green accents:** Stylesheet and painted tray icons must explicitly override native Qt styling with `border-radius: 0px` and strictly banned-green-free brand tokens (pinned in Task 2).

---

## File Structure

- `pyproject.toml` — add optional `ui` dependency (`PySide6>=6.7`) and `bplock-ui` entrypoint.
- `src/bplock/types.py` — add `DeviceProgress` and `EngineStatusSnapshot` frozen dataclasses.
- `src/bplock/config.py` — add `live_lock_armed: bool = False` persisted in `AppConfig.save()` / `load()`.
- `src/bplock/engine/state_machine.py` — add `guest_remaining_seconds` property and `restore_ready_state(live_lock_armed: bool)` / `reset_to_learning()` helpers.
- `src/bplock/engine/orchestrator.py` — add model save/reload, config auto-save, `get_status_snapshot()`, `verify_owner_pin()` with 5-attempt / 30s lockout, `set_sensitivity()`, `retrain_all()`, `wipe_all_data()`.
- `src/bplock/ui/__init__.py` — UI package exports.
- `src/bplock/ui/theme.py` — brand tokens (`TOKENS`), `build_stylesheet()`, `render_tray_icon(state)`, `status_label(state)`, `format_countdown(seconds)`.
- `src/bplock/ui/pin_dialog.py` — `PinSetupDialog` (first-run wizard) and `PinPromptDialog` (PIN-gated actions).
- `src/bplock/ui/challenge_popup.py` — `CountdownChallengeDialog` (always-on-top 10s anomaly / 15s new-device popup).
- `src/bplock/ui/control_window.py` — `ControlWindow` (compact Obsidian dashboard).
- `src/bplock/ui/tray.py` — `TrayController` (system tray icon, menu, notifications, single-modal popup guard, 100ms `QTimer` step loop).
- `src/bplock/ui/app.py` — `DesktopApp` lifecycle and `main(argv)` CLI/GUI entrypoint.
- `tests/test_orchestrator_lifecycle.py` — Task 1 tests.
- `tests/test_ui_theme.py` — Task 2 tests.
- `tests/test_ui_pin_dialogs.py` — Task 3 tests.
- `tests/test_ui_challenge_popup.py` — Task 4 tests.
- `tests/test_ui_control_and_tray.py` — Task 5 tests.

---

### Task 1: Orchestrator Lifecycle, Model Persistence, Status Snapshots & PIN-Gated Control APIs

**Files:**
- Modify: `src/bplock/types.py`, `src/bplock/config.py`, `src/bplock/engine/state_machine.py`, `src/bplock/engine/orchestrator.py`
- Test: `tests/test_orchestrator_lifecycle.py`

**Interfaces:**
- Consumes: `AppConfig`, `FeatureArchive`, `FastMLDetector`, `DetectorRegistry`, `ProtectionStateMachine`, `ProtectionOrchestrator` from Milestone 1.
- Produces:
  - `DeviceProgress(dataclass(frozen=True)): device_key: DeviceKey; device_class: DeviceClass; approved: bool; window_count: int; fast_ml_target: int; deep_nn_target: int; model_fitted: bool` in `bplock.types`
  - `EngineStatusSnapshot(dataclass(frozen=True)): state: ProtectionState; engine_id: str; sensitivity: SensitivityPreset; cooldown_remaining_seconds: float; guest_remaining_seconds: float | None; last_score: float | None; last_modality: Modality | None; last_device_id: str | None; devices: tuple[DeviceProgress, ...]` in `bplock.types`
  - `AppConfig.live_lock_armed: bool = False` in `bplock.config`
  - `ProtectionStateMachine.guest_remaining_seconds -> float | None`, `restore_ready_state(live_lock_armed: bool) -> None`, `reset_to_learning() -> None` in `bplock.engine.state_machine`
  - `ProtectionOrchestrator` additions: optional `config_path: Path | None = None`, `verify_owner_pin(pin: str) -> tuple[bool, float]` (returns `(valid, lockout_remaining_seconds)`), `get_status_snapshot() -> EngineStatusSnapshot`, `set_sensitivity(preset: SensitivityPreset, pin: str | None = None) -> bool`, `retrain_all(pin: str) -> bool`, `wipe_all_data(pin: str) -> bool`, automatic model save under `config.data_dir / "models" / engine_id / f"{modality}_{device_id}"` + startup reload & armed-state restoration.

- [ ] **Step 1: Write the failing tests (including Review Focus #4)**

Create `tests/test_orchestrator_lifecycle.py`:

```python
from pathlib import Path
from queue import Queue
import numpy as np
from bplock.config import AppConfig
from bplock.engine.orchestrator import ProtectionOrchestrator
from bplock.platform.base import PlatformAdapter
from bplock.security import hash_pin
from bplock.types import (
    DeviceClass, FeatureWindow, Modality, ProtectionState, SensitivityPreset,
)


class FakeClock:
    def __init__(self, t: float = 2000.0):
        self.t = t
    def __call__(self) -> float:
        return self.t
    def advance(self, dt: float) -> None:
        self.t += dt


class DummyCapture:
    def start(self, q: Queue) -> None: self.q = q
    def stop(self) -> None: pass


class DummyLocker:
    def lock(self) -> None: pass


def _train_and_arm(tmp_path: Path, clock: FakeClock) -> tuple[Path, ProtectionOrchestrator]:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(data_dir=tmp_path, fast_ml_min_windows=10, pin_hash=hash_pin("4321"))
    cfg.save(cfg_path)
    adapter = PlatformAdapter("test", DummyCapture(), DummyLocker())
    orch = ProtectionOrchestrator(cfg, adapter, config_path=cfg_path, now_wall=clock)
    rng = np.random.default_rng(7)
    for i in range(10):
        orch.ingest_window(FeatureWindow(i, Modality.KEYBOARD, "kb1", DeviceClass.KEYBOARD, 20, tuple(rng.normal(0.1, 0.01, 12))))
        orch.ingest_window(FeatureWindow(i, Modality.POINTER, "m1", DeviceClass.MOUSE, 30, tuple(rng.normal(200.0, 10.0, 12))))
    assert orch.state == ProtectionState.DRY_RUN_WATCHING
    assert orch.enable_live_lock() is True
    assert orch.state == ProtectionState.WATCHING
    return cfg_path, orch


def test_restart_restores_persisted_models_and_live_watching_state(tmp_path: Path):
    """Review Focus #4: restarting after enabling live lock resumes WATCHING directly."""
    clock = FakeClock()
    cfg_path, orch = _train_and_arm(tmp_path, clock)
    orch.close()

    reloaded_cfg = AppConfig.load(cfg_path)
    assert reloaded_cfg.live_lock_armed is True
    orch2 = ProtectionOrchestrator(
        reloaded_cfg, PlatformAdapter("test", DummyCapture(), DummyLocker()),
        config_path=cfg_path, now_wall=clock,
    )
    assert orch2.state == ProtectionState.WATCHING
    snap = orch2.get_status_snapshot()
    assert snap.state == ProtectionState.WATCHING
    assert len(snap.devices) == 2
    assert all(d.model_fitted for d in snap.devices)
    orch2.close()


def test_pin_gated_sensitivity_retrain_and_wipe_all_data(tmp_path: Path):
    clock = FakeClock()
    cfg_path, orch = _train_and_arm(tmp_path, clock)
    assert orch.set_sensitivity(SensitivityPreset.STRICT, pin="0000") is False
    assert orch.set_sensitivity(SensitivityPreset.STRICT, pin="4321") is True
    assert AppConfig.load(cfg_path).sensitivity == SensitivityPreset.STRICT

    assert orch.retrain_all(pin="0000") is False
    assert orch.retrain_all(pin="4321") is True

    assert orch.wipe_all_data(pin="0000") is False
    assert orch.wipe_all_data(pin="4321") is True
    assert orch.state == ProtectionState.LEARNING
    assert AppConfig.load(cfg_path).live_lock_armed is False
    assert orch.get_status_snapshot().devices == ()
    orch.close()


def test_non_popup_pin_verification_locks_out_30s_after_5_failures(tmp_path: Path):
    clock = FakeClock()
    cfg_path, orch = _train_and_arm(tmp_path, clock)
    for _ in range(4):
        ok, wait = orch.verify_owner_pin("0000")
        assert ok is False and wait == 0.0
    ok, wait = orch.verify_owner_pin("0000")
    assert ok is False and wait == 30.0
    # Even the correct PIN is blocked during the 30s lockout window
    ok_during, wait_during = orch.verify_owner_pin("4321")
    assert ok_during is False and wait_during > 0.0
    clock.advance(31.0)
    ok_after, wait_after = orch.verify_owner_pin("4321")
    assert ok_after is True and wait_after == 0.0
    orch.close()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_orchestrator_lifecycle.py -v`
Expected: FAIL with `TypeError` / `AttributeError` on missing `config_path`, `get_status_snapshot`, `live_lock_armed`.

- [ ] **Step 3: Implement lifecycle persistence, snapshots, and PIN-gated control APIs**

- Add `DeviceProgress` and `EngineStatusSnapshot` to `src/bplock/types.py`.
- Add `live_lock_armed: bool = False` to `AppConfig` (`src/bplock/config.py`), serialized/deserialized in `save()`/`load()`.
- Add `guest_remaining_seconds` property (`None` if indefinite or not paused, remaining float seconds if timed), `restore_ready_state(live_lock_armed: bool)`, and `reset_to_learning()` to `ProtectionStateMachine` (`src/bplock/engine/state_machine.py`).
- Extend `ProtectionOrchestrator` (`src/bplock/engine/orchestrator.py`):
  - Persist fitted models under `config.data_dir / "models" / self.config.engine_id / f"{key.modality.value}_{key.device_id}"` whenever `_fit_device_detector()` succeeds; on `__init__`, reload any saved detectors for approved devices when `config.pin_hash` is set, and if at least one pointer and one keyboard detector loaded, call `self.state_machine.restore_ready_state(config.live_lock_armed)`.
  - Track `self._last_result: DetectionResult | None` on scoring and expose `get_status_snapshot() -> EngineStatusSnapshot`.
  - Implement public `verify_owner_pin(pin: str) -> tuple[bool, float]` tracking consecutive non-popup failures (`>= 5` triggers a 30s wall-clock lockout; valid PIN after lockout resets counter to 0; popup challenge paths keep their own 3-attempt lock flow).
  - Implement `set_sensitivity(preset, pin=None)` (requires PIN when in armed states), `retrain_all(pin)`, `wipe_all_data(pin)` (wipes archive, removes saved models dir, clears detectors, approved cache, commit buffer, transient buffers, sets `live_lock_armed=False`, calls `reset_to_learning()`), and auto-save `config.save(config_path)` when `config_path` is provided on `configure_pin`, `enable_live_lock`, `set_dry_run`, `set_sensitivity`, and `wipe_all_data`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_orchestrator_lifecycle.py -v && .venv/bin/pytest -v`
Expected: all new lifecycle tests + all 82 existing tests pass with 0 warnings.

- [ ] **Step 5: Commit**

```bash
git add src/bplock/types.py src/bplock/config.py src/bplock/engine/ tests/test_orchestrator_lifecycle.py
git commit -m "feat: add orchestrator model persistence, armed restart restore, status snapshots, and PIN-gated controls"
```

---

### Task 2: Obsidian-and-Orange Qt Theme, Square Tray Icon Renderer & Brand Invariant Tests

**Files:**
- Modify: `pyproject.toml`
- Create: `src/bplock/ui/__init__.py`, `src/bplock/ui/theme.py`
- Test: `tests/test_ui_theme.py`

**Interfaces:**
- Consumes: `ProtectionState` from `bplock.types`; `PySide6.QtGui` (`QIcon`, `QPixmap`, `QPainter`, `QColor`).
- Produces:
  - `TOKENS: dict[str, str]` (exact brand hex tokens from `design-tokens.json`)
  - `build_stylesheet() -> str` (Obsidian-and-Orange QSS with `border-radius: 0px` everywhere and zero green)
  - `state_accent_hex(state: ProtectionState) -> str`
  - `status_label(state: ProtectionState) -> str`
  - `format_countdown(seconds: float) -> str`
  - `render_tray_icon(state: ProtectionState, size: int = 64) -> QIcon`

- [ ] **Step 1: Add `[project.optional-dependencies] ui = ["PySide6>=6.7"]` and `bplock-ui` script in `pyproject.toml` and verify PySide6 is available in `.venv`**

*(Controller installs `PySide6` into the worktree `.venv` during setup if needed before dispatching Task 2.)*

- [ ] **Step 2: Write the failing tests (including Review Focus #5 brand invariants)**

Create `tests/test_ui_theme.py`:

```python
import re
from bplock.types import ProtectionState
from bplock.ui.theme import (
    TOKENS, build_stylesheet, format_countdown, render_tray_icon,
    state_accent_hex, status_label,
)

_FORBIDDEN_GREEN_RE = re.compile(
    r"(?i)\b(green|lime|emerald|sage|teal)\b|#(?:b8fc64|b7da97|10b981|00ff00|008000)"
)


def _is_green_hex(hex_color: str) -> bool:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return False
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return g > r + 20 and g > b + 20


def test_stylesheet_enforces_obsidian_orange_zero_green_and_sharp_corners():
    """Review Focus #5: zero green hues and zero rounded corners anywhere."""
    qss = build_stylesheet()
    assert "#000000" in qss
    assert "#1F1F1F" in qss
    assert "#FF9B22" in qss
    assert "border-radius: 0px" in qss
    assert _FORBIDDEN_GREEN_RE.search(qss) is None
    for m in re.finditer(r"#[0-9a-fA-F]{6}\b", qss):
        assert not _is_green_hex(m.group(0)), f"Green hex found: {m.group(0)}"
    for m in re.finditer(r"border-radius\s*:\s*([^;]+);", qss):
        assert m.group(1).strip() in ("0", "0px")
    for token_val in TOKENS.values():
        assert not _is_green_hex(token_val)


def test_status_labels_are_explicit_and_free_of_exclamation_marks():
    for state in ProtectionState:
        label = status_label(state)
        assert label.strip()
        assert "!" not in label
        assert not _is_green_hex(state_accent_hex(state))


def test_format_countdown_and_square_tray_icons_offscreen(qapp):
    assert format_countdown(0.0) == "00:00"
    assert format_countdown(600.0) == "10:00"
    assert format_countdown(65.2) == "01:06"
    for state in ProtectionState:
        icon = render_tray_icon(state, size=32)
        assert not icon.isNull()
        pm = icon.pixmap(32, 32)
        assert pm.width() == 32 and pm.height() == 32
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `QT_QPA_PLATFORM=offscreen .venv/bin/pytest tests/test_ui_theme.py -v`
Expected: FAIL with `ModuleNotFoundError` for `bplock.ui.theme`.

- [ ] **Step 4: Implement `src/bplock/ui/__init__.py`, `src/bplock/ui/theme.py`, and shared `tests/conftest.py` (`qapp` session fixture)**

- Define `qapp` session fixture in `tests/conftest.py` (`QApplication.instance() or QApplication([])`).
- In `src/bplock/ui/theme.py`, map `TOKENS` directly from `design-tokens.json`, build `build_stylesheet()` targeting `QMainWindow`, `QDialog`, `QWidget`, `QFrame`, `QPushButton`, `QLineEdit`, `QComboBox`, `QProgressBar`, `QProgressBar::chunk`, `QCheckBox`, `QMenu`, `QToolTip` with `border-radius: 0px`, `#000000` canvas, `#1F1F1F` cards, `#FF9B22` primary CTA/progress highlight, `#D9383A` destructive buttons, and `#2B2B2B` sharp 1px borders.
- `render_tray_icon(state, size=64)` paints a crisp square `#000000` tile with a 2px `#2B2B2B` border and a centered square geometric shield/lock mark in `state_accent_hex(state)` (`#FFFFFF` for `WATCHING`, `#FF9B22` for `LEARNING`/`DRY_RUN_WATCHING`, `#8C8C8C` for `COOLDOWN`/`PAUSED_GUEST`/`UNCONFIGURED`, `#D9383A` for `CHALLENGE_POPUP`/`NEW_DEVICE_PROMPT`).

- [ ] **Step 5: Run tests to verify they pass**

Run: `QT_QPA_PLATFORM=offscreen .venv/bin/pytest tests/test_ui_theme.py -v`
Expected: 3 passed, 0 warnings.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml src/bplock/ui/__init__.py src/bplock/ui/theme.py tests/conftest.py tests/test_ui_theme.py
git commit -m "feat: add Obsidian-and-Orange PySide6 theme, square tray icon renderer, and brand tests"
```

---

### Task 3: First-Run PIN Setup Wizard & Reusable PIN Verification Dialog

**Files:**
- Create: `src/bplock/ui/pin_dialog.py`
- Test: `tests/test_ui_pin_dialogs.py`

**Interfaces:**
- Consumes: `build_stylesheet` from `bplock.ui.theme`.
- Produces:
  - `PinSetupDialog(QDialog)` (`pin_value -> str`, `validate_and_accept() -> bool`)
  - `PinPromptDialog(QDialog)` accepting `(title: str, prompt: str, verifier: Callable[[str], tuple[bool, float]], parent=None)` (`entered_pin -> str | None`, `submit() -> bool`)

- [ ] **Step 1: Write the failing tests**

Create `tests/test_ui_pin_dialogs.py`:

```python
from PySide6.QtWidgets import QDialog
from bplock.ui.pin_dialog import PinPromptDialog, PinSetupDialog


def test_pin_setup_dialog_rejects_short_or_mismatched_and_accepts_valid(qapp):
    dlg = PinSetupDialog()
    dlg.pin_input.setText("12")
    dlg.confirm_input.setText("12")
    assert dlg.validate_and_accept() is False
    assert "4" in dlg.error_label.text()
    assert "!" not in dlg.error_label.text()

    dlg.pin_input.setText("4829")
    dlg.confirm_input.setText("9999")
    assert dlg.validate_and_accept() is False
    assert "match" in dlg.error_label.text().lower()

    dlg.pin_input.setText("4829")
    dlg.confirm_input.setText("4829")
    assert dlg.validate_and_accept() is True
    assert dlg.result() == QDialog.DialogCode.Accepted
    assert dlg.pin_value == "4829"


def test_pin_prompt_dialog_stays_open_on_failure_and_shows_lockout(qapp):
    calls = []
    def fake_verify(pin: str) -> tuple[bool, float]:
        calls.append(pin)
        if pin == "locked":
            return (False, 25.0)
        return (pin == "4829", 0.0)

    dlg = PinPromptDialog("Pause Protection", "Enter your owner PIN to pause.", fake_verify)
    dlg.pin_input.setText("0000")
    assert dlg.submit() is False
    assert dlg.result() != QDialog.DialogCode.Accepted
    assert dlg.pin_input.text() == ""

    dlg.pin_input.setText("locked")
    assert dlg.submit() is False
    assert "25" in dlg.error_label.text()

    dlg.pin_input.setText("4829")
    assert dlg.submit() is True
    assert dlg.result() == QDialog.DialogCode.Accepted
    assert dlg.entered_pin == "4829"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `QT_QPA_PLATFORM=offscreen .venv/bin/pytest tests/test_ui_pin_dialogs.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `PinSetupDialog` and `PinPromptDialog` in `src/bplock/ui/pin_dialog.py`**

Apply `build_stylesheet()`, masked password echo (`QLineEdit.EchoMode.Password`), clear inline error messages without `!`, keyboard Enter-to-submit, and zero PIN logging.

- [ ] **Step 4: Run tests to verify they pass**

Run: `QT_QPA_PLATFORM=offscreen .venv/bin/pytest tests/test_ui_pin_dialogs.py -v`
Expected: 2 passed, 0 warnings.

- [ ] **Step 5: Commit**

```bash
git add src/bplock/ui/pin_dialog.py tests/test_ui_pin_dialogs.py
git commit -m "feat: add first-run PinSetupDialog and reusable PinPromptDialog"
```

---

### Task 4: Always-On-Top Dynamic Countdown Popups (`CHALLENGE_POPUP` & `NEW_DEVICE_PROMPT`)

**Files:**
- Create: `src/bplock/ui/challenge_popup.py`
- Test: `tests/test_ui_challenge_popup.py`

**Interfaces:**
- Consumes: `ShowChallengePopup`, `ShowNewDevicePrompt` from `bplock.engine.state_machine`; `build_stylesheet`, `format_countdown` from `bplock.ui.theme`.
- Produces:
  - `CountdownChallengeDialog(QDialog)` accepting `(action: ShowChallengePopup | ShowNewDevicePrompt, on_submit_pin: Callable[[str], tuple[bool, int]], on_closed_or_timeout: Callable[[], None], *, start_timer: bool = True, parent=None)` with `submit_pin()`, `on_countdown_tick()`, `seconds_remaining -> int`, `resolved -> bool`.

- [ ] **Step 1: Write the failing tests (including Review Focus #1)**

Create `tests/test_ui_challenge_popup.py`:

```python
from PySide6.QtCore import Qt
from bplock.engine.state_machine import ShowChallengePopup, ShowNewDevicePrompt
from bplock.types import DeviceClass, DeviceKey, Modality
from bplock.ui.challenge_popup import CountdownChallengeDialog


def _anomaly_action() -> ShowChallengePopup:
    return ShowChallengePopup(timeout_seconds=10, max_attempts=3, score=0.84, modality=Modality.KEYBOARD, device_id="kb1")


def test_challenge_popup_cancels_on_valid_pin_and_locks_on_3_failures(qapp):
    closed_calls = []
    attempts_left = [3]

    def submit_cb(pin: str) -> tuple[bool, int]:
        if pin == "4321":
            return (True, attempts_left[0])
        attempts_left[0] -= 1
        return (False, attempts_left[0])

    dlg = CountdownChallengeDialog(_anomaly_action(), submit_cb, lambda: closed_calls.append("lock"), start_timer=False)
    assert bool(dlg.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
    assert "!" not in dlg.header_label.text()

    dlg.pin_input.setText("4321")
    dlg.submit_pin()
    assert dlg.resolved is True
    assert closed_calls == []

    # Now verify 3 wrong attempts closes as resolved (orchestrator handles LockOS on 3rd attempt)
    attempts_left[0] = 3
    dlg2 = CountdownChallengeDialog(_anomaly_action(), submit_cb, lambda: closed_calls.append("lock"), start_timer=False)
    for expected_left in (2, 1, 0):
        dlg2.pin_input.setText("0000")
        dlg2.submit_pin()
        if expected_left > 0:
            assert dlg2.resolved is False
            assert str(expected_left) in dlg2.attempts_label.text()
    assert dlg2.resolved is True
    assert closed_calls == []  # 3rd bad PIN already triggered LockOS via submit_cb


def test_escape_or_close_on_unresolved_popup_triggers_lock_callback(qapp):
    """Review Focus #1: pressing Esc or closing X never silently dismisses challenge."""
    closed_calls = []
    dlg = CountdownChallengeDialog(
        _anomaly_action(),
        lambda pin: (False, 2),
        lambda: closed_calls.append("closed"),
        start_timer=False,
    )
    dlg.reject()  # simulates Escape key
    assert dlg.resolved is True
    assert closed_calls == ["closed"]
    # Second close must not double-fire
    dlg.close()
    assert closed_calls == ["closed"]


def test_countdown_timeout_and_new_device_prompt_copy(qapp):
    closed_calls = []
    action = ShowNewDevicePrompt(
        device_key=DeviceKey(Modality.POINTER, "pad9"),
        device_class=DeviceClass.TOUCHPAD,
        timeout_seconds=3,
        max_attempts=3,
    )
    dlg = CountdownChallengeDialog(action, lambda pin: (False, 2), lambda: closed_calls.append("timeout"), start_timer=False)
    assert "touchpad" in dlg.description_label.text().lower()
    dlg.on_countdown_tick()
    assert dlg.seconds_remaining == 2
    dlg.on_countdown_tick()
    dlg.on_countdown_tick()
    assert dlg.seconds_remaining == 0
    assert dlg.resolved is True
    assert closed_calls == ["timeout"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `QT_QPA_PLATFORM=offscreen .venv/bin/pytest tests/test_ui_challenge_popup.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `CountdownChallengeDialog` in `src/bplock/ui/challenge_popup.py`**

Frameless, always-on-top (`Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Dialog`), sharp 2px `#D9383A` crimson border on `#000000` background, large tabular countdown (`00:10`), masked PIN input with Enter-to-submit, explicit attempts label, and single-fire `self._resolved` guard so `reject()`, `closeEvent()`, or `seconds_remaining == 0` invokes `on_closed_or_timeout()` exactly once (and stops the internal 1s `QTimer` immediately upon resolution).

- [ ] **Step 4: Run tests to verify they pass**

Run: `QT_QPA_PLATFORM=offscreen .venv/bin/pytest tests/test_ui_challenge_popup.py -v`
Expected: 3 passed, 0 warnings.

- [ ] **Step 5: Commit**

```bash
git add src/bplock/ui/challenge_popup.py tests/test_ui_challenge_popup.py
git commit -m "feat: add always-on-top CountdownChallengeDialog for anomaly and new-device prompts"
```

---

### Task 5: Compact Control Window, System Tray Controller & `bplock-ui` Entrypoint

**Files:**
- Create: `src/bplock/ui/control_window.py`, `src/bplock/ui/tray.py`, `src/bplock/ui/app.py`
- Test: `tests/test_ui_control_and_tray.py`

**Interfaces:**
- Consumes: `ProtectionOrchestrator`, `EngineStatusSnapshot`, `DeviceProgress`, `EngineAction` union, `create_platform_adapter`, `build_stylesheet`, `render_tray_icon`, `status_label`, `format_countdown`, `PinSetupDialog`, `PinPromptDialog`, `CountdownChallengeDialog`.
- Produces:
  - `ControlWindow(QMainWindow)` with `update_snapshot(snapshot: EngineStatusSnapshot)`, `device_list_count() -> int`, `enable_live_lock_button: QPushButton`, `status_value_label: QLabel`, and signals `enable_live_lock_requested`, `dry_run_toggled(bool)`, `sensitivity_changed(SensitivityPreset)`, `pause_guest_requested(object)`, `resume_guest_requested`, `retrain_requested`, `wipe_data_requested`.
  - `TrayController(QObject)` owning `QSystemTrayIcon`, `ControlWindow`, `active_popup: CountdownChallengeDialog | None`, `QTimer` (`100ms`), and `handle_engine_action(action: EngineAction)`, `request_quit() -> bool`, `poll_once()`, `shutdown()`.
  - `DesktopApp` + `main(argv: list[str] | None = None) -> int` in `src/bplock/ui/app.py`.

- [ ] **Step 1: Write the failing tests (including Review Focus #2 and #3)**

Create `tests/test_ui_control_and_tray.py`:

```python
from pathlib import Path
from queue import Queue
import numpy as np
from bplock.config import AppConfig
from bplock.engine.orchestrator import ProtectionOrchestrator
from bplock.engine.state_machine import (
    EmitDryRunAlert, LockFailureAlert, NotifyLearningComplete, ShowChallengePopup,
)
from bplock.platform.base import PlatformAdapter
from bplock.security import hash_pin
from bplock.types import (
    DeviceClass, FeatureWindow, Modality, ProtectionState, SensitivityPreset,
)
from bplock.ui.control_window import ControlWindow
from bplock.ui.tray import TrayController


class DummyCapture:
    def start(self, q: Queue) -> None: self.q = q
    def stop(self) -> None: pass


class DummyLocker:
    def __init__(self) -> None: self.locks = 0
    def lock(self) -> None: self.locks += 1


def _make_orchestrator(tmp_path: Path) -> tuple[ProtectionOrchestrator, DummyLocker]:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(data_dir=tmp_path, fast_ml_min_windows=10, pin_hash=hash_pin("4321"))
    cfg.save(cfg_path)
    locker = DummyLocker()
    orch = ProtectionOrchestrator(cfg, PlatformAdapter("test", DummyCapture(), locker), config_path=cfg_path)
    rng = np.random.default_rng(3)
    for i in range(10):
        orch.ingest_window(FeatureWindow(i, Modality.KEYBOARD, "kb1", DeviceClass.KEYBOARD, 20, tuple(rng.normal(0.1, 0.01, 12))))
        orch.ingest_window(FeatureWindow(i, Modality.POINTER, "m1", DeviceClass.MOUSE, 30, tuple(rng.normal(200.0, 10.0, 12))))
    return orch, locker


def test_control_window_close_hides_to_tray_and_enable_live_lock_arms(qapp, tmp_path: Path):
    """Review Focus #2: closing ControlWindow hides to tray instead of quitting."""
    orch, _ = _make_orchestrator(tmp_path)
    win = ControlWindow()
    win.show()
    win.update_snapshot(orch.get_status_snapshot())
    assert win.enable_live_lock_button.isVisibleTo(win) is True
    assert win.device_list_count() == 2

    # Closing the window must hide it, not quit or destroy protection
    win.close()
    assert win.isVisible() is False

    # Arming live lock hides the Dry-Run CTA button
    orch.enable_live_lock()
    win.update_snapshot(orch.get_status_snapshot())
    assert win.enable_live_lock_button.isVisibleTo(win) is False
    assert "Watching" in win.status_value_label.text()
    orch.close()


def test_tray_controller_prevents_stacked_popups_gates_quit_and_notifies(qapp, tmp_path: Path):
    """Review Focus #3: duplicate challenge actions must not stack multiple dialogs."""
    orch, _ = _make_orchestrator(tmp_path)
    orch.enable_live_lock()
    notifications = []
    quit_calls = []
    pin_responses = iter([None, "4321"])  # first cancel/fail, then valid PIN

    tray = TrayController(
        orch,
        on_quit=lambda: quit_calls.append(True),
        pin_prompter=lambda title, prompt, verifier: next(pin_responses),
        notifier=lambda title, body: notifications.append((title, body)),
        start_timer=False,
    )
    action = ShowChallengePopup(10, 3, 0.85, Modality.KEYBOARD, "kb1")
    tray.handle_engine_action(action)
    first_dialog = tray.active_popup
    assert first_dialog is not None
    tray.handle_engine_action(action)
    assert tray.active_popup is first_dialog  # never stacked

    tray.handle_engine_action(NotifyLearningComplete())
    tray.handle_engine_action(EmitDryRunAlert(0.95, "lock", Modality.KEYBOARD, "kb1", False))
    tray.handle_engine_action(LockFailureAlert("no locker"))
    assert len(notifications) == 3

    # Quit blocked when PIN prompt canceled; succeeds when verified
    assert tray.request_quit() is False
    assert quit_calls == []
    assert tray.request_quit() is True
    assert quit_calls == [True]
    tray.shutdown()
    orch.close()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `QT_QPA_PLATFORM=offscreen .venv/bin/pytest tests/test_ui_control_and_tray.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `ControlWindow`, `TrayController`, and `DesktopApp` (`app.py`)**

- `src/bplock/ui/control_window.py`:
  - Compact sharp-cornered Obsidian `QMainWindow` with 5 flat `#1F1F1F` sections: `STATUS` (state label, cooldown/guest countdown, orange `Enable Live Lock` CTA shown only in `DRY_RUN_WATCHING`), `ANOMALY SCORE` (0–100% bar + modality/device readout), `DEVICES` (per-device progress bars showing `count / 100` Fast ML + `Ready`/`Learning` label), `AI ENGINE` (`Fast Anomaly ML` active + `Deep Neural Network` labeled with `count / 400` readiness and `Phase 4` note), and `CONTROLS` (`Sensitivity` selector, `Dry-Run Mode` toggle, `Pause (Guest)` duration menu, `Retrain`, `Wipe Data`).
  - Override `closeEvent(event)` to call `event.ignore(); self.hide()` so closing hides to tray!
- `src/bplock/ui/tray.py`:
  - `TrayController` wraps `QSystemTrayIcon` (with graceful headless fallback if `not QSystemTrayIcon.isSystemTrayAvailable()`), updates icon/tooltip/menu from `orchestrator.get_status_snapshot()`, prevents stacking duplicate popups via `self.active_popup`, wires all `ControlWindow` & tray menu actions through PIN verification (`PinPromptDialog` or injected `pin_prompter` for testing), handles `NotifyLearningComplete`, `EmitDryRunAlert`, and `LockFailureAlert` notifications, and drives `orchestrator.step()` on a 100ms `QTimer`.
- `src/bplock/ui/app.py`:
  - `DesktopApp` + `main(argv)`: resolves `data_dir` (optional `--data-dir` flag for isolated testing), loads or creates `AppConfig`, creates `QApplication` with `setQuitOnLastWindowClosed(False)` and `build_stylesheet()`, opens `PinSetupDialog` on first launch if `pin_hash` is empty (exiting cleanly if canceled), instantiates `create_platform_adapter` + `ProtectionOrchestrator` + `TrayController`, starts capture, and handles clean shutdown.

- [ ] **Step 4: Run full test suite (all Phase 1–3 tests)**

Run: `QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v`
Expected: all Milestone 1 + Milestone 2 tests pass with 0 failures and 0 warnings.

- [ ] **Step 5: Commit**

```bash
git add src/bplock/ui/control_window.py src/bplock/ui/tray.py src/bplock/ui/app.py tests/test_ui_control_and_tray.py
git commit -m "feat: add Obsidian ControlWindow, TrayController, and bplock-ui desktop entrypoint"
```
