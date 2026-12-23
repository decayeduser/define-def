# Behavioral PC Lock — Design & Roadmap

**Date:** 2026-12-23
**Status:** Ready for owner approval (builder-reviewed)
**Target Platforms:** Windows (10/11) and Linux (X11 in v1; Wayland in Phase 6)
**v1.0 Distribution:** Personal / friends / open-source GitHub release (unsigned installers & source installs)

---

## 1. Intent & Why

PC owners often step away from an unlocked computer or share a physical space where someone else might sit down and use it without permission. Standard screen timeouts only protect a computer *after* it sits idle; they do nothing if an unauthorized outsider takes over an active session.

This program learns an owner's personal mouse/trackpad movement and keyboard typing rhythm locally on their PC. While the owner is using the computer, it silently lets them move on. When it detects a markedly different behavioral pattern indicating an unauthorized outsider, it blocks them out by locking the PC (instantly when confident, or via a short PIN countdown when borderline) and waits 10 minutes before scanning again, repeating this protection loop continuously.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Cross-platform protection:** Runs on both Windows (10/11) and Linux (X11 first; clean OS adapter boundary for Linux Wayland later).
- **Multi-device awareness in v1:** Automatically separates behavioral models per physical input device (e.g., laptop trackpad vs. external mouse, laptop keyboard vs. external keyboard) so switching devices does not trigger false locks.
- **Continuous protection loop:** Actively checks short windows of pointer and keyboard rhythm while the computer is in use; ignores idle time.
- **Dynamic 3-zone lock response:**
  - *Low anomaly (owner):* silently move on.
  - *Medium anomaly (unsure/borderline):* show a short countdown popup where the owner can cancel with a PIN; lock the PC if ignored, closed, or entered incorrectly.
  - *High anomaly (confident outsider):* immediately trigger the OS lock screen.
- **10-minute post-lock cooldown:** Whenever a lock is triggered, pause scanning for 10 minutes before resuming the watch loop.
- **Switchable AI engines:** Support switching between **Fast Anomaly ML** (classical anomaly detection) and **Deep Neural Network** (autoencoder) behind a single shared detector interface and shared locally collected timing data.
- **Timing-only privacy:** Learn purely from pointer kinematics and keystroke timing intervals — never persist characters, key names, typed text, or passwords.
- **Safe onboarding & daily controls:** Initial passive learning phase transitioning into Dry-Run first (alert without locking until the owner enables live locks), plus PIN-protected Pause/Guest mode (for authorized sharing) and Quit.

### Non-Goals (v1)
- Replacing Windows/Linux OS login authentication (the app triggers the native OS lock screen and relies on the OS password to unlock).
- Multi-owner profile switching (v1 protects one owner per OS user account; others use PIN-enabled Guest/Pause mode).
- Cloud sync, remote accounts, or network telemetry (100% local on-device collection, training, and inference).
- Paid Windows code-signing certificates or commercial antivirus whitelisting pipelines (v1.0 targets personal / friends / open-source GitHub release).
- Kernel-level / anti-cheat tamper resistance in v1 (hardened native OS background service is planned in Phase 6).
- Native Linux Wayland global input capture in v1 (planned in Phase 6 due to Wayland's intentional global-input isolation).
- Automatic unattended model retraining in v1 (delayed safe-gated data archiving runs in v1 so `Deep NN` and manual `Retrain` work smoothly; automated continuous retraining is deferred to Phase 6).

### Anti-Goals (Failure Conditions Even If It Technically Runs)
- **Locking the owner out repeatedly:** Normal shifts in activity (reading with mouse only, coding with keyboard only, docking/undocking a laptop mouse, typing tired) must not trigger false lock loops.
- **Behaving like a keylogger:** Persisting or logging raw keystrokes, characters, passwords, or sensitive window contents anywhere on disk.
- **Trivial dismissal by an outsider:** Letting anyone pause, disarm into Dry-Run, or quit the tray app without the owner's PIN.
- **Noticeable input lag or CPU drain:** Blocking OS input callbacks or burning heavy CPU/RAM while watching in the background.
- **Surprise day-one lockouts:** Auto-locking the owner immediately after narrow initial learning without letting them confirm behavior in Dry-Run mode first.

---

## 3. Approaches Considered

Three concrete approaches were evaluated (grounded in the target environment, which has Python 3.12 and `gcc`/`g++` available and targets both Windows and Linux):

| Approach | Summary | Trade-offs |
|---|---|---|
| **1. Python Desktop App + Fast Anomaly ML** | Python + PySide6 tray/popup UI, per-device OS input/lock adapters, `scikit-learn` classical anomaly models on engineered timing features. | Trains in ~1s on modest data (~30–60 min active use), tiny live CPU, easy to tune against false locks. Larger packaged binary (~60–120 MB); user-space process is easier to kill from Task Manager than a native OS service. |
| **2. Python Desktop App + Deep Neural Network** | Same cross-platform Python app, using a PyTorch Autoencoder trained to reconstruct owner behavioral patterns. | Can learn subtle multi-feature relationships without heavy manual rules. Needs more training data (~2+ hrs active use), heavier install footprint (PyTorch CPU ~150–250 MB), slower CPU training, harder to diagnose false locks. |
| **3. Native C++ / Rust Service + Embedded ML** | Compiled native background service (Win32 / X11) with native UI and embedded/ONNX inference. | Tiny binary (~5–15 MB), lowest memory, easiest to harden as a system service. 3–4× slower cross-platform development and much harder to iterate on ML accuracy early. |

### Chosen Approach (Owner's Decision)
**Hybrid of Approaches 1 & 2, with a clean roadmap path to Approach 3's service layer:**
- Build a **Python cross-platform desktop app** with a **pluggable AI detector interface** so users can switch cleanly between **Fast Anomaly ML** (default, ready quickly, lightweight) and **Deep Neural Network (Autoencoder)** (optional/switchable engine once enough data is collected).
- Keep the OS input/lock adapter and model export boundary clean (ONNX-ready) so a **hardened native background service** (from Approach 3) can be layered in during Phase 6 without rewriting the UI or behavioral pipeline.

---

## 4. Behavioral Specification & Architecture

> Items marked **(Owner's decision)** were decided directly in our brainstorming; items marked **(Proposed call)** are engineering defaults made to keep the spec unambiguous — review these and flag anything you'd like changed.

### 4.1 Protection State Machine

```
[UNCONFIGURED] ──(set PIN)──▶ [LEARNING] ──(primary pointer + keyboard ready + fit)──▶ [DRY_RUN_WATCHING]
                                                                                              │
                                                          (owner clicks "Enable Live Lock")   │
                                                                                              ▼
         ┌──────────────────────(PIN Pause / Guest)────────────────────────────────────▶ [WATCHING] ◀──┐
         ▼                                                                                    │        │
  [PAUSED_GUEST] ──(resume / guest timer ends)────────────────────────────────────────────────┘        │
                                                                                                       │
  In [WATCHING] (evaluates active windows per device; skips idle time):                                │
    • unknown / untrained device active ──▶ [NEW_DEVICE_PROMPT]                                        │
        ├─ valid PIN within 15s         ──▶ enroll device in passive learning ─────────────────────────┤
        └─ timeout / 3 bad PINs / close ──▶ OS Lock ──▶ [COOLDOWN (10m)] ──────────────────────────────┤
    • score < T_warn                    ──▶ silently move on                                           │
    • T_warn <= score < T_lock          ──▶ [CHALLENGE_POPUP]                                          │
        ├─ valid PIN within 10s         ──▶ reset rolling score (60s grace) ───────────────────────────┤
        └─ timeout / 3 bad PINs / close ──▶ OS Lock ──▶ [COOLDOWN (10m)] ──────────────────────────────┤
    • score >= T_lock                   ──▶ OS Lock ──▶ [COOLDOWN (10m)] ──────────────────────────────┘
```

- **Safe Onboarding — Dry-Run First (Owner's decision):**
  - After initial `LEARNING` completes and the `Fast ML` model fits, the app transitions to `DRY_RUN_WATCHING` (not live locking) and notifies the owner.
  - In `DRY_RUN_WATCHING`, medium/high triggers show non-blocking notifications with the score and modality breakdown without locking the PC.
  - Once the owner verifies it isn't false-triggering on them, they click **"Enable Live Lock"** to enter `WATCHING`. Once live locking is armed, switching *back* into Dry-Run requires the owner's PIN (so an outsider cannot silently disarm protection).
- **Continuous Watching & 10-Minute Cooldown (Owner's decision):**
  - While in `WATCHING`, the app continuously evaluates active input windows and ignores idle periods.
  - Whenever a lock is triggered (instant lock, failed/ignored countdown popup, or unapproved new device), the PC locks immediately via the OS lock screen and a **10-minute (`600s`) cooldown timer** starts.
  - Scanning does not trigger locks during the 10-minute cooldown. Elapsed cooldown uses wall-clock time so sleep/hibernate behaves predictably (**Proposed call**). When 10 minutes elapse, input buffers and rolling scores clear and `WATCHING` resumes automatically (staying idle if the PC is still locked until activity resumes after unlock).
- **Dynamic 3-Zone Lock Response (Owner's decision):**
  - Evaluations combine recent consecutive active windows (targeting ~30–60s of sustained activity — **Proposed call**) into a calibrated anomaly score `s ∈ [0.0, 1.0]` so a single stray click never locks the PC.
  - **Normal (`s < T_warn`):** Silently continue watching.
  - **Unsure / Borderline (`T_warn <= s < T_lock`):** Show an always-on-top `CHALLENGE_POPUP` (**Proposed call:** 10-second countdown, max 3 PIN attempts). Valid PIN cancels the lock and resets rolling history with a 60-second grace period; timeout, 3 wrong PINs, or closing the popup locks the PC and starts the 10-minute cooldown.
  - **Confident Outsider (`s >= T_lock`):** Immediately trigger the OS lock screen and start the 10-minute cooldown.
- **New / Unseen Input Device Handling (Proposed call, supporting Owner's 1A multi-device decision):**
  - Because v1 tracks separate profiles per physical device (e.g., trackpad vs. external mouse), plugging in an untrained device while armed in `WATCHING` cannot be blindly ignored (an intruder could plug in their own mouse) nor blindly instant-locked (an owner might plug in a mouse at their desk).
  - Instead, activity from an untrained device during `WATCHING` opens a one-time `NEW_DEVICE_PROMPT` (15-second countdown + PIN). Valid PIN approves the device and collects its passive learning windows in the background while existing trained devices stay armed; timeout or 3 bad PINs locks the PC and starts the 10-minute cooldown.
  - During `LEARNING` or `DRY_RUN_WATCHING`, new devices are enrolled automatically without locking.
- **PIN-Protected Controls & Guest Mode (Proposed call):**
  - On first launch, the owner creates a local PIN (stored salted and hashed with Argon2id or PBKDF2-HMAC-SHA256 — never plaintext).
  - Pausing protection (Guest Mode, timed 15m/30m/1h or manual), disarming into Dry-Run once armed, changing sensitivity/engines, starting manual training sessions, wiping data, or quitting the app all require the PIN.
  - *v1 Recovery Note:* Because v1 runs in user space, an owner who forgets their PIN can still unlock Windows/Linux with their OS password and reset the local config directory.

### 4.2 Per-Device Timing-Only Capture & Privacy Boundary

- **Strict no-keylogger rule (Proposed call):** Raw keyboard listeners MUST NOT persist character values, key names, scan codes, typed strings, or active window titles anywhere on disk or in logs.
- **Transient in-memory capture only (Proposed call):**
  - *Keyboard:* press/release timestamps, an ephemeral per-session anonymous token solely to pair key-down with key-up for hold duration, an anonymous hashed `device_id`, and **3 coarse anonymous key classes** (`modifier`, `navigation`, `character`) strictly in transient memory (to distinguish shortcut-heavy coding from prose typing without ever storing which keys were pressed). Raw events are discarded immediately after each window is summarized.
  - *Pointer (mouse / touchpad):* sampled deltas `(dt, dx, dy)`, button press/release durations, scroll intervals, anonymous hashed `device_id`, and coarse device class (`mouse` vs. `touchpad`). Raw events are discarded after window summarization.
- **Stored data (numeric window summaries only):**
  - Stored locally under `%APPDATA%` (Windows) or `~/.local/share` (Linux) with owner-only permissions (`0600` on Linux).
  - Each record contains `(timestamp_bucket, modality, device_id, device_class, feature_vector)` — numeric statistics only:
    - *Keystroke window features:* hold/dwell time stats (median, IQR, std), flight times (down-to-down and up-to-down medians/IQR), burst rate, pause ratio, key rollover/overlap ratio, and coarse class timing ratios.
    - *Pointer window features:* velocity percentiles, acceleration & jerk stats, path straightness/curvature ratio, micro-pause ratio, click-hold duration, double-click interval, scroll cadence.
- **Per-Modality & Per-Device Readiness and Scoring (Proposed call):**
  - Initial `LEARNING` tracks **pointer** and **keyboard** progress separately (displayed as separate progress bars per active device in the Control Window). Both the owner's primary pointer device and primary keyboard must reach the minimum `Fast ML` threshold (~100 active windows each) before transitioning to `DRY_RUN_WATCHING`.
  - During `WATCHING`, each active `(modality, device_id)` with a fitted model scores independently when it meets its minimum event threshold; windows below threshold for all modalities are skipped as idle.
  - When both pointer and keyboard are active in the same window, scores are fused. When only one modality is active (e.g., mouse-only browsing/snooping), single-modality anomalies **can** trigger both `CHALLENGE_POPUP` and `INSTANT_LOCK`, requiring one extra consecutive anomalous window before `INSTANT_LOCK` to prevent false locks during casual browsing.
- **Safe-Gated Archive Growth & Anti-Poisoning (Proposed call):**
  - So `Deep NN` (400+ windows) and manual `Retrain` work smoothly without forcing tedious manual recording sessions — while preventing intruder poisoning — active windows scored during `WATCHING` / `DRY_RUN_WATCHING` that fall strictly below a conservative safe threshold (`s < T_safe`, well below `T_warn`) enter a **5-minute delayed commit buffer**.
  - If a `CHALLENGE_POPUP`, `NEW_DEVICE_PROMPT`, `INSTANT_LOCK`, or `PAUSED_GUEST` transition occurs before a buffered window matures, the entire staging buffer is discarded.
  - No windows are collected during `PAUSED_GUEST`, `COOLDOWN`, or `CHALLENGE_POPUP`.
  - Stored archives use a rolling cap of **2,000 windows per `(modality, device_id)`** to bound disk usage. Owners can also trigger an explicit PIN-gated "Collect more training data" session at any time.

### 4.3 Switchable AI Engine Architecture (Owner's Decision)

Both AI engines implement one shared `BehaviorDetector` contract (instantiated per `(modality, device_id)`):
- `engine_id`, `display_name`, `min_windows_required`
- `fit(train_windows, val_windows)` — trains the model and calibrates raw anomaly scores onto `[0.0, 1.0]` using held-out owner validation quantiles so sensitivity presets behave consistently across both engines.
- `score(window) -> DetectionResult(score, modality, device_id, raw_score)`
- `save(dir)` / `load(dir)` (versioned metadata; clean hook for Phase 6 ONNX export).

**Engine 1 — Fast Anomaly ML (`fast_ml`, default):**
- Built-in using `scikit-learn` (`RobustScaler` + Isolation Forest, optionally blended with a robust statistical distance baseline).
- **Proposed call:** `min_windows_required` ≈ 100 active windows per `(modality, device_id)` (~30–45 min active use). Trains in ~1s on CPU; inference <5 ms.

**Engine 2 — Deep Neural Network (`deep_nn`, switchable):**
- Reconstruction-based **Neural Autoencoder** (PyTorch CPU backend) trained on the same numeric window features with dropout/denoising; high reconstruction error calibrates onto the same `[0.0, 1.0]` scale.
- **Proposed call:** `min_windows_required` ≈ 400 active windows per `(modality, device_id)` (~2+ hours active use).
- **Switching & Packaging UX (Proposed call):**
  - Both engines read from the same stored numeric feature archive, so switching `Fast ML` ↔ `Deep NN` never wipes learned data.
  - Switching trains the target engine on a background worker thread while the current engine stays active, then swaps atomically when ready.
  - If `Deep NN` is selected before 400 windows exist for a device, the UI shows remaining progress and keeps `Fast ML` active for that device until ready.
  - PyTorch CPU is an optional engine extra (bundled in "Full" releases, cleanly noted with install guidance in "Lite" builds if absent).

**Sensitivity Presets & Calibration Targets (Proposed call):**
- Expose three presets — **Relaxed**, **Balanced (default)**, and **Strict** — mapping to calibrated `(T_warn, T_lock)` pairs.
- **Phase 2/4 Offline Evaluation Targets for `Balanced`:**
  - False instant locks: ~0 on held-out multi-session owner test data (target <1/week in daily use).
  - False countdown popups: ≤1 per 8-hour workday on held-out owner test data.
  - Outsider catch rate: ≥80% (countdown or instant lock) within 60–90 seconds of active outsider input on recorded two-person datasets.
- **Ordered Calibration Fallback Levers** (if real evaluation data shows a narrow initial session cannot meet both false-lock and 30–60s instant-lock latency targets):
  1. Widen sustained confirmation latency for `INSTANT_LOCK` (to 60–120s) while keeping `CHALLENGE_POPUP` responsive (30–60s).
  2. Require a `CHALLENGE_POPUP`-only warmup across 2+ distinct sessions before activating `INSTANT_LOCK`.

### 4.4 Cross-Platform OS Adapter Layer (Per-Device Capable in v1)

All OS-specific logic sits behind a strict `PlatformAdapter` interface. Because v1 supports switching between multiple physical input devices (**Owner's decision 1A**), Phase 1 uses per-device OS input APIs from day one rather than device-blind hooks:

| Capability | Windows (10/11) | Linux (X11 — v1) | Linux (Wayland — Phase 6) |
|---|---|---|---|
| **Per-Device Global Input Capture** | **Win32 Raw Input (`WM_INPUT`)** via hidden message-only window (`RIDEV_INPUTSINK`) + `GetRawInputDeviceInfo` → anonymous hashed `device_id` & `mouse`/`touchpad`/`keyboard` class | **XInput2 (`libXi` / `python-xlib` XI2 extension)** listening to `XI_RawMotion`, `XI_RawButtonPress/Release`, `XI_RawKeyPress/Release` with `sourceid` device tracking → anonymous hashed `device_id` & class | `evdev` (`/dev/input/event*`) reader per physical device via `input` group or helper daemon |
| **Screen Lock Trigger** | `user32.LockWorkStation()` | Auto-detect and invoke `loginctl lock-session` / `cinnamon-screensaver-command -l` / `xdg-screensaver lock` / `gnome-screensaver-command -l` / `dm-tool lock` with exit verification | `loginctl lock-session` / desktop portal |
| **Session Lock/Sleep Awareness** | Win32 session & power notifications (`WTSRegisterSessionNotification` / `WM_POWERBROADCAST`) | D-Bus `org.freedesktop.login1` / screensaver signals | D-Bus `login1` |

*Constraint:* OS input callbacks MUST NEVER perform ML inference or disk I/O; they push compact timing structs into a bounded non-blocking queue consumed by the background feature worker so input never lags.

### 4.5 User Interface (Proposed call)

- **Framework:** PySide6 (Qt 6) for consistent native tray and window support on Windows 10/11 and Linux.
- **System Tray Icon:** Status badge/icon for state (`Learning`, `Dry-Run`, `Watching`, `Cooldown`, `Paused`) with live cooldown timer in tooltip/menu and PIN-gated `Pause (Guest Mode)` and `Quit`.
- **Compact Control Window:**
  - Current status banner + prominent **"Enable Live Lock"** button while in `DRY_RUN_WATCHING`.
  - Active engine badge + live recent anomaly score bar (per active device/modality for easy Dry-Run calibration).
  - Per-device learning progress bars (e.g., `Laptop Touchpad`, `USB Mouse`, `Keyboard`) + PIN-gated `Collect More Data`, `Retrain`, and `Wipe Data`.
  - **AI Engine Switcher:** Toggle between `Fast Anomaly ML` and `Deep Neural Network` (with per-device readiness status and background training indicator).
  - Sensitivity preset selector (`Relaxed` / `Balanced` / `Strict`) and PIN-gated `Dry-Run Mode` switch.
- **Countdown Popups (`CHALLENGE_POPUP` & `NEW_DEVICE_PROMPT`):** Small, frameless, always-on-top, auto-focused dialog displaying countdown timer, reason, PIN input, and remaining attempts.

---

## 5. Phased Implementation Roadmap

### Phase 1 — Per-Device Timing Collector, Privacy Layer & Cross-Platform Adapters
**Goal:** Reliably capture per-device, timing-only pointer/keyboard features and trigger screen locking on both Linux (X11) and Windows without lagging input.
- Define `PlatformAdapter` contract and implement **Linux X11 (XInput2)** and **Windows (Win32 Raw Input `WM_INPUT`)** input listeners + native screen lockers.
- Build non-blocking event queue → per-`(modality, device_id)` window aggregator → timing & kinematic feature extractor (including transient in-memory coarse key classes).
- Enforce timing-only privacy with automated tests proving zero raw characters, key names, or device serial numbers appear in storage or logs.
- Implement owner-only local feature archive (with delayed safe-commit staging buffer and rolling cap) plus a lightweight CLI recorder for collecting test datasets.
- **Done when:** Running on Linux X11 and Windows cleanly distinguishes trackpad vs. external mouse and keyboards, records timing-only windows with <1% CPU overhead, skips idle periods, and reliably triggers the native OS lock screen on command.

### Phase 2 — Fast Anomaly ML Engine, Calibration & Dynamic State Machine
**Goal:** Prove accurate owner-vs-outsider detection and the full dynamic 3-zone lock + 10-minute cooldown loop before building UI polish.
- Define `BehaviorDetector` contract and implement **Fast Anomaly ML** (per-`(modality, device_id)` scoring + validation-based `[0.0, 1.0]` calibration).
- Implement full state machine (`UNCONFIGURED → LEARNING → DRY_RUN_WATCHING → WATCHING`, `CHALLENGE_POPUP`, `NEW_DEVICE_PROMPT`, `10m COOLDOWN`, `PAUSED_GUEST`), rolling smoothing, delayed safe-commit anti-poisoning rollback, and salted PIN hashing/verification.
- Build an offline evaluation harness comparing held-out multi-session owner data against second-person (outsider) recordings to verify the `Balanced` calibration targets and tune presets.
- **Done when:** Headless engine runs end-to-end across all state transitions, passes automated cooldown/rollback/PIN tests, and hits the Section 4.3 `Balanced` targets on recorded owner-vs-outsider data.

### Phase 3 — Desktop Tray App, PIN Controls & Dynamic Countdown Popups
**Goal:** Deliver a usable everyday Windows + Linux desktop app with safe Dry-Run onboarding and real-world tuning.
- Build PySide6 System Tray icon, compact Control Window (per-device progress bars, live anomaly meter, sensitivity presets, Dry-Run → Enable Live Lock flow), first-run PIN wizard, and PIN-gated Guest/Pause & Quit flows.
- Build always-on-top `CHALLENGE_POPUP` and `NEW_DEVICE_PROMPT` dialogs (countdown timer, 3-attempt limit, grace reset).
- Dogfood on both Linux (X11) and Windows in `DRY_RUN_WATCHING`, tuning thresholds and verifying smooth trackpad ↔ external mouse switching before enabling live locks.
- **Done when:** A user can run on Linux or Windows, complete first-run PIN setup and per-device learning, review alerts in Dry-Run, arm Live Lock, switch between trackpad and mouse cleanly, trigger both countdown and instant locks, and observe the 10-minute cooldown loop reliably.

### Phase 4 — Switchable Deep Neural Network Engine
**Goal:** Add the selectable Deep Neural Network (Autoencoder) engine seamlessly alongside Fast Anomaly ML.
- Implement `DeepAutoencoderDetector` (PyTorch CPU, per-`(modality, device_id)` reconstruction error + same `[0.0, 1.0]` validation calibration).
- Add background training worker, atomic engine hot-swap, and Settings engine switcher (reusing existing stored feature archives; per-device readiness indicators; graceful handling if optional PyTorch extra is absent).
- Benchmark Fast ML vs. Deep NN head-to-head on identical owner/outsider test recordings (false-lock rate, outsider catch rate, detection latency, CPU/RAM).
- **Done when:** Users can switch seamlessly between Fast ML and Deep NN in the UI without losing learned data or freezing monitoring, and both engines satisfy Section 4.3 targets under the same sensitivity presets.

### Phase 5 — Cross-Platform Packaging, Session Handling & GitHub v1.0 Release
**Goal:** Make v1.0 easy for personal use, friends, and GitHub users to install and run daily on Windows and Linux.
- Add OS sleep/wake and lock/unlock session listeners so input buffers flush cleanly and cooldown handles sleep reliably.
- Add optional auto-start on login (Windows Startup / Linux XDG autostart) and optional user-configurable app pause list (e.g., full-screen games).
- Package standalone unsigned builds for Windows (`.exe` / portable zip) and Linux (`AppImage` / `.deb`) in Lite (Fast ML) and Full (Fast ML + Deep NN) variants, plus clear README instructions covering source install and Windows SmartScreen / Defender prompts.
- **Done when:** Fresh installs on Windows 10/11 and Linux X11 work cleanly out of the box without manual Python dependency wrangling.

### Phase 6 — Hardening & Extended Platform Support (v2.0)
**Goal:** Close v1 security and platform gaps without rewriting the core.
- Add Linux **Wayland** per-device input adapter (`evdev` helper daemon / `input` group setup).
- Add optional **native C++/Rust background service** (Windows Service + Linux `systemd`) running exported ONNX models so an outsider cannot terminate protection via Task Manager.
- Add guarded automatic adaptive retraining (slowly adapting to long-term habit drift strictly from verified owner data, with rollback protection against drift/poisoning).
- Optional future Windows code-signing certificate & signed installer pipeline if expanded to broad public commercial distribution.

---

## 6. Left to the Builder

The implementation plan and builder may decide:
- Specific Python wrappers for Win32 Raw Input (`ctypes` Win32 bindings vs. `pywin32`) and Linux XInput2 (`ctypes` `libXi` vs. `python-xlib` XI2).
- Local storage format for numeric feature windows (e.g., SQLite vs. Parquet/JSONL).
- Exact window duration, hop/overlap interval, and minimum event counts per modality (targeting ~30–60s sustained popup latency).
- Exact model hyperparameters (Isolation Forest trees/contamination, Autoencoder layer widths, learning rate, early stopping) tuned against the Phase 2/4 evaluation harness.
- Exact visual styling and widget layout of the PySide6 Control Window and popups.
- Packaging toolchain (PyInstaller vs. Nuitka) and CI build matrix setup.
