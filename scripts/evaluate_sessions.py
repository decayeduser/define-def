"""Calibration CLI for offline owner-vs-outsider FeatureArchive evaluation."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import sys

# Allow direct execution via `python scripts/evaluate_sessions.py` without PYTHONPATH.
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from bplock.eval.harness import EvaluationReport, SessionDataset, evaluate_sessions, split_sessions_by_gap
from bplock.ml import DetectorRegistry, default_registry
from bplock.storage.archive import FeatureArchive
from bplock.types import DeviceKey, FeatureWindow, Modality, SensitivityPreset


def _build_parser(engines: list[str]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evaluate_sessions",
        description="Evaluate a behavioral lock engine against owner and outsider SQLite archives.",
    )
    parser.add_argument(
        "--owner-db",
        type=Path,
        required=True,
        help="Path to the owner FeatureArchive SQLite database.",
    )
    parser.add_argument(
        "--outsider-db",
        type=Path,
        required=True,
        help="Path to the outsider FeatureArchive SQLite database.",
    )
    parser.add_argument(
        "--engine",
        default="fast_ml",
        choices=engines,
        help="Detector engine id from DetectorRegistry (default: fast_ml).",
    )
    parser.add_argument(
        "--preset",
        default=SensitivityPreset.BALANCED.value,
        choices=[preset.value for preset in SensitivityPreset],
        help="Sensitivity preset to evaluate (default: balanced).",
    )
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=15.0,
        help="Feature window duration in seconds (default: 15.0).",
    )
    return parser


def _discover_device_keys(db_path: Path, archive: FeatureArchive) -> list[DeviceKey]:
    keys = {DeviceKey(rec.modality, rec.device_id) for rec in archive.list_devices()}
    # Archives written directly via bplock-record may populate feature_windows without devices rows.
    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT DISTINCT modality, device_id FROM feature_windows"
        ).fetchall()
    for modality_raw, device_id in rows:
        keys.add(DeviceKey(Modality(modality_raw), str(device_id)))
    return sorted(keys, key=lambda k: (k.modality.value, k.device_id))


def _split_owner_chronological(
    windows: list[FeatureWindow],
) -> tuple[list[FeatureWindow], list[FeatureWindow], list[FeatureWindow]]:
    total = len(windows)
    train_end = int(total * 0.70)
    val_end = int(total * 0.85)
    train = windows[:train_end]
    val = windows[train_end:val_end]
    test = windows[val_end:]
    if not train or not val or not test:
        raise ValueError(
            f"Need enough owner windows for a 70/15/15 split; got {total} windows"
        )
    return train, val, test


def _resolve_outsider_sessions(
    owner_key: DeviceKey,
    outsider_archive: FeatureArchive,
    outsider_keys: list[DeviceKey],
) -> list[list[FeatureWindow]]:
    exact_windows = outsider_archive.get_windows(owner_key)
    if exact_windows:
        return split_sessions_by_gap(exact_windows)

    sessions: list[list[FeatureWindow]] = []
    for candidate in outsider_keys:
        if candidate.modality == owner_key.modality:
            windows = outsider_archive.get_windows(candidate)
            if windows:
                sessions.extend(split_sessions_by_gap(windows))
    return sessions


def _format_report(
    key: DeviceKey,
    engine_id: str,
    report: EvaluationReport,
) -> str:
    status = "PASS" if report.passes_balanced_targets else "FAIL"
    median_str = (
        f"{report.median_detection_seconds:.1f}s"
        if report.median_detection_seconds != float("inf")
        else "inf"
    )
    fallback_str = report.recommended_fallback or "none"
    rows = [
        ("Device", f"{key.modality.value}:{key.device_id}"),
        ("Engine", engine_id),
        ("Preset", report.preset.value),
        ("False instant locks", f"{report.false_instant_locks} (target == 0)"),
        ("False popups / 8h", f"{report.false_popups_per_8h:.2f} (target <= 1.00)"),
        ("Outsider catch rate", f"{report.outsider_catch_rate:.2%} (target >= 80.00%)"),
        ("Median detection", f"{median_str} (target <= 90.0s)"),
        ("Balanced targets", status),
        ("Recommended fallback", fallback_str),
    ]
    label_width = max(len(label) for label, _ in rows)
    val_width = max(len(value) for _, value in rows)
    border = f"+-{'-' * label_width}-+-{'-' * val_width}-+"
    lines = [border]
    for label, value in rows:
        lines.append(f"| {label:<{label_width}} | {value:<{val_width}} |")
    lines.append(border)
    return "\n".join(lines)


def run_evaluation(
    owner_db: Path,
    outsider_db: Path,
    *,
    engine_id: str = "fast_ml",
    preset: SensitivityPreset = SensitivityPreset.BALANCED,
    window_seconds: float = 15.0,
    registry: DetectorRegistry | None = None,
) -> list[tuple[DeviceKey, EvaluationReport]]:
    """Load owner/outsider archives, run chronological 70/15/15 eval per device, and return reports."""
    if not owner_db.is_file():
        raise FileNotFoundError(f"Owner archive not found: {owner_db}")
    if not outsider_db.is_file():
        raise FileNotFoundError(f"Outsider archive not found: {outsider_db}")

    reg = registry if registry is not None else default_registry()
    owner_archive = FeatureArchive(owner_db)
    outsider_archive = FeatureArchive(outsider_db)
    try:
        owner_keys = _discover_device_keys(owner_db, owner_archive)
        outsider_keys = _discover_device_keys(outsider_db, outsider_archive)
        if not owner_keys:
            raise ValueError(f"No feature windows found in owner archive: {owner_db}")
        if not outsider_keys:
            raise ValueError(f"No feature windows found in outsider archive: {outsider_db}")

        reports: list[tuple[DeviceKey, EvaluationReport]] = []
        for key in owner_keys:
            owner_windows = owner_archive.get_windows(key)
            if not owner_windows:
                continue
            outsider_sessions = _resolve_outsider_sessions(key, outsider_archive, outsider_keys)
            if not outsider_sessions:
                continue

            train, val, test_flat = _split_owner_chronological(owner_windows)
            dataset = SessionDataset(
                owner_train=train,
                owner_val=val,
                owner_test_sessions=split_sessions_by_gap(test_flat),
                outsider_sessions=outsider_sessions,
            )
            report = evaluate_sessions(
                lambda k=key: reg.create(engine_id, modality=k.modality, device_id=k.device_id),
                dataset,
                preset=preset,
                window_seconds=window_seconds,
            )
            reports.append((key, report))

        if not reports:
            raise ValueError("No matching modality/device pairs found between owner and outsider DBs")
        return reports
    finally:
        owner_archive.close()
        outsider_archive.close()


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for offline owner-vs-outsider calibration evaluation."""
    registry = default_registry()
    parser = _build_parser(registry.list_engines())
    args = parser.parse_args(argv)

    try:
        reports = run_evaluation(
            args.owner_db,
            args.outsider_db,
            engine_id=args.engine,
            preset=SensitivityPreset(args.preset),
            window_seconds=args.window_seconds,
            registry=registry,
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for idx, (key, report) in enumerate(reports):
        if idx > 0:
            print()
        print(_format_report(key, args.engine, report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
