"""Headless CLI recorder and screen locker verification tool."""

import argparse
from collections import Counter
import os
from pathlib import Path
import queue
import secrets
import signal
import sys
import tempfile
import threading
import time

from bplock.features.extractor import FeatureExtractor
from bplock.platform.base import ScreenLockError
from bplock.platform.factory import create_platform_adapter
from bplock.storage.archive import FeatureArchive
from bplock.types import FeatureWindow, RawInputEvent

_MAX_QUEUE_SIZE = 8192


def _ensure_new_parent_dirs(parent: Path) -> None:
    missing_parents: list[Path] = []
    current = parent
    while not current.exists():
        missing_parents.append(current)
        if current == current.parent:
            break
        current = current.parent

    for directory in reversed(missing_parents):
        directory.mkdir(exist_ok=True)
        if os.name == "posix":
            os.chmod(directory, 0o700)


def _load_or_create_salt(db_path: Path) -> str:
    salt_path = db_path.with_name(f"{db_path.name}.salt")
    if salt_path.exists():
        existing = salt_path.read_text(encoding="utf-8").strip()
        if existing:
            if os.name == "posix":
                os.chmod(salt_path, 0o600)
            return existing

    _ensure_new_parent_dirs(salt_path.parent)
    salt = secrets.token_hex(16)
    fd, tmp_name = tempfile.mkstemp(
        dir=salt_path.parent,
        prefix=f".{salt_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    handle = None
    try:
        try:
            handle = os.fdopen(fd, "w", encoding="utf-8")
            handle.write(f"{salt}\n")
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            if handle is not None:
                handle.close()
            else:
                os.close(fd)
        if os.name == "posix":
            os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, salt_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return salt


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bplock-record",
        description="Record per-device timing-only feature windows or test OS screen locking.",
    )
    parser.add_argument(
        "--record",
        type=float,
        metavar="SECONDS",
        help="Record timing-only feature windows for SECONDS.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        metavar="PATH",
        help="SQLite FeatureArchive path (required with --record).",
    )
    parser.add_argument(
        "--salt",
        type=str,
        default=None,
        metavar="SALT",
        help="Device-ID hashing salt (defaults to persisted <db>.salt sidecar for --record).",
    )
    parser.add_argument(
        "--test-lock",
        action="store_true",
        help="Trigger and verify the OS screen locker immediately.",
    )
    return parser


def _drain_events(
    event_queue: queue.Queue[RawInputEvent],
    extractor: FeatureExtractor,
    archive: FeatureArchive,
    counts: Counter[tuple[str, str, str]],
) -> int:
    windows: list[FeatureWindow] = []
    drained = 0
    while True:
        try:
            event = event_queue.get_nowait()
        except queue.Empty:
            break
        drained += 1
        windows.extend(extractor.push(event))

    if windows:
        archive.add_windows(windows)
        for window in windows:
            counts[(window.modality.value, window.device_id, window.device_class.value)] += 1
    return drained


def main(argv: list[str] | None = None) -> int:
    """Entrypoint supporting --record <seconds> --db <path> and --test-lock."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.test_lock and args.record is not None:
        parser.error("--test-lock and --record cannot be combined")
    if not args.test_lock and args.record is None:
        parser.error("specify either --test-lock or --record <seconds> --db <path>")
    if args.record is not None:
        if args.record <= 0.0:
            parser.error("--record must be > 0")
        if args.db is None:
            parser.error("--db is required when using --record")
    if args.salt is not None and not args.salt.strip():
        parser.error("--salt must be non-empty")

    if args.salt is not None:
        salt = args.salt
    elif args.db is not None:
        salt = _load_or_create_salt(args.db)
    else:
        salt = secrets.token_hex(16)

    try:
        adapter = create_platform_adapter(salt)
    except NotImplementedError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.test_lock:
        try:
            adapter.locker.lock()
        except ScreenLockError as exc:
            print(f"Screen lock failed: {exc}", file=sys.stderr)
            return 1
        print(f"Screen lock succeeded on platform '{adapter.platform_name}'.")
        return 0

    stop_event = threading.Event()
    prev_handler = signal.getsignal(signal.SIGINT)

    def _on_sigint(_signum, _frame) -> None:
        stop_event.set()

    event_queue: queue.Queue[RawInputEvent] = queue.Queue(maxsize=_MAX_QUEUE_SIZE)
    extractor = FeatureExtractor(
        to_wall_time=lambda mono_ts: time.time() + (mono_ts - time.monotonic()),
    )
    archive = FeatureArchive(args.db)
    counts: Counter[tuple[str, str, str]] = Counter()
    started = False

    try:
        signal.signal(signal.SIGINT, _on_sigint)
        try:
            adapter.capture.start(event_queue)
            started = True
        except (OSError, RuntimeError, NotImplementedError) as exc:
            print(f"Capture failed: {exc}", file=sys.stderr)
            return 1

        deadline = time.monotonic() + args.record
        while not stop_event.is_set() and time.monotonic() < deadline:
            drained = _drain_events(event_queue, extractor, archive, counts)
            if drained == 0:
                remaining = max(0.0, deadline - time.monotonic())
                stop_event.wait(min(0.05, remaining))

        return 0
    finally:
        try:
            try:
                if started:
                    adapter.capture.stop()
            finally:
                try:
                    _drain_events(event_queue, extractor, archive, counts)
                    flushed = extractor.flush_all(time.monotonic())
                    if flushed:
                        archive.add_windows(flushed)
                        for window in flushed:
                            counts[
                                (window.modality.value, window.device_id, window.device_class.value)
                            ] += 1
                finally:
                    archive.close()
        finally:
            signal.signal(signal.SIGINT, prev_handler)

        if counts:
            for (modality, device_id, device_class), count in sorted(counts.items()):
                print(f"{modality} {device_id} ({device_class}): {count} window(s)")
        elif started:
            print("No completed windows recorded.")


if __name__ == "__main__":
    raise SystemExit(main())
