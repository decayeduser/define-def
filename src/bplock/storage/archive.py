"""Owner-only SQLite feature archive and anti-poisoning delayed commit buffer."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sqlite3
import threading

from bplock.types import DeviceClass, DeviceKey, FeatureWindow, Modality


@dataclass(frozen=True)
class DeviceRecord:
    """Persisted approval and first-seen metadata for an input device."""

    modality: Modality
    device_id: str
    device_class: DeviceClass
    approved: bool
    first_seen_bucket: int


def _ensure_owner_only_path(db_path: Path) -> None:
    """Create missing parent dirs (0o700) and DB file (0o600) on POSIX."""
    missing_parents: list[Path] = []
    current = db_path.parent
    while not current.exists():
        missing_parents.append(current)
        if current == current.parent:
            break
        current = current.parent

    for directory in reversed(missing_parents):
        directory.mkdir(exist_ok=True)
        if os.name == "posix":
            os.chmod(directory, 0o700)

    if os.name == "posix":
        if not db_path.exists():
            fd = os.open(db_path, os.O_CREAT | os.O_RDWR, 0o600)
            os.close(fd)
        os.chmod(db_path, 0o600)


class FeatureArchive:
    """SQLite-backed owner-only archive of aggregated numeric feature windows."""

    def __init__(self, db_path: Path, cap_per_device: int = 2000) -> None:
        if cap_per_device < 1:
            raise ValueError("cap_per_device must be >= 1")
        self._db_path = Path(db_path)
        self._cap_per_device = int(cap_per_device)
        self._lock = threading.RLock()
        self._closed = False

        _ensure_owner_only_path(self._db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feature_windows (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_bucket INTEGER NOT NULL,
                    modality TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    device_class TEXT NOT NULL,
                    event_count INTEGER NOT NULL,
                    features_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_feature_windows_device_id
                ON feature_windows (modality, device_id, id)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS devices (
                    modality TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    device_class TEXT NOT NULL,
                    approved INTEGER NOT NULL,
                    first_seen_bucket INTEGER NOT NULL,
                    PRIMARY KEY (modality, device_id)
                )
                """
            )

    def add_windows(self, windows: Sequence[FeatureWindow]) -> int:
        """Persist numeric feature windows and enforce the per-device FIFO rolling cap."""
        if not windows:
            return 0

        rows: list[tuple[int, str, str, str, int, str]] = []
        touched_devices: set[tuple[str, str]] = set()
        for window in windows:
            mod = window.modality.value
            touched_devices.add((mod, window.device_id))
            numeric_features = [float(value) for value in window.features]
            rows.append(
                (
                    int(window.timestamp_bucket),
                    mod,
                    window.device_id,
                    window.device_class.value,
                    int(window.event_count),
                    json.dumps(numeric_features),
                )
            )

        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO feature_windows (
                    timestamp_bucket,
                    modality,
                    device_id,
                    device_class,
                    event_count,
                    features_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            for modality, device_id in touched_devices:
                self._conn.execute(
                    """
                    DELETE FROM feature_windows
                    WHERE modality = ? AND device_id = ?
                      AND id NOT IN (
                          SELECT id FROM feature_windows
                          WHERE modality = ? AND device_id = ?
                          ORDER BY id DESC
                          LIMIT ?
                      )
                    """,
                    (modality, device_id, modality, device_id, self._cap_per_device),
                )
        return len(rows)

    def get_windows(self, key: DeviceKey, limit: int | None = None) -> list[FeatureWindow]:
        """Return stored windows for a device in chronological (oldest-to-newest) order."""
        if limit is not None:
            if limit < 0:
                raise ValueError("limit must be >= 0")
            if limit == 0:
                return []

        with self._lock:
            if limit is None:
                rows = self._conn.execute(
                    """
                    SELECT timestamp_bucket, modality, device_id, device_class, event_count, features_json
                    FROM feature_windows
                    WHERE modality = ? AND device_id = ?
                    ORDER BY id ASC
                    """,
                    (key.modality.value, key.device_id),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT timestamp_bucket, modality, device_id, device_class, event_count, features_json
                    FROM (
                        SELECT id, timestamp_bucket, modality, device_id, device_class, event_count, features_json
                        FROM feature_windows
                        WHERE modality = ? AND device_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                    )
                    ORDER BY id ASC
                    """,
                    (key.modality.value, key.device_id, int(limit)),
                ).fetchall()

        return [
            FeatureWindow(
                timestamp_bucket=int(timestamp_bucket),
                modality=Modality(modality),
                device_id=str(device_id),
                device_class=DeviceClass(device_class),
                event_count=int(event_count),
                features=tuple(float(v) for v in json.loads(features_json)),
            )
            for timestamp_bucket, modality, device_id, device_class, event_count, features_json in rows
        ]

    def count_windows(self, key: DeviceKey) -> int:
        """Count stored feature windows for a given (modality, device_id) key."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*)
                FROM feature_windows
                WHERE modality = ? AND device_id = ?
                """,
                (key.modality.value, key.device_id),
            ).fetchone()
        return int(row[0]) if row is not None else 0

    def list_devices(self) -> list[DeviceRecord]:
        """List all persisted device records ordered by modality and device_id."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT modality, device_id, device_class, approved, first_seen_bucket
                FROM devices
                ORDER BY modality ASC, device_id ASC
                """
            ).fetchall()

        return [
            DeviceRecord(
                modality=Modality(modality),
                device_id=str(device_id),
                device_class=DeviceClass(device_class),
                approved=bool(approved),
                first_seen_bucket=int(first_seen_bucket),
            )
            for modality, device_id, device_class, approved, first_seen_bucket in rows
        ]

    def is_device_approved(self, key: DeviceKey) -> bool:
        """Return whether the specified device is approved in the archive."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT approved
                FROM devices
                WHERE modality = ? AND device_id = ?
                """,
                (key.modality.value, key.device_id),
            ).fetchone()
        return bool(row[0]) if row is not None else False

    def set_device_approved(
        self,
        key: DeviceKey,
        device_class: DeviceClass,
        approved: bool,
        now_bucket: int = 0,
    ) -> None:
        """Insert or update a device's approval status, preserving first_seen_bucket."""
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO devices (modality, device_id, device_class, approved, first_seen_bucket)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(modality, device_id) DO UPDATE SET
                    device_class = excluded.device_class,
                    approved = excluded.approved
                """,
                (
                    key.modality.value,
                    key.device_id,
                    device_class.value,
                    1 if approved else 0,
                    int(now_bucket),
                ),
            )

    def wipe(self) -> None:
        """Delete all stored feature windows and device records."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM feature_windows")
            self._conn.execute("DELETE FROM devices")

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True


class DelayedCommitBuffer:
    """In-memory staging buffer that delays committing safe windows to prevent poisoning."""

    def __init__(self, archive: FeatureArchive, delay_seconds: float = 300.0) -> None:
        if delay_seconds < 0.0:
            raise ValueError("delay_seconds must be >= 0.0")
        self._archive = archive
        self._delay_seconds = float(delay_seconds)
        self._pending: deque[tuple[float, FeatureWindow]] = deque()

    def stage(self, window: FeatureWindow, now: float) -> None:
        """Stage a safe-scored feature window for delayed commit."""
        self._pending.append((float(now), window))

    def flush_mature(self, now: float) -> int:
        """Commit all staged windows whose age meets or exceeds delay_seconds in FIFO order."""
        if not self._pending:
            return 0

        now_ts = float(now)
        mature: list[FeatureWindow] = []
        remaining: deque[tuple[float, FeatureWindow]] = deque()

        for staged_at, window in self._pending:
            if (now_ts - staged_at) >= self._delay_seconds:
                mature.append(window)
            else:
                remaining.append((staged_at, window))

        if not mature:
            return 0

        self._archive.add_windows(mature)
        self._pending = remaining
        return len(mature)

    def discard_all(self) -> int:
        """Discard all unmatured staged windows and return the number dropped."""
        dropped = len(self._pending)
        self._pending.clear()
        return dropped

    def pending_count(self) -> int:
        """Return the number of windows currently waiting in the staging buffer."""
        return len(self._pending)
