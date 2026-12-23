import json
import os
import sqlite3
import stat
from pathlib import Path

import pytest

from bplock.storage.archive import DelayedCommitBuffer, DeviceRecord, FeatureArchive
from bplock.types import DeviceClass, DeviceKey, FeatureWindow, Modality


def _win(
    bucket: int,
    device_id: str = "kb1",
    val: float = 1.0,
    modality: Modality = Modality.KEYBOARD,
    device_class: DeviceClass = DeviceClass.KEYBOARD,
) -> FeatureWindow:
    return FeatureWindow(
        timestamp_bucket=bucket,
        modality=modality,
        device_id=device_id,
        device_class=device_class,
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


def test_archive_creates_missing_parent_dir_with_owner_only_perms(tmp_path: Path):
    parent = tmp_path / "nested" / "secure"
    db_path = parent / "bplock.db"
    archive = FeatureArchive(db_path)
    if os.name == "posix":
        assert stat.S_IMODE(parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(db_path.stat().st_mode) == 0o600
    archive.close()


def test_archive_partitions_cap_by_modality_and_device_and_respects_limit(tmp_path: Path):
    db_path = tmp_path / "bplock.db"
    archive = FeatureArchive(db_path, cap_per_device=4)
    kb1 = DeviceKey(Modality.KEYBOARD, "dev1")
    ptr1 = DeviceKey(Modality.POINTER, "dev1")

    archive.add_windows(
        [_win(i, device_id="dev1", val=float(i)) for i in range(6)]
        + [
            _win(
                i,
                device_id="dev1",
                val=float(i + 10),
                modality=Modality.POINTER,
                device_class=DeviceClass.MOUSE,
            )
            for i in range(3)
        ]
    )

    assert archive.count_windows(kb1) == 4
    assert archive.count_windows(ptr1) == 3
    assert [w.timestamp_bucket for w in archive.get_windows(kb1)] == [2, 3, 4, 5]
    assert [w.timestamp_bucket for w in archive.get_windows(kb1, limit=2)] == [4, 5]
    assert archive.get_windows(kb1, limit=0) == []

    # Verify SQLite only persists numeric feature arrays and preserves DeviceRecord metadata
    archive.set_device_approved(kb1, DeviceClass.KEYBOARD, False, now_bucket=50)
    archive.set_device_approved(kb1, DeviceClass.KEYBOARD, True, now_bucket=99)
    archive.set_device_approved(ptr1, DeviceClass.MOUSE, True, now_bucket=60)
    devices = archive.list_devices()
    assert devices == [
        DeviceRecord(
            modality=Modality.KEYBOARD,
            device_id="dev1",
            device_class=DeviceClass.KEYBOARD,
            approved=True,
            first_seen_bucket=50,
        ),
        DeviceRecord(
            modality=Modality.POINTER,
            device_id="dev1",
            device_class=DeviceClass.MOUSE,
            approved=True,
            first_seen_bucket=60,
        ),
    ]
    archive.close()

    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT features_json FROM feature_windows").fetchall()
    conn.close()
    for (features_json,) in rows:
        parsed = json.loads(features_json)
        assert isinstance(parsed, list)
        assert all(isinstance(v, (int, float)) for v in parsed)


def test_archive_validates_arguments_and_persists_across_reopen(tmp_path: Path):
    db_path = tmp_path / "bplock.db"
    with pytest.raises(ValueError):
        FeatureArchive(db_path, cap_per_device=0)

    archive = FeatureArchive(db_path, cap_per_device=10)
    assert archive.add_windows([]) == 0
    archive.add_windows([_win(10, val=2.5)])
    archive.set_device_approved(DeviceKey(Modality.KEYBOARD, "kb1"), DeviceClass.KEYBOARD, True, now_bucket=10)
    archive.close()

    reopened = FeatureArchive(db_path, cap_per_device=10)
    key = DeviceKey(Modality.KEYBOARD, "kb1")
    assert reopened.is_device_approved(key) is True
    windows = reopened.get_windows(key)
    assert len(windows) == 1
    assert windows[0].features == tuple([2.5] * 12)
    with pytest.raises(ValueError):
        reopened.get_windows(key, limit=-1)
    reopened.close()


def test_delayed_commit_buffer_fifo_commit_and_empty_operations(tmp_path: Path):
    archive = FeatureArchive(tmp_path / "bplock.db")
    with pytest.raises(ValueError):
        DelayedCommitBuffer(archive, delay_seconds=-1.0)

    buf = DelayedCommitBuffer(archive, delay_seconds=300.0)
    assert buf.pending_count() == 0
    assert buf.flush_mature(now=5000.0) == 0
    assert buf.discard_all() == 0

    buf.stage(_win(1, val=1.0), now=100.0)
    buf.stage(_win(2, val=2.0), now=150.0)
    buf.stage(_win(3, val=3.0), now=250.0)
    assert buf.pending_count() == 3

    committed = buf.flush_mature(now=450.0)
    assert committed == 2
    assert buf.pending_count() == 1
    stored = archive.get_windows(DeviceKey(Modality.KEYBOARD, "kb1"))
    assert [w.timestamp_bucket for w in stored] == [1, 2]
    archive.close()
