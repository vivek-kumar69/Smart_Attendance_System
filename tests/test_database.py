"""Database: schema, relational constraints, cascade deletes, backup."""
import sqlite3

import numpy as np
import pytest

from app.database import Database


@pytest.fixture
def db(tmp_path):
    return Database(tmp_path / "t.db")


def test_schema_tables_and_view(db):
    with db.connect() as con:
        names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")}
    assert {"students", "face_embeddings", "lectures", "attendance", "event_log", "v_attendance_report"} <= names
    assert db.integrity_ok()


def test_foreign_keys_enforced(db):
    with pytest.raises(sqlite3.IntegrityError):
        db.add_embedding(999, np.ones(128), "m", "enroll", 1.0, None, "2026-01-01 00:00:00")


def test_roll_number_unique_case_insensitive(db):
    db.add_student("A", "R1", "2026-01-01 00:00:00")
    with pytest.raises(sqlite3.IntegrityError):
        db.add_student("B", "r1", "2026-01-01 00:00:00")


def test_empty_name_rejected_by_db(db):
    with pytest.raises(sqlite3.IntegrityError):
        db.add_student("   ", "R2", "2026-01-01 00:00:00")


def test_attendance_value_must_match_stages(db):
    sid = db.add_student("A", "R1", "x")
    lid = db.create_lecture("S", "L", "", "2026-01-01", "2026-01-01 09:00:00", 60, 15, 10)
    with db.connect() as con, pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO attendance(lecture_id, student_id, initial_checkin_time, attendance_value) "
                    "VALUES (?, ?, '2026-01-01 09:01:00', 1.0)", (lid, sid))
    with db.connect() as con, pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO attendance(lecture_id, student_id, attendance_value) VALUES (?, ?, 0.7)",
                    (lid, sid))


def test_one_row_per_student_per_lecture(db):
    sid = db.add_student("A", "R1", "2026-01-01 00:00:00")
    lid = db.create_lecture("S", "L", "", "2026-01-01", "2026-01-01 09:00:00", 60, 15, 10)
    assert db.record_initial(lid, sid, "2026-01-01 09:01:00", 0.8) is True
    assert db.record_initial(lid, sid, "2026-01-01 09:02:00", 0.9) is False
    with db.connect() as con, pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO attendance(lecture_id, student_id, attendance_value) VALUES (?, ?, 0.0)",
                    (lid, sid))
    assert len(db.lecture_attendance(lid)) == 1


def test_only_one_active_lecture(db):
    db.create_lecture("S", "L1", "", "d", "2026-01-01 09:00:00", 60, 15, 10)
    with pytest.raises(sqlite3.IntegrityError):
        db.create_lecture("S", "L2", "", "d", "2026-01-01 09:00:00", 60, 15, 10)


def test_delete_student_cascades(db):
    sid = db.add_student("A", "R1", "x")
    db.add_embedding(sid, np.ones(128), "m", "enroll", 1.0, None, "x")
    lid = db.create_lecture("S", "L", "", "d", "2026-01-01 09:00:00", 60, 15, 10)
    db.record_initial(lid, sid, "2026-01-01 09:01:00", 0.8)
    db.delete_student(sid)
    assert db.list_embeddings() == [] and db.lecture_attendance(lid) == []


def test_embedding_roundtrip(db):
    sid = db.add_student("A", "R1", "x")
    v = np.random.default_rng(0).normal(size=128).astype(np.float32)
    db.add_embedding(sid, v, "m", "enroll", 1.0, None, "x")
    from app.database import blob_to_vec
    assert np.allclose(blob_to_vec(db.list_embeddings(sid)[0]["vector"]), v)


def test_backup(db, tmp_path):
    db.add_student("A", "R1", "x")
    dest = tmp_path / "backup.db"
    db.backup_to(dest)
    assert Database(dest).get_student_by_roll("R1")["name"] == "A"
