"""SQLite persistence layer.

Relational design
-----------------
students 1──* face_embeddings      (ON DELETE CASCADE: deleting a student
students 1──* attendance *──1 lectures      removes their biometric data)

Integrity is enforced in the database itself, not only in Python:
* UNIQUE(roll_number), UNIQUE(lecture_id, student_id) -> one attendance row
  per student per lecture, so duplicates are impossible even under races.
* CHECK constraints tie attendance_value to the two check-in stages:
  value = 0.5 * (initial done) + 0.5 * (final done).
"""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    student_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    roll_number     TEXT    NOT NULL UNIQUE COLLATE NOCASE,
    name            TEXT    NOT NULL CHECK (length(trim(name)) > 0),
    department      TEXT    DEFAULT '',
    email           TEXT    DEFAULT '',
    notes           TEXT    DEFAULT '',
    enrollment_date TEXT    NOT NULL,
    active          INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1))
);

CREATE TABLE IF NOT EXISTS face_embeddings (
    embedding_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id      INTEGER NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
    vector          BLOB    NOT NULL,
    dim             INTEGER NOT NULL CHECK (dim > 0),
    model           TEXT    NOT NULL,
    source          TEXT    NOT NULL CHECK (source IN ('enroll', 'upload', 'auto')),
    quality         REAL,
    image_path      TEXT,
    capture_date    TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_emb_student ON face_embeddings(student_id);

CREATE TABLE IF NOT EXISTS lectures (
    lecture_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    subject              TEXT    NOT NULL CHECK (length(trim(subject)) > 0),
    lecture_name         TEXT    NOT NULL CHECK (length(trim(lecture_name)) > 0),
    lecturer             TEXT    DEFAULT '',
    date                 TEXT    NOT NULL,
    start_time           TEXT    NOT NULL,
    duration_minutes     INTEGER NOT NULL CHECK (duration_minutes > 0),
    initial_window_minutes INTEGER NOT NULL CHECK (initial_window_minutes > 0),
    final_window_minutes INTEGER NOT NULL CHECK (final_window_minutes > 0),
    end_time             TEXT,
    status               TEXT    NOT NULL DEFAULT 'active'
                         CHECK (status IN ('active', 'closed', 'cancelled'))
);
-- at most one running lecture at a time (one camera)
CREATE UNIQUE INDEX IF NOT EXISTS idx_one_active_lecture
    ON lectures(status) WHERE status = 'active';

CREATE TABLE IF NOT EXISTS attendance (
    attendance_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    lecture_id           INTEGER NOT NULL REFERENCES lectures(lecture_id) ON DELETE CASCADE,
    student_id           INTEGER NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
    initial_checkin_time TEXT,
    final_checkin_time   TEXT,
    initial_confidence   REAL CHECK (initial_confidence IS NULL OR initial_confidence BETWEEN -1 AND 1),
    final_confidence     REAL CHECK (final_confidence IS NULL OR final_confidence BETWEEN -1 AND 1),
    attendance_value     REAL NOT NULL DEFAULT 0.0 CHECK (attendance_value IN (0.0, 0.5, 1.0)),
    UNIQUE (lecture_id, student_id),
    CHECK (attendance_value =
           0.5 * (initial_checkin_time IS NOT NULL) + 0.5 * (final_checkin_time IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS idx_att_student ON attendance(student_id);

CREATE TABLE IF NOT EXISTS event_log (
    event_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT NOT NULL,
    event      TEXT NOT NULL,
    lecture_id INTEGER,
    student_id INTEGER,
    details    TEXT DEFAULT ''
);

CREATE VIEW IF NOT EXISTS v_attendance_report AS
SELECT a.attendance_id, a.lecture_id, l.subject, l.lecture_name, l.lecturer, l.date,
       s.student_id, s.name, s.roll_number,
       a.initial_checkin_time, a.initial_confidence,
       a.final_checkin_time, a.final_confidence, a.attendance_value
FROM attendance a
JOIN lectures l ON l.lecture_id = a.lecture_id
JOIN students s ON s.student_id = a.student_id;

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def vec_to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def blob_to_vec(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


class Database:
    def __init__(self, path: Path | str):
        self.path = str(path)
        self._write_lock = threading.RLock()
        with self.connect() as con:
            con.executescript(SCHEMA)
            con.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
                        (str(SCHEMA_VERSION),))

    @contextmanager
    def connect(self):
        con = sqlite3.connect(self.path, timeout=10)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("PRAGMA journal_mode = WAL")
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    @contextmanager
    def write(self):
        """Serialise writers inside this process (SQLite allows one writer)."""
        with self._write_lock, self.connect() as con:
            yield con

    # ------------------------------------------------------------------ students
    def add_student(self, name, roll_number, enrollment_date, department="", email="", notes="") -> int:
        with self.write() as con:
            cur = con.execute(
                "INSERT INTO students(name, roll_number, department, email, notes, enrollment_date) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (name.strip(), roll_number.strip(), department, email, notes, enrollment_date))
            return cur.lastrowid

    def update_student(self, student_id, **fields):
        allowed = {"name", "roll_number", "department", "email", "notes", "active"}
        sets = {k: v for k, v in fields.items() if k in allowed}
        if not sets:
            return
        cols = ", ".join(f"{k} = ?" for k in sets)
        with self.write() as con:
            con.execute(f"UPDATE students SET {cols} WHERE student_id = ?", (*sets.values(), student_id))

    def get_student(self, student_id):
        with self.connect() as con:
            return con.execute("SELECT * FROM students WHERE student_id = ?", (student_id,)).fetchone()

    def get_student_by_roll(self, roll):
        with self.connect() as con:
            return con.execute("SELECT * FROM students WHERE roll_number = ?", (roll.strip(),)).fetchone()

    def list_students(self, include_inactive=True):
        q = ("SELECT s.*, (SELECT COUNT(*) FROM face_embeddings e WHERE e.student_id = s.student_id) "
             "AS sample_count FROM students s")
        if not include_inactive:
            q += " WHERE s.active = 1"
        q += " ORDER BY s.roll_number"
        with self.connect() as con:
            return con.execute(q).fetchall()

    def delete_student(self, student_id):
        with self.write() as con:
            con.execute("DELETE FROM students WHERE student_id = ?", (student_id,))

    # ---------------------------------------------------------------- embeddings
    def add_embedding(self, student_id, vector, model, source, quality, image_path, capture_date) -> int:
        vector = np.asarray(vector, dtype=np.float32)
        with self.write() as con:
            cur = con.execute(
                "INSERT INTO face_embeddings(student_id, vector, dim, model, source, quality, image_path, "
                "capture_date) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (student_id, vec_to_blob(vector), int(vector.size), model, source, quality, image_path,
                 capture_date))
            return cur.lastrowid

    def list_embeddings(self, student_id=None, model=None):
        q = "SELECT e.* FROM face_embeddings e JOIN students s ON s.student_id = e.student_id WHERE 1=1"
        args = []
        if student_id is not None:
            q += " AND e.student_id = ?"
            args.append(student_id)
        else:
            q += " AND s.active = 1"
        if model:
            q += " AND e.model = ?"
            args.append(model)
        q += " ORDER BY e.embedding_id"
        with self.connect() as con:
            return con.execute(q, args).fetchall()

    def count_embeddings(self, student_id, source=None) -> int:
        q = "SELECT COUNT(*) FROM face_embeddings WHERE student_id = ?"
        args = [student_id]
        if source:
            q += " AND source = ?"
            args.append(source)
        with self.connect() as con:
            return con.execute(q, args).fetchone()[0]

    def get_embedding(self, embedding_id):
        with self.connect() as con:
            return con.execute("SELECT * FROM face_embeddings WHERE embedding_id = ?",
                               (embedding_id,)).fetchone()

    def delete_embedding(self, embedding_id):
        with self.write() as con:
            con.execute("DELETE FROM face_embeddings WHERE embedding_id = ?", (embedding_id,))

    def delete_embeddings_for_student(self, student_id):
        with self.write() as con:
            con.execute("DELETE FROM face_embeddings WHERE student_id = ?", (student_id,))

    # ------------------------------------------------------------------ lectures
    def create_lecture(self, subject, lecture_name, lecturer, date, start_time, duration_minutes,
                       initial_window_minutes, final_window_minutes) -> int:
        with self.write() as con:
            cur = con.execute(
                "INSERT INTO lectures(subject, lecture_name, lecturer, date, start_time, duration_minutes, "
                "initial_window_minutes, final_window_minutes, status) VALUES (?,?,?,?,?,?,?,?, 'active')",
                (subject, lecture_name, lecturer, date, start_time, duration_minutes,
                 initial_window_minutes, final_window_minutes))
            return cur.lastrowid

    def get_lecture(self, lecture_id):
        with self.connect() as con:
            return con.execute("SELECT * FROM lectures WHERE lecture_id = ?", (lecture_id,)).fetchone()

    def get_active_lecture(self):
        with self.connect() as con:
            return con.execute("SELECT * FROM lectures WHERE status = 'active'").fetchone()

    def list_lectures(self, limit=500):
        with self.connect() as con:
            return con.execute(
                "SELECT l.*, "
                " (SELECT COUNT(*) FROM attendance a WHERE a.lecture_id = l.lecture_id AND a.attendance_value = 1.0) AS full_count,"
                " (SELECT COUNT(*) FROM attendance a WHERE a.lecture_id = l.lecture_id AND a.attendance_value = 0.5) AS half_count,"
                " (SELECT COUNT(*) FROM attendance a WHERE a.lecture_id = l.lecture_id AND a.attendance_value = 0.0) AS absent_count "
                "FROM lectures l ORDER BY l.lecture_id DESC LIMIT ?", (limit,)).fetchall()

    def close_lecture(self, lecture_id, end_time, status="closed"):
        with self.write() as con:
            con.execute("UPDATE lectures SET status = ?, end_time = ? WHERE lecture_id = ? AND status = 'active'",
                        (status, end_time, lecture_id))

    def subjects(self):
        with self.connect() as con:
            return [r[0] for r in con.execute("SELECT DISTINCT subject FROM lectures ORDER BY subject")]

    # ---------------------------------------------------------------- attendance
    def get_attendance(self, lecture_id, student_id):
        with self.connect() as con:
            return con.execute("SELECT * FROM attendance WHERE lecture_id = ? AND student_id = ?",
                               (lecture_id, student_id)).fetchone()

    def record_initial(self, lecture_id, student_id, ts, confidence) -> bool:
        """0.0 -> 0.5. Returns False if the student already has an initial check-in."""
        with self.write() as con:
            row = con.execute("SELECT * FROM attendance WHERE lecture_id = ? AND student_id = ?",
                              (lecture_id, student_id)).fetchone()
            if row is None:
                con.execute(
                    "INSERT INTO attendance(lecture_id, student_id, initial_checkin_time, initial_confidence, "
                    "attendance_value) VALUES (?, ?, ?, ?, 0.5)", (lecture_id, student_id, ts, confidence))
                return True
            if row["initial_checkin_time"] is not None:
                return False
            # a 0.0 placeholder row exists
            con.execute(
                "UPDATE attendance SET initial_checkin_time = ?, initial_confidence = ?, "
                "attendance_value = 0.5 * 1 + 0.5 * (final_checkin_time IS NOT NULL) WHERE attendance_id = ?",
                (ts, confidence, row["attendance_id"]))
            return True

    def record_final(self, lecture_id, student_id, ts, confidence) -> str:
        """Second stage. Returns 'full' (0.5->1.0), 'final_only' (0.0->0.5) or 'duplicate'."""
        with self.write() as con:
            row = con.execute("SELECT * FROM attendance WHERE lecture_id = ? AND student_id = ?",
                              (lecture_id, student_id)).fetchone()
            if row is None:
                con.execute(
                    "INSERT INTO attendance(lecture_id, student_id, final_checkin_time, final_confidence, "
                    "attendance_value) VALUES (?, ?, ?, ?, 0.5)", (lecture_id, student_id, ts, confidence))
                return "final_only"
            if row["final_checkin_time"] is not None:
                return "duplicate"
            had_initial = row["initial_checkin_time"] is not None
            con.execute(
                "UPDATE attendance SET final_checkin_time = ?, final_confidence = ?, attendance_value = ? "
                "WHERE attendance_id = ?", (ts, confidence, 1.0 if had_initial else 0.5, row["attendance_id"]))
            return "full" if had_initial else "final_only"

    def mark_absentees(self, lecture_id):
        """At lecture close: every active student without a row gets an explicit 0.0."""
        with self.write() as con:
            con.execute(
                "INSERT OR IGNORE INTO attendance(lecture_id, student_id, attendance_value) "
                "SELECT ?, student_id, 0.0 FROM students WHERE active = 1", (lecture_id,))

    def lecture_attendance(self, lecture_id):
        with self.connect() as con:
            return con.execute(
                "SELECT * FROM v_attendance_report WHERE lecture_id = ? "
                "ORDER BY attendance_value DESC, initial_checkin_time, roll_number", (lecture_id,)).fetchall()

    def report(self, student_id=None, subject=None, date_from=None, date_to=None, lecture_id=None):
        q = "SELECT * FROM v_attendance_report WHERE 1=1"
        args = []
        if student_id:
            q += " AND student_id = ?"
            args.append(student_id)
        if subject:
            q += " AND subject = ?"
            args.append(subject)
        if date_from:
            q += " AND date >= ?"
            args.append(date_from)
        if date_to:
            q += " AND date <= ?"
            args.append(date_to)
        if lecture_id:
            q += " AND lecture_id = ?"
            args.append(lecture_id)
        q += " ORDER BY date DESC, lecture_id DESC, roll_number"
        with self.connect() as con:
            return con.execute(q, args).fetchall()

    # ------------------------------------------------------------------- misc
    def log(self, ts, event, lecture_id=None, student_id=None, details=""):
        with self.write() as con:
            con.execute("INSERT INTO event_log(ts, event, lecture_id, student_id, details) VALUES (?,?,?,?,?)",
                        (ts, event, lecture_id, student_id, details))

    def recent_events(self, lecture_id=None, limit=50):
        q = "SELECT * FROM event_log"
        args = []
        if lecture_id:
            q += " WHERE lecture_id = ?"
            args.append(lecture_id)
        q += " ORDER BY event_id DESC LIMIT ?"
        args.append(limit)
        with self.connect() as con:
            return con.execute(q, args).fetchall()

    def stats(self):
        with self.connect() as con:
            one = lambda q: con.execute(q).fetchone()[0]  # noqa: E731
            return {
                "students": one("SELECT COUNT(*) FROM students WHERE active = 1"),
                "embeddings": one("SELECT COUNT(*) FROM face_embeddings"),
                "lectures": one("SELECT COUNT(*) FROM lectures"),
                "records": one("SELECT COUNT(*) FROM attendance"),
            }

    def backup_to(self, dest_path: Path | str):
        """Consistent online backup using SQLite's backup API."""
        with self.connect() as src:
            dst = sqlite3.connect(str(dest_path))
            try:
                src.backup(dst)
            finally:
                dst.close()

    def integrity_ok(self) -> bool:
        with self.connect() as con:
            return con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
