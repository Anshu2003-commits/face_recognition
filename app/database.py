"""SQLite persistence for people, their face embeddings and attendance records."""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS persons (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    employee_id TEXT NOT NULL UNIQUE,
    department  TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id  INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    vector     BLOB NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attendance (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id  INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    day        TEXT NOT NULL,
    first_seen TEXT NOT NULL,
    last_seen  TEXT NOT NULL,
    confidence REAL NOT NULL,
    UNIQUE (person_id, day)
);
CREATE INDEX IF NOT EXISTS idx_attendance_day ON attendance(day);
CREATE INDEX IF NOT EXISTS idx_embeddings_person ON embeddings(person_id);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(SCHEMA)

    @contextmanager
    def _tx(self):
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------ persons
    def add_person(self, name: str, employee_id: str, department: str = "") -> int:
        with self._tx() as c:
            cur = c.execute(
                "INSERT INTO persons (name, employee_id, department, created_at) VALUES (?,?,?,?)",
                (name.strip(), employee_id.strip(), department.strip(), _now()))
            return int(cur.lastrowid)

    def get_person(self, person_id: int) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                """SELECT p.*, COUNT(e.id) AS samples FROM persons p
                   LEFT JOIN embeddings e ON e.person_id = p.id
                   WHERE p.id = ? GROUP BY p.id""", (person_id,)).fetchone()
        return dict(row) if row else None

    def list_persons(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT p.*, COUNT(e.id) AS samples FROM persons p
                   LEFT JOIN embeddings e ON e.person_id = p.id
                   GROUP BY p.id ORDER BY p.name COLLATE NOCASE""").fetchall()
        return [dict(r) for r in rows]

    def delete_person(self, person_id: int) -> bool:
        with self._tx() as c:
            return c.execute("DELETE FROM persons WHERE id = ?", (person_id,)).rowcount > 0

    # ------------------------------------------------------------------ embeddings
    def add_embedding(self, person_id: int, vector: np.ndarray) -> None:
        blob = np.asarray(vector, dtype=np.float32).tobytes()
        with self._tx() as c:
            c.execute("INSERT INTO embeddings (person_id, vector, created_at) VALUES (?,?,?)",
                      (person_id, blob, _now()))

    def all_embeddings(self) -> list[tuple[int, np.ndarray]]:
        with self._lock:
            rows = self._conn.execute("SELECT person_id, vector FROM embeddings").fetchall()
        return [(r["person_id"], np.frombuffer(r["vector"], dtype=np.float32)) for r in rows]

    # ------------------------------------------------------------------ attendance
    def mark_attendance(self, person_id: int, confidence: float, cooldown_s: int = 60,
                        when: datetime | None = None) -> str:
        """Record a sighting. Returns 'checked_in', 'updated' or 'cooldown'."""
        when = when or datetime.now()
        day, ts = when.date().isoformat(), when.isoformat(timespec="seconds")
        with self._tx() as c:
            row = c.execute("SELECT id, last_seen, confidence FROM attendance WHERE person_id=? AND day=?",
                            (person_id, day)).fetchone()
            if row is None:
                c.execute("""INSERT INTO attendance (person_id, day, first_seen, last_seen, confidence)
                             VALUES (?,?,?,?,?)""", (person_id, day, ts, ts, confidence))
                return "checked_in"
            if (when - datetime.fromisoformat(row["last_seen"])).total_seconds() < cooldown_s:
                return "cooldown"
            c.execute("UPDATE attendance SET last_seen=?, confidence=MAX(confidence, ?) WHERE id=?",
                      (ts, confidence, row["id"]))
            return "updated"

    def attendance_for(self, day: date) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT a.day, a.first_seen, a.last_seen, a.confidence,
                          p.id AS person_id, p.name, p.employee_id, p.department
                   FROM attendance a JOIN persons p ON p.id = a.person_id
                   WHERE a.day = ? ORDER BY a.first_seen""", (day.isoformat(),)).fetchall()
        return [dict(r) for r in rows]

    def daily_counts(self, days: int = 7, today: date | None = None) -> list[dict]:
        today = today or date.today()
        start = today - timedelta(days=days - 1)
        with self._lock:
            rows = self._conn.execute(
                "SELECT day, COUNT(*) AS n FROM attendance WHERE day >= ? GROUP BY day",
                (start.isoformat(),)).fetchall()
        counts = {r["day"]: r["n"] for r in rows}
        return [{"day": (start + timedelta(days=i)).isoformat(),
                 "count": counts.get((start + timedelta(days=i)).isoformat(), 0)} for i in range(days)]

    def count_persons(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM persons").fetchone()[0]
