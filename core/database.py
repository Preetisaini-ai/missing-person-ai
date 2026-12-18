"""
SQLite storage.

Tables
------
persons         one row per registered photo (a person can have several
                photos; rows with the same `name` form one identity)
search_history  one row per search request

The schema is backward compatible with the first prototype: old databases
are upgraded in place by `init_db()` (new columns are added, nothing is
deleted).
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Iterator, List, Optional, Tuple

import numpy as np

import config

PERSON_COLUMNS = {
    "age": "INTEGER",
    "gender": "TEXT",
    "last_seen_location": "TEXT",
    "contact": "TEXT",
    "notes": "TEXT",
    "quality": "REAL",
    "created_at": "TEXT",
}

HISTORY_COLUMNS = {
    "query_image": "TEXT",
    "status": "TEXT",
    "matched_person_id": "INTEGER",
    "quality": "REAL",
    "latency_ms": "REAL",
    "created_at": "TEXT",
}


@contextmanager
def connect(db_path=None) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(db_path or config.DB_PATH))
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _add_missing_columns(conn, table: str, columns: dict) -> None:
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    for name, col_type in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {col_type}")


def init_db(db_path=None) -> None:
    with connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS persons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                image_path TEXT NOT NULL,
                embedding TEXT NOT NULL
            )""")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS search_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                searched_name TEXT,
                result TEXT,
                score REAL
            )""")
        _add_missing_columns(conn, "persons", PERSON_COLUMNS)
        _add_missing_columns(conn, "search_history", HISTORY_COLUMNS)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_persons_name ON persons(name)")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def add_person(name: str, image_path: str, embedding: np.ndarray, *,
               age: Optional[int] = None, gender: Optional[str] = None,
               last_seen_location: Optional[str] = None,
               contact: Optional[str] = None, notes: Optional[str] = None,
               quality: Optional[float] = None, db_path=None) -> int:
    with connect(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO persons (name, image_path, embedding, age, gender,
                   last_seen_location, contact, notes, quality, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (name, str(image_path), json.dumps(np.asarray(embedding).tolist()),
             age, gender, last_seen_location, contact, notes, quality, _now()),
        )
        return int(cur.lastrowid)


def load_embeddings(db_path=None) -> Tuple[List[int], List[str], np.ndarray]:
    """Return (ids, names, matrix[N, 512]) for all registered photos."""
    with connect(db_path) as conn:
        rows = conn.execute("SELECT id, name, embedding FROM persons").fetchall()
    if not rows:
        return [], [], np.zeros((0, 512), dtype=np.float32)
    ids = [r[0] for r in rows]
    names = [r[1] for r in rows]
    matrix = np.asarray([json.loads(r[2]) for r in rows], dtype=np.float32)
    return ids, names, matrix


def get_person(person_id: int, db_path=None) -> Optional[dict]:
    with connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """SELECT id, name, image_path, age, gender, last_seen_location,
                      contact, notes, quality, created_at
               FROM persons WHERE id = ?""", (person_id,)).fetchone()
    return dict(row) if row else None


def list_persons(limit: int = 100, offset: int = 0, query: str = "",
                 db_path=None) -> List[dict]:
    with connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """SELECT name, COUNT(*) AS photos, MIN(id) AS id,
                      MAX(last_seen_location) AS last_seen_location,
                      MAX(created_at) AS created_at
               FROM persons WHERE name LIKE ?
               GROUP BY name ORDER BY id DESC LIMIT ? OFFSET ?""",
            (f"%{query}%", limit, offset)).fetchall()
    return [dict(r) for r in rows]


def log_search(*, query_image: str, status: str, top_name: Optional[str],
               top_score: Optional[float], matched_person_id: Optional[int],
               quality: Optional[float], latency_ms: float, db_path=None) -> None:
    with connect(db_path) as conn:
        conn.execute(
            """INSERT INTO search_history (searched_name, result, score, query_image,
                   status, matched_person_id, quality, latency_ms, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (top_name, status, top_score, query_image, status,
             matched_person_id, quality, latency_ms, _now()),
        )


def get_history(limit: int = 200, db_path=None) -> List[dict]:
    with connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """SELECT id, created_at, status, searched_name AS top_match,
                      score, quality, latency_ms
               FROM search_history ORDER BY id DESC LIMIT ?""", (limit,)).fetchall()
    return [dict(r) for r in rows]


def get_stats(db_path=None) -> dict:
    with connect(db_path) as conn:
        photos = conn.execute("SELECT COUNT(*) FROM persons").fetchone()[0]
        identities = conn.execute("SELECT COUNT(DISTINCT name) FROM persons").fetchone()[0]
        searches = conn.execute("SELECT COUNT(*) FROM search_history").fetchone()[0]
        matches = conn.execute(
            "SELECT COUNT(*) FROM search_history WHERE status = 'match'").fetchone()[0]
        avg_latency = conn.execute(
            "SELECT AVG(latency_ms) FROM search_history WHERE latency_ms IS NOT NULL"
        ).fetchone()[0]
    return {
        "total_registered": identities,
        "total_photos": photos,
        "total_searches": searches,
        "total_matches": matches,
        "avg_latency_ms": round(avg_latency, 1) if avg_latency else None,
    }
