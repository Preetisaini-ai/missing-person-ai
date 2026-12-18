"""
Create (or upgrade) the SQLite database.

Run from the project root:
    python -m database.init_db

Safe to run on the old database: missing columns are added, data is kept.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from core.database import get_stats, init_db  # noqa: E402

if __name__ == "__main__":
    init_db()
    print(f"Database ready: {config.DB_PATH}")
    print(get_stats())
