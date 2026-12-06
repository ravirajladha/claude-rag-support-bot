"""SQLite storage for qualified leads (one table, standard library only)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

LEAD_FIELDS = ("name", "email", "company_size", "use_case", "budget")

SCHEMA = """
CREATE TABLE IF NOT EXISTS leads (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT NOT NULL,
    email        TEXT NOT NULL,
    company_size TEXT,
    use_case     TEXT,
    budget       TEXT,
    created_at   TEXT NOT NULL
)
"""


class LeadStore:
    def __init__(self, db_path: str | Path):
        # A file path (not ":memory:"), because every call opens its own connection.
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        # A short-lived connection per call keeps this safe to use from FastAPI's thread pool.
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def save(self, lead: dict) -> int:
        """Insert a lead and return its id. Unknown keys are ignored."""
        values = [str(lead.get(field) or "").strip() for field in LEAD_FIELDS]
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO leads (name, email, company_size, use_case, budget, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (*values, created_at),
            )
            return int(cur.lastrowid)

    def list(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM leads ORDER BY id DESC").fetchall()
        return [dict(row) for row in rows]
