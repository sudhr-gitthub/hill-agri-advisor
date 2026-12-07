"""SQLite cache for external weather and elevation API responses."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config

DEFAULT_CACHE_DB = config.DATA_DIR / "api_cache.db"


def _connect(db_path: Path = DEFAULT_CACHE_DB) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS api_cache (
            cache_key TEXT PRIMARY KEY,
            location_id TEXT NOT NULL,
            day_str TEXT NOT NULL,
            endpoint TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            saved_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def set_cached(
    cache_key: str,
    location_id: str,
    day_str: str,
    endpoint: str,
    payload: dict[str, Any],
    db_path: Path = DEFAULT_CACHE_DB,
) -> None:
    """Store or update an API response in SQLite."""
    now_iso = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO api_cache (cache_key, location_id, day_str, endpoint, payload_json, saved_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                payload_json = excluded.payload_json,
                saved_at = excluded.saved_at
            """,
            (cache_key, location_id, day_str, endpoint, json.dumps(payload), now_iso),
        )
        conn.commit()


def get_cached(
    cache_key: str,
    db_path: Path = DEFAULT_CACHE_DB,
) -> tuple[dict[str, Any], float] | None:
    """Return (payload_dict, age_seconds) from cache, or None if not found."""
    if not db_path.exists():
        return None
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT payload_json, saved_at FROM api_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
    if row is None:
        return None
    payload = json.loads(row[0])
    saved_dt = datetime.fromisoformat(row[1])
    age_s = max(0.0, (datetime.now(timezone.utc) - saved_dt).total_seconds())
    return payload, round(age_s, 2)
