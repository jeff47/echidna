from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path


class SharedNcbiRateLimit:
    """Pace NCBI requests across workers on the same host."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def wait(self, interval: float) -> None:
        try:
            self.db_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.db_path, timeout=5.0)) as connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ncbi_request_budget (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        started_at REAL NOT NULL,
                        interval REAL NOT NULL
                    )
                    """
                )
                while True:
                    # Reserve only when a request can start. Release the lock while waiting.
                    with connection:
                        connection.execute("BEGIN IMMEDIATE")
                        now = time.monotonic()
                        previous = connection.execute(
                            "SELECT started_at, interval FROM ncbi_request_budget WHERE id = 1"
                        ).fetchone()
                        delay = 0.0
                        # A timestamp ahead of the monotonic clock is stale after a reboot.
                        if previous is not None and previous[0] <= now:
                            delay = previous[0] + previous[1] - now
                        if delay <= 0:
                            connection.execute(
                                """
                                INSERT INTO ncbi_request_budget (id, started_at, interval) VALUES (1, ?, ?)
                                ON CONFLICT(id) DO UPDATE SET
                                    started_at = excluded.started_at,
                                    interval = excluded.interval
                                """,
                                (now, interval),
                            )
                            return
                    time.sleep(delay)
        except (OSError, sqlite3.Error) as exc:
            raise RuntimeError(f"Cannot coordinate NCBI requests using {self.db_path}: {exc}") from exc
