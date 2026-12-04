"""Persistent source manifest and lexical chunk index."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


class Store:
    """Persist source metadata and extracted chunks in SQLite."""

    def __init__(self, path: Path):
        """Open the manifest database and create any missing tables."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS sources (
                source_id TEXT PRIMARY KEY,
                relative_path TEXT NOT NULL,
                mtime_ns INTEGER NOT NULL,
                size_bytes INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                indexed_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                relative_path TEXT NOT NULL,
                pages TEXT NOT NULL,
                headings TEXT NOT NULL,
                content TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                content,
                tokenize='unicode61'
            );
            """
        )
        source_columns = {
            row[1] for row in self.db.execute("PRAGMA table_info(sources)")
        }
        # Older indexes stored machine-specific paths; clear them when migrating.
        if "absolute_path" in source_columns:
            self.db.execute(
                "UPDATE sources SET absolute_path = NULL WHERE absolute_path IS NOT NULL"
            )
        self.db.commit()

    def source(self, source_id: str) -> sqlite3.Row | None:
        """Return the indexed source matching its stable identifier."""
        return self.db.execute(
            "SELECT * FROM sources WHERE source_id = ?", (source_id,)
        ).fetchone()

    def sources(self) -> list[sqlite3.Row]:
        """Return all indexed sources ordered by relative path."""
        return list(self.db.execute("SELECT * FROM sources ORDER BY relative_path"))

    def source_inventory(self) -> list[sqlite3.Row]:
        """Return source paths and their searchable chunk counts."""
        return list(self.db.execute(
            """SELECT s.source_id, s.relative_path, COUNT(c.chunk_id) AS chunk_count
               FROM sources AS s LEFT JOIN chunks AS c ON c.source_id = s.source_id
               GROUP BY s.source_id, s.relative_path
               ORDER BY s.relative_path"""
        ))

    # Source metadata is naturally represented by these six persisted values.
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def save_source(
        self,
        source_id: str,
        relative_path: str,
        mtime_ns: int,
        size_bytes: int,
        sha256: str,
        indexed_at: str,
    ) -> None:
        """Insert or update one source's metadata."""
        self.db.execute(
            """INSERT INTO sources
               (source_id, relative_path, mtime_ns, size_bytes, sha256, indexed_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(source_id) DO UPDATE SET
               relative_path=excluded.relative_path,
               mtime_ns=excluded.mtime_ns,
               size_bytes=excluded.size_bytes,
               sha256=excluded.sha256,
               indexed_at=excluded.indexed_at""",
            (source_id, relative_path, mtime_ns, size_bytes, sha256, indexed_at),
        )
        self.db.commit()

    def replace_chunks(self, source_id: str, chunks: list[dict[str, Any]]) -> None:
        """Replace a source's chunks and corresponding full-text records."""
        # Remove FTS rows first because the FTS table has no source_id column.
        self.db.execute("DELETE FROM chunks_fts WHERE chunk_id LIKE ?", (f"{source_id}:%",))
        self.db.execute("DELETE FROM chunks WHERE source_id = ?", (source_id,))
        for item in chunks:
            self.db.execute(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                (
                    item["chunk_id"], source_id, item["relative_path"],
                    item["pages_text"], item["headings_text"], item["content"],
                ),
            )
            self.db.execute(
                "INSERT INTO chunks_fts(chunk_id, content) VALUES (?, ?)",
                (item["chunk_id"], item["content"]),
            )
        self.db.commit()

    def lexical_search(
        self, query: str, limit: int, source_id: str | None = None
    ) -> list[str]:
        """Return chunk IDs matching the query through SQLite FTS."""
        terms = [
            word.replace('"', '""')
            for word in query.split()
            if any(char.isalnum() for char in word)
        ]
        if not terms:
            return []
        # OR makes this useful for broad natural-language questions and legal terms.
        match = " OR ".join(f'"{term}"' for term in terms[:30])
        try:
            if source_id is None:
                rows = self.db.execute(
                    "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? "
                    "ORDER BY bm25(chunks_fts) LIMIT ?",
                    (match, limit),
                )
            else:
                rows = self.db.execute(
                    """SELECT chunk_id FROM chunks_fts
                       WHERE chunks_fts MATCH ?
                       AND chunk_id IN (SELECT chunk_id FROM chunks WHERE source_id = ?)
                       ORDER BY bm25(chunks_fts) LIMIT ?""",
                    (match, source_id, limit),
                )
            return [row[0] for row in rows]
        except sqlite3.OperationalError:
            return []

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, sqlite3.Row]:
        """Return indexed chunk rows keyed by chunk ID."""
        if not chunk_ids:
            return {}
        marks = ",".join("?" for _ in chunk_ids)
        rows = self.db.execute(
            f"SELECT * FROM chunks WHERE chunk_id IN ({marks})",
            chunk_ids,
        )
        return {row["chunk_id"]: row for row in rows}

    def delete_source(self, source_id: str) -> None:
        """Delete a source and all its chunk records."""
        self.db.execute(
            "DELETE FROM chunks_fts WHERE chunk_id LIKE ?", (f"{source_id}:%",)
        )
        self.db.execute("DELETE FROM chunks WHERE source_id = ?", (source_id,))
        self.db.execute("DELETE FROM sources WHERE source_id = ?", (source_id,))
        self.db.commit()

    def close(self) -> None:
        """Close the SQLite connection."""
        self.db.close()
