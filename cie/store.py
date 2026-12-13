"""SQLite persistence for documents, chunks and embeddings."""

import json
import sqlite3
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .chunking import Chunk


@dataclass
class Document:
    id: str
    filename: str
    sha256: str
    page_count: int
    char_count: int
    chunk_count: int
    created_at: float
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class StoredChunk:
    id: str
    document_id: str
    index: int
    text: str
    start: int
    end: int
    section: str
    page_start: int
    page_end: int


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY, filename TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE,
  page_count INTEGER, char_count INTEGER, chunk_count INTEGER, created_at REAL,
  warnings TEXT, full_text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
  id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  idx INTEGER, text TEXT, start INTEGER, end_ INTEGER, section TEXT,
  page_start INTEGER, page_end INTEGER, embedding BLOB
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(document_id);
"""


class Store:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)
        self._lock = threading.Lock()

    def find_by_hash(self, sha256: str) -> Document | None:
        row = self._conn.execute(
            "SELECT id, filename, sha256, page_count, char_count, chunk_count, created_at, warnings "
            "FROM documents WHERE sha256 = ?",
            (sha256,),
        ).fetchone()
        return _doc(row) if row else None

    def add(
        self,
        filename: str,
        sha256: str,
        full_text: str,
        page_count: int,
        chunks: list[Chunk],
        embeddings: np.ndarray | None,
        warnings: list[str],
    ) -> Document:
        doc = Document(
            id=uuid.uuid4().hex[:12],
            filename=filename,
            sha256=sha256,
            page_count=page_count,
            char_count=len(full_text),
            chunk_count=len(chunks),
            created_at=time.time(),
            warnings=warnings,
        )
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    doc.id,
                    doc.filename,
                    doc.sha256,
                    doc.page_count,
                    doc.char_count,
                    doc.chunk_count,
                    doc.created_at,
                    json.dumps(warnings),
                    full_text,
                ),
            )
            self._conn.executemany(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        f"{doc.id}:{c.index}",
                        doc.id,
                        c.index,
                        c.text,
                        c.start,
                        c.end,
                        c.section,
                        c.page_start,
                        c.page_end,
                        embeddings[i].astype(np.float32).tobytes() if embeddings is not None else None,
                    )
                    for i, c in enumerate(chunks)
                ],
            )
        return doc

    def list_documents(self) -> list[Document]:
        rows = self._conn.execute(
            "SELECT id, filename, sha256, page_count, char_count, chunk_count, created_at, warnings "
            "FROM documents ORDER BY created_at"
        ).fetchall()
        return [_doc(r) for r in rows]

    def get_document(self, doc_id: str) -> Document | None:
        row = self._conn.execute(
            "SELECT id, filename, sha256, page_count, char_count, chunk_count, created_at, warnings "
            "FROM documents WHERE id = ?",
            (doc_id,),
        ).fetchone()
        return _doc(row) if row else None

    def get_text(self, doc_id: str) -> str | None:
        row = self._conn.execute("SELECT full_text FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return row[0] if row else None

    def delete(self, doc_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return cur.rowcount > 0

    def all_chunks(self) -> tuple[list[StoredChunk], list[bytes | None]]:
        rows = self._conn.execute(
            "SELECT id, document_id, idx, text, start, end_, section, page_start, page_end, embedding "
            "FROM chunks ORDER BY document_id, idx"
        ).fetchall()
        return [StoredChunk(*r[:9]) for r in rows], [r[9] for r in rows]

    def chunks_for(self, doc_id: str) -> list[StoredChunk]:
        rows = self._conn.execute(
            "SELECT id, document_id, idx, text, start, end_, section, page_start, page_end "
            "FROM chunks WHERE document_id = ? ORDER BY idx",
            (doc_id,),
        ).fetchall()
        return [StoredChunk(*r) for r in rows]


def _doc(row) -> Document:
    return Document(*row[:7], warnings=json.loads(row[7] or "[]"))
