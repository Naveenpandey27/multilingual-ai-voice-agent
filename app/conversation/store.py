"""Conversation persistence: an in-memory store and an optional SQLite store.

Stores are deliberately simple CRUD; rules such as titles, history windows and retention
live in :class:`app.conversation.memory.ConversationMemory`.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from abc import ABC, abstractmethod
from contextlib import closing
from datetime import datetime
from pathlib import Path

from app.conversation.models import Conversation, Turn


class ConversationStore(ABC):
    """Stores conversations and their turns."""

    @abstractmethod
    async def save_conversation(self, conversation: Conversation) -> None:
        """Insert or update a conversation's settings."""

    @abstractmethod
    async def get_conversation(self, conversation_id: str) -> Conversation | None:
        """Return the conversation or ``None``."""

    @abstractmethod
    async def list_conversations(self, limit: int = 50) -> list[Conversation]:
        """Most recently updated first."""

    @abstractmethod
    async def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation and its turns. Returns ``True`` if it existed."""

    @abstractmethod
    async def append(self, conversation_id: str, turn: Turn) -> None:
        """Add ``turn`` to the end of the conversation."""

    @abstractmethod
    async def get_turns(self, conversation_id: str, limit: int | None = None) -> list[Turn]:
        """Return the last ``limit`` turns (all if ``None``) in chronological order."""

    @abstractmethod
    async def clear_turns(self, conversation_id: str) -> int:
        """Delete all turns of a conversation, keeping the conversation. Returns the count."""

    @abstractmethod
    async def delete_older_than(self, cutoff: datetime) -> int:
        """Delete conversations not updated since ``cutoff``. Returns how many."""


class InMemoryConversationStore(ConversationStore):
    """Process-local store, lost on restart. Holds at most ``max_conversations``; the
    least recently updated ones are evicted first, so memory use is bounded."""

    def __init__(self, max_conversations: int = 1000) -> None:
        self._conversations: dict[str, Conversation] = {}
        self._turns: dict[str, list[Turn]] = {}
        self._max = max_conversations
        self._lock = asyncio.Lock()

    async def save_conversation(self, conversation: Conversation) -> None:
        async with self._lock:
            self._conversations[conversation.conversation_id] = conversation
            self._turns.setdefault(conversation.conversation_id, [])
            overflow = len(self._conversations) - self._max
            if overflow > 0:
                oldest = sorted(self._conversations.values(), key=lambda c: c.updated_at)
                for victim in oldest[:overflow]:
                    self._conversations.pop(victim.conversation_id, None)
                    self._turns.pop(victim.conversation_id, None)

    async def get_conversation(self, conversation_id: str) -> Conversation | None:
        async with self._lock:
            return self._conversations.get(conversation_id)

    async def list_conversations(self, limit: int = 50) -> list[Conversation]:
        async with self._lock:
            ordered = sorted(self._conversations.values(), key=lambda c: c.updated_at, reverse=True)
            return ordered[:limit]

    async def delete_conversation(self, conversation_id: str) -> bool:
        async with self._lock:
            self._turns.pop(conversation_id, None)
            return self._conversations.pop(conversation_id, None) is not None

    async def append(self, conversation_id: str, turn: Turn) -> None:
        async with self._lock:
            self._turns.setdefault(conversation_id, []).append(turn)

    async def get_turns(self, conversation_id: str, limit: int | None = None) -> list[Turn]:
        async with self._lock:
            turns = self._turns.get(conversation_id, [])
            if limit is None:
                return list(turns)
            return list(turns[-limit:]) if limit > 0 else []

    async def clear_turns(self, conversation_id: str) -> int:
        async with self._lock:
            removed = len(self._turns.get(conversation_id, []))
            if conversation_id in self._turns:
                self._turns[conversation_id] = []
            return removed

    async def delete_older_than(self, cutoff: datetime) -> int:
        async with self._lock:
            stale = [cid for cid, c in self._conversations.items() if c.updated_at < cutoff]
            for cid in stale:
                self._conversations.pop(cid, None)
                self._turns.pop(cid, None)
            return len(stale)


class SQLiteConversationStore(ConversationStore):
    """Durable store backed by a local SQLite file.

    ``sqlite3`` is blocking, so each operation runs in a worker thread with its own
    short-lived connection; this keeps the event loop free and avoids sharing a
    connection across threads.
    """

    _SCHEMA = """
        PRAGMA foreign_keys = ON;
        CREATE TABLE IF NOT EXISTS conversations (
            conversation_id     TEXT PRIMARY KEY,
            created_at          TEXT NOT NULL,
            updated_at          TEXT NOT NULL,
            title               TEXT,
            preferred_language  TEXT,
            system_prompt       TEXT,
            turn_count          INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS conversation_turns (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL
                REFERENCES conversations (conversation_id) ON DELETE CASCADE,
            turn_id         TEXT NOT NULL,
            role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content         TEXT NOT NULL,
            language        TEXT,
            request_id      TEXT,
            metadata        TEXT NOT NULL DEFAULT '{}',
            created_at      TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_turns_conversation
            ON conversation_turns (conversation_id, id);
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.executescript(self._SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @staticmethod
    def _conversation(row: sqlite3.Row) -> Conversation:
        return Conversation(
            conversation_id=row["conversation_id"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            title=row["title"],
            preferred_language=row["preferred_language"],
            system_prompt=row["system_prompt"],
            turn_count=row["turn_count"],
        )

    # --- Sync implementations (run in a worker thread) ------------------------------------
    def _save_sync(self, c: Conversation) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO conversations (conversation_id, created_at, updated_at, title, "
                "preferred_language, system_prompt, turn_count) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (conversation_id) DO UPDATE SET updated_at = excluded.updated_at, "
                "title = excluded.title, preferred_language = excluded.preferred_language, "
                "system_prompt = excluded.system_prompt, turn_count = excluded.turn_count",
                (
                    c.conversation_id,
                    c.created_at.isoformat(),
                    c.updated_at.isoformat(),
                    c.title,
                    c.preferred_language,
                    c.system_prompt,
                    c.turn_count,
                ),
            )

    def _get_sync(self, conversation_id: str) -> Conversation | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ?", (conversation_id,)
            ).fetchone()
        return self._conversation(row) if row else None

    def _list_sync(self, limit: int) -> list[Conversation]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM conversations ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._conversation(r) for r in rows]

    def _delete_sync(self, conversation_id: str) -> bool:
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ?", (conversation_id,)
            )
            return cursor.rowcount > 0

    def _append_sync(self, conversation_id: str, turn: Turn) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO conversation_turns (conversation_id, turn_id, role, content, "
                "language, request_id, metadata, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    conversation_id,
                    turn.turn_id,
                    turn.role,
                    turn.content,
                    turn.language,
                    turn.request_id,
                    json.dumps(turn.metadata, ensure_ascii=False, default=str),
                    turn.created_at.isoformat(),
                ),
            )

    def _turns_sync(self, conversation_id: str, limit: int | None) -> list[Turn]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM conversation_turns WHERE conversation_id = ? "
                "ORDER BY id DESC LIMIT ?",
                (conversation_id, -1 if limit is None else limit),
            ).fetchall()
        return [
            Turn(
                role=row["role"],
                content=row["content"],
                language=row["language"],
                created_at=datetime.fromisoformat(row["created_at"]),
                turn_id=row["turn_id"],
                request_id=row["request_id"],
                metadata=json.loads(row["metadata"] or "{}"),
            )
            for row in reversed(rows)
        ]

    def _clear_sync(self, conversation_id: str) -> int:
        with closing(self._connect()) as conn, conn:
            return conn.execute(
                "DELETE FROM conversation_turns WHERE conversation_id = ?", (conversation_id,)
            ).rowcount

    def _prune_sync(self, cutoff: datetime) -> int:
        with closing(self._connect()) as conn, conn:
            return conn.execute(
                "DELETE FROM conversations WHERE updated_at < ?", (cutoff.isoformat(),)
            ).rowcount

    # --- Async interface ------------------------------------------------------------------
    async def save_conversation(self, conversation: Conversation) -> None:
        await asyncio.to_thread(self._save_sync, conversation)

    async def get_conversation(self, conversation_id: str) -> Conversation | None:
        return await asyncio.to_thread(self._get_sync, conversation_id)

    async def list_conversations(self, limit: int = 50) -> list[Conversation]:
        return await asyncio.to_thread(self._list_sync, limit)

    async def delete_conversation(self, conversation_id: str) -> bool:
        return await asyncio.to_thread(self._delete_sync, conversation_id)

    async def append(self, conversation_id: str, turn: Turn) -> None:
        await asyncio.to_thread(self._append_sync, conversation_id, turn)

    async def get_turns(self, conversation_id: str, limit: int | None = None) -> list[Turn]:
        return await asyncio.to_thread(self._turns_sync, conversation_id, limit)

    async def clear_turns(self, conversation_id: str) -> int:
        return await asyncio.to_thread(self._clear_sync, conversation_id)

    async def delete_older_than(self, cutoff: datetime) -> int:
        return await asyncio.to_thread(self._prune_sync, cutoff)
