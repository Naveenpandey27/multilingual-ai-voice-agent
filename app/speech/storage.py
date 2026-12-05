"""Short-lived storage for generated audio files.

Files are written to a private directory with random, unguessable 128-bit names,
exclusive-create and owner-only permissions. They expire after a TTL, are swept by a
background task, are capped in number, and are removed at shutdown. Only IDs this
process issued can be read back, so there is no path traversal.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from app.core.errors import AudioNotFoundError

logger = logging.getLogger(__name__)

AUDIO_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_FILE_PATTERN = re.compile(r"^[0-9a-f]{32}\.(wav|mp3|ogg|opus)$")
EXTENSIONS = {"wav": "wav", "mp3": "mp3", "ogg": "ogg", "opus": "opus", "mulaw": "wav"}


@dataclass(frozen=True, slots=True)
class StoredAudio:
    audio_id: str
    path: Path
    content_type: str
    size_bytes: int
    created_at: datetime
    expires_at: datetime

    @property
    def filename(self) -> str:
        return self.path.name


class AudioFileStore:
    """Temporary on-disk audio, addressable by an opaque ID."""

    def __init__(self, directory: str | Path, *, ttl_seconds: int = 900, max_files: int = 200) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._ttl = timedelta(seconds=ttl_seconds)
        self._max_files = max_files
        self._index: dict[str, StoredAudio] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        fd = os.open(path, flags, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)

    @staticmethod
    def _unlink(path: Path) -> None:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()

    async def save(self, data: bytes, *, output_format: str, content_type: str) -> StoredAudio:
        """Write ``data`` and return its handle. Oldest files are evicted beyond ``max_files``."""
        audio_id = secrets.token_hex(16)
        path = self.directory / f"{audio_id}.{EXTENSIONS.get(output_format, 'bin')}"
        await asyncio.to_thread(self._write, path, data)
        now = datetime.now(UTC)
        stored = StoredAudio(audio_id, path, content_type, len(data), now, now + self._ttl)
        async with self._lock:
            self._index[audio_id] = stored
            overflow = len(self._index) - self._max_files
            evicted = [self._index.pop(k) for k in list(self._index)[:max(overflow, 0)]]
        for item in evicted:
            await asyncio.to_thread(self._unlink, item.path)
        return stored

    async def get(self, audio_id: str) -> StoredAudio:
        """Look up a live file.

        Raises:
            AudioNotFoundError: unknown, malformed, expired or deleted ID.
        """
        if not AUDIO_ID_PATTERN.fullmatch(audio_id):
            raise AudioNotFoundError("Audio not found.")
        async with self._lock:
            stored = self._index.get(audio_id)
            if stored is not None and stored.expires_at <= datetime.now(UTC):
                self._index.pop(audio_id)
                await asyncio.to_thread(self._unlink, stored.path)
                stored = None
        if stored is None or not stored.path.exists():
            raise AudioNotFoundError("Audio not found or expired.")
        return stored

    async def cleanup_expired(self) -> int:
        """Delete expired files. Returns how many were removed."""
        now = datetime.now(UTC)
        async with self._lock:
            expired = [k for k, v in self._index.items() if v.expires_at <= now]
            items = [self._index.pop(k) for k in expired]
        for item in items:
            await asyncio.to_thread(self._unlink, item.path)
        return len(items)

    async def clear(self) -> None:
        """Delete every file this store manages, including leftovers from earlier runs."""
        async with self._lock:
            self._index.clear()

        def _purge() -> None:
            for entry in self.directory.iterdir():
                if entry.is_file() and _FILE_PATTERN.fullmatch(entry.name):
                    self._unlink(entry)

        await asyncio.to_thread(_purge)

    async def run_cleanup(self, interval_seconds: float = 60.0) -> None:
        """Background loop sweeping expired files until cancelled."""
        while True:
            await asyncio.sleep(interval_seconds)
            try:
                removed = await self.cleanup_expired()
                if removed:
                    logger.info("Removed %d expired audio files", removed)
            except OSError:
                logger.exception("Audio cleanup failed")
