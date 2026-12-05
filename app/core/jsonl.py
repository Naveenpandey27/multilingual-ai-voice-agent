"""Append-only JSON Lines storage for Pydantic records."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Generic, TypeVar

from pydantic import BaseModel

RecordT = TypeVar("RecordT", bound=BaseModel)


class JsonlLog(Generic[RecordT]):
    """Thread-safe append/read of one Pydantic model per line."""

    def __init__(self, path: str | Path, model: type[RecordT]) -> None:
        self.path = Path(path)
        self._model = model
        self._lock = asyncio.Lock()

    def _append_sync(self, record: RecordT) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(record.model_dump_json() + "\n")

    def _read_sync(self) -> list[RecordT]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as handle:
            return [self._model.model_validate_json(line) for line in handle if line.strip()]

    async def append(self, record: RecordT) -> None:
        async with self._lock:
            await asyncio.to_thread(self._append_sync, record)

    async def read(
        self, *, where: Callable[[RecordT], bool] | None = None, limit: int | None = None
    ) -> list[RecordT]:
        """Records in insertion order, optionally filtered; ``limit`` keeps the newest."""
        records = await asyncio.to_thread(self._read_sync)
        if where is not None:
            records = [r for r in records if where(r)]
        return records[-limit:] if limit else records
