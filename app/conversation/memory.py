"""Conversation memory: session lifecycle, history windows and retention."""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta

from app.conversation.models import Conversation, Turn, is_valid_conversation_id, title_from, utcnow
from app.conversation.store import ConversationStore
from app.core.errors import ConversationNotFoundError, InvalidConversationIdError

logger = logging.getLogger(__name__)


class ConversationMemory:
    """Remembers what was said in each conversation.

    The prompt only ever sees a bounded window of recent turns (``max_history_turns``
    exchanges and at most ``max_history_chars`` characters), which keeps LLM latency and
    token cost predictable however long a conversation runs.
    """

    def __init__(
        self,
        store: ConversationStore,
        *,
        max_history_turns: int = 10,
        max_history_chars: int = 6000,
        ttl_hours: float = 0,
    ) -> None:
        """
        Args:
            store: Persistence backend.
            max_history_turns: User/assistant exchanges included as LLM context.
            max_history_chars: Upper bound on the characters of that context.
            ttl_hours: Delete conversations idle for longer than this (0 keeps them).
        """
        self.store = store
        self.max_history_turns = max_history_turns
        self.max_history_chars = max_history_chars
        self.ttl_hours = ttl_hours

    # --- Sessions -------------------------------------------------------------------------
    @staticmethod
    def _check_id(conversation_id: str) -> None:
        if not is_valid_conversation_id(conversation_id):
            raise InvalidConversationIdError(
                "Conversation IDs are 1-64 characters: letters, digits, '-' or '_'."
            )

    async def create(
        self,
        conversation_id: str | None = None,
        *,
        preferred_language: str | None = None,
        system_prompt: str | None = None,
    ) -> Conversation:
        """Start a new conversation (or reset the settings of an existing ID)."""
        conversation = Conversation(
            preferred_language=preferred_language, system_prompt=system_prompt
        )
        if conversation_id is not None:
            self._check_id(conversation_id)
            conversation.conversation_id = conversation_id
        await self.store.save_conversation(conversation)
        return conversation

    async def get(self, conversation_id: str) -> Conversation:
        """Return a conversation.

        Raises:
            ConversationNotFoundError: it does not exist (or has expired).
        """
        self._check_id(conversation_id)
        conversation = await self.store.get_conversation(conversation_id)
        if conversation is None:
            raise ConversationNotFoundError("Conversation not found.")
        return conversation

    async def get_or_create(self, conversation_id: str | None) -> Conversation:
        """Fetch ``conversation_id``, creating it if absent; a new ID if ``None``."""
        if conversation_id is None:
            return await self.create()
        self._check_id(conversation_id)
        existing = await self.store.get_conversation(conversation_id)
        return existing or await self.create(conversation_id)

    async def update(
        self,
        conversation: Conversation,
        **changes: object,
    ) -> Conversation:
        """Change settings such as ``preferred_language``, ``title`` or ``system_prompt``."""
        for key, value in changes.items():
            setattr(conversation, key, value)
        conversation.updated_at = utcnow()
        await self.store.save_conversation(conversation)
        return conversation

    async def list(self, limit: int = 50) -> list[Conversation]:
        return await self.store.list_conversations(limit)

    async def delete(self, conversation_id: str) -> bool:
        self._check_id(conversation_id)
        return await self.store.delete_conversation(conversation_id)

    async def clear(self, conversation_id: str) -> int:
        """Forget the turns but keep the conversation and its settings."""
        conversation = await self.get(conversation_id)
        removed = await self.store.clear_turns(conversation_id)
        await self.update(conversation, turn_count=0)
        return removed

    # --- Turns ----------------------------------------------------------------------------
    async def turns(self, conversation_id: str, limit: int | None = None) -> list[Turn]:
        self._check_id(conversation_id)
        return await self.store.get_turns(conversation_id, limit)

    async def context_window(self, conversation_id: str) -> list[Turn]:
        """Recent turns to send to the LLM, oldest first, within both limits."""
        if self.max_history_turns == 0:
            return []
        turns = await self.store.get_turns(conversation_id, limit=self.max_history_turns * 2)
        window: list[Turn] = []
        budget = self.max_history_chars
        for turn in reversed(turns):
            budget -= len(turn.content)
            if budget < 0:
                break
            window.append(turn)
        window.reverse()
        # Never start the context with an orphan assistant reply.
        while window and window[0].role == "assistant":
            window.pop(0)
        return window

    async def add_exchange(self, conversation: Conversation, user: Turn, assistant: Turn) -> None:
        """Persist a completed user/assistant exchange."""
        await self.store.append(conversation.conversation_id, user)
        await self.store.append(conversation.conversation_id, assistant)
        await self.update(
            conversation,
            title=conversation.title or title_from(user.content),
            turn_count=conversation.turn_count + 2,
        )

    async def last_language(self, conversation_id: str) -> str | None:
        """Language the assistant last replied in: the conversation's current language.

        The assistant's language is used rather than the user's, because a short user
        turn such as "ok" is classified as English even inside a Hindi conversation.
        """
        for turn in reversed(await self.store.get_turns(conversation_id, limit=4)):
            if turn.role == "assistant" and turn.language and turn.language != "unknown":
                return turn.language
        return None

    # --- Retention ------------------------------------------------------------------------
    async def prune(self) -> int:
        """Delete conversations idle for longer than ``ttl_hours``."""
        if self.ttl_hours <= 0:
            return 0
        return await self.store.delete_older_than(utcnow() - timedelta(hours=self.ttl_hours))

    async def run_retention(self, interval_seconds: float = 600.0) -> None:
        """Background loop applying the retention policy until cancelled."""
        while True:
            await asyncio.sleep(interval_seconds)
            try:
                if removed := await self.prune():
                    logger.info("Deleted %d expired conversations", removed)
            except Exception:  # noqa: BLE001 - keep the loop alive
                logger.exception("Conversation retention failed")
