"""The conversation engine: understand a user message and produce a speakable reply.

Flow for one message::

    text ──► LanguageManager.decide ──► ConversationMemory.context_window
         ──► system prompt + language instruction + history ──► LLMService.complete
         ──► ResponseFormatter.format ──► ConversationMemory.add_exchange

Nothing here knows about audio or Sonex: the input is a transcript (or typed text) and
the output is text ready for any TTS service.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

from app.conversation.formatter import FormattedResponse, ResponseFormatter
from app.conversation.memory import ConversationMemory
from app.conversation.models import Conversation, Turn, new_id
from app.core.errors import (
    ConfigurationError,
    EmptyMessageError,
    ProviderError,
    UnsupportedLanguageError,
)
from app.language.detector import Language
from app.language.manager import LanguageDecision, LanguageManager
from app.language.normalizer import normalize_text
from app.services.llm.base import ChatMessage
from app.services.llm.service import LLMResult, LLMService

logger = logging.getLogger(__name__)

AUTO = "auto"


@dataclass(frozen=True, slots=True)
class ConversationReply:
    """One answered message and everything known about how it was produced."""

    conversation: Conversation
    request_id: str
    user_turn: Turn
    assistant_turn: Turn
    language: LanguageDecision
    llm: LLMResult
    formatted: FormattedResponse
    committed: bool

    @property
    def text(self) -> str:
        return self.formatted.text

    def metadata(self) -> dict[str, object]:
        """Structured, content-free metadata for responses and logs."""
        return {
            "conversation_id": self.conversation.conversation_id,
            "request_id": self.request_id,
            "language": self.language.as_dict(),
            "llm": {
                "provider": self.llm.provider,
                "model": self.llm.model,
                "latency_ms": self.llm.latency_ms,
                "finish_reason": self.llm.finish_reason,
                "usage": self.llm.usage.as_dict(),
                "request_id": self.llm.request_id,
            },
            "formatting": self.formatted.as_dict(),
        }


class ConversationManager:
    """Coordinates language handling, memory, the LLM and response formatting."""

    def __init__(
        self,
        memory: ConversationMemory,
        llm: LLMService | None,
        *,
        system_prompt: str,
        languages: LanguageManager | None = None,
        formatter: ResponseFormatter | None = None,
    ) -> None:
        """
        Args:
            memory: Conversation storage and history windows.
            llm: Reply generator; ``None`` if no LLM is configured (calls then fail with
                :class:`ConfigurationError`, other features keep working).
            system_prompt: Default instructions; a conversation may override them.
            languages: Language decisions (default :class:`LanguageManager`).
            formatter: Output cleanup (default :class:`ResponseFormatter`).
        """
        self.memory = memory
        self.llm = llm
        self.system_prompt = system_prompt
        self.languages = languages or LanguageManager()
        self.formatter = formatter or ResponseFormatter()

    # --- Preferences ----------------------------------------------------------------------
    def parse_language(self, code: str | None) -> Language | None | str:
        """Validate a client language choice: ``None`` (unchanged), ``'auto'`` or a language.

        Raises:
            UnsupportedLanguageError: an unknown code.
        """
        if code is None or code == "":
            return None
        if code.lower() == AUTO:
            return AUTO
        language = self.languages.parse(code)
        if language is None:
            raise UnsupportedLanguageError(
                f"Language '{code}' is not supported. Use hi, en, hinglish or auto."
            )
        return language

    async def apply_language_choice(self, conversation: Conversation, code: str | None) -> None:
        """Store the client's reply-language choice on the conversation."""
        choice = self.parse_language(code)
        if choice is None:
            return
        value = None if choice == AUTO else choice.value  # type: ignore[union-attr]
        if conversation.preferred_language != value:
            await self.memory.update(conversation, preferred_language=value)

    # --- Prompt ---------------------------------------------------------------------------
    def build_messages(
        self,
        conversation: Conversation,
        history: list[Turn],
        user_text: str,
        decision: LanguageDecision,
    ) -> list[ChatMessage]:
        """System prompt (+ language instruction), recent history, then the new message."""
        base = conversation.system_prompt or self.system_prompt
        system = f"{base.strip()}\n\n{self.languages.instruction(decision)}"
        return [
            ChatMessage(role="system", content=system),
            *(ChatMessage(role=turn.role, content=turn.content) for turn in history),
            ChatMessage(role="user", content=user_text),
        ]

    # --- Turns ----------------------------------------------------------------------------
    async def respond(
        self,
        text: str,
        *,
        conversation_id: str | None = None,
        provider_language: str | None = None,
        language: str | None = None,
        request_id: str | None = None,
        user_metadata: dict[str, object] | None = None,
        commit: bool = True,
    ) -> ConversationReply:
        """Answer ``text`` within a conversation.

        Args:
            text: Transcript or typed message.
            conversation_id: Existing or new conversation; a new ID if ``None``.
            provider_language: Language reported by the STT provider, if any.
            language: Client reply-language choice: ``hi``/``en``/``hinglish`` (sticky),
                ``auto`` (clear the preference) or ``None`` (unchanged).
            request_id: ID of this turn; generated if omitted.
            user_metadata: Extra details stored on the user turn (e.g. audio duration).
            commit: Save the exchange now. The voice pipeline passes ``False`` and calls
                :meth:`commit` after speech synthesis so audio details are stored too.

        Raises:
            EmptyMessageError: nothing to answer (no LLM call is made).
            UnsupportedLanguageError: ``language`` is not a supported code.
            ConfigurationError: no LLM configured.
            ProviderError: the LLM failed or produced nothing speakable.
        """
        text = normalize_text(text)
        if not text:
            raise EmptyMessageError("The message is empty.")
        if self.llm is None:
            raise ConfigurationError(
                "The language model is not configured. Check the backend's environment variables."
            )
        request_id = request_id or new_id()

        conversation = await self.memory.get_or_create(conversation_id)
        await self.apply_language_choice(conversation, language)
        previous = self.languages.parse(await self.memory.last_language(conversation.conversation_id))
        decision = self.languages.decide(
            text,
            provider_language=provider_language,
            preferred=self.languages.parse(conversation.preferred_language),
            previous=previous,
        )
        if decision.requested_language is not None:
            await self.memory.update(
                conversation, preferred_language=decision.requested_language.value
            )

        history = await self.memory.context_window(conversation.conversation_id)
        messages = self.build_messages(conversation, history, text, decision)
        result = await self.llm.complete(messages)
        formatted = self.formatter.format(
            result.text, target=decision.reply_language, finish_reason=result.finish_reason
        )
        if not formatted.text:
            raise ProviderError(
                f"{self.llm.name} returned no speakable text.", provider=self.llm.name
            )
        if not formatted.language_consistent:
            logger.warning(
                "Reply language %s (%s script) does not match requested %s",
                formatted.reply_language.value,
                formatted.script,
                decision.reply_language.value,
            )

        user_turn = Turn(
            role="user",
            content=text,
            language=decision.utterance_language.value,
            request_id=request_id,
            metadata={"language": decision.as_dict(), **(user_metadata or {})},
        )
        assistant_turn = Turn(
            role="assistant",
            content=formatted.text,
            language=decision.reply_language.value,
            request_id=request_id,
            metadata={
                "llm": {
                    "provider": result.provider,
                    "model": result.model,
                    "latency_ms": result.latency_ms,
                    "usage": result.usage.as_dict(),
                    "finish_reason": result.finish_reason,
                    "route": result.route,
                    "route_reason": result.route_reason,
                    "escalation_usage": result.escalation_usage.as_dict()
                    if result.escalation_usage
                    else None,
                },
                "formatting": formatted.as_dict(),
            },
        )
        reply = ConversationReply(
            conversation=conversation,
            request_id=request_id,
            user_turn=user_turn,
            assistant_turn=assistant_turn,
            language=decision,
            llm=result,
            formatted=formatted,
            committed=False,
        )
        if commit:
            reply = await self.commit(reply)
        return reply

    async def commit(
        self, reply: ConversationReply, assistant_metadata: dict[str, object] | None = None
    ) -> ConversationReply:
        """Save the exchange, optionally adding metadata (e.g. audio) to the reply turn."""
        assistant = reply.assistant_turn
        if assistant_metadata:
            assistant = replace(assistant, metadata={**assistant.metadata, **assistant_metadata})
        await self.memory.add_exchange(reply.conversation, reply.user_turn, assistant)
        return replace(reply, assistant_turn=assistant, committed=True)
