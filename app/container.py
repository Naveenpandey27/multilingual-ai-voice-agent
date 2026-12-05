"""Composition root: builds concrete services from settings.

This is the only module that knows which concrete adapters exist. Everything else
depends on the interfaces, so swapping a provider means changing this file and settings.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from app.conversation.formatter import ResponseFormatter
from app.conversation.manager import ConversationManager
from app.conversation.memory import ConversationMemory
from app.conversation.store import (
    ConversationStore,
    InMemoryConversationStore,
    SQLiteConversationStore,
)
from app.core.config import Settings
from app.core.jsonl import JsonlLog
from app.core.rate_limit import RateLimiter
from app.evaluation.experiments import ExperimentLog
from app.pipeline.metadata import PipelineMetadata
from app.pipeline.voice_agent import VoiceAgent
from app.services.http import RetryPolicy, build_http_client
from app.services.llm.base import LLMProvider
from app.services.llm.mock import EchoLLM
from app.services.llm.openai_compatible import OpenAICompatibleLLM
from app.services.llm.router import WebSearchRouter
from app.services.llm.service import LLMService
from app.services.stt.valmiki import ValmikiService
from app.services.tts.base import TextToSpeechService
from app.services.tts.panini import PaniniTTSService
from app.speech.generator import SpeechGenerator
from app.speech.records import TtsGenerationRecord
from app.speech.storage import AudioFileStore
from app.speech.voices import VoiceCatalog, VoiceConfig, VoiceSelector

logger = logging.getLogger(__name__)


@dataclass
class ServiceContainer:
    """Long-lived services shared by all requests."""

    settings: Settings
    agent: VoiceAgent
    experiment_log: ExperimentLog | None = None
    http_clients: list[httpx.AsyncClient] = field(default_factory=list)
    rate_limiter: RateLimiter | None = None
    _tasks: list[asyncio.Task[None]] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.experiment_log is None:
            self.experiment_log = ExperimentLog(self.settings.stt_experiment_log_path)
        if self.rate_limiter is None:
            self.rate_limiter = RateLimiter(self.settings.rate_limit_per_minute)

    @property
    def audio_store(self) -> AudioFileStore | None:
        """Temporary storage for generated audio, if speech generation is configured."""
        return self.agent.speech.store if self.agent.speech else None

    async def start(self) -> None:
        """Purge leftover temp audio, apply conversation retention, start the sweepers."""
        if self.audio_store is not None:
            await self.audio_store.clear()
            self._tasks.append(asyncio.create_task(self.audio_store.run_cleanup()))
        memory = self.agent.conversations.memory
        await memory.prune()
        self._tasks.append(asyncio.create_task(memory.run_retention()))

    async def stop(self) -> None:
        """Stop background work and delete all temporary audio."""
        for task in self._tasks:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()
        if self.audio_store is not None:
            await self.audio_store.clear()

    async def aclose(self) -> None:
        """Release network resources."""
        for client in self.http_clients:
            await client.aclose()


def _build_llm(
    settings: Settings,
    clients: list[httpx.AsyncClient],
    policy: RetryPolicy,
    transport: httpx.AsyncBaseTransport | None = None,
) -> LLMProvider | None:
    if settings.llm_provider == "mock":
        return EchoLLM()

    api_key = settings.resolved_llm_api_key
    base_url = settings.resolved_llm_base_url
    if api_key is None or base_url is None:
        missing = "SONEX_API_KEY" if settings.llm_provider == "sonex" else "LLM_API_KEY"
        logger.warning("%s is not set: the language model is disabled.", missing)
        return None

    client = build_http_client(
        base_url=base_url,
        api_key=api_key,
        timeout_seconds=settings.llm_timeout_seconds,
        transport=transport,
    )
    clients.append(client)
    return OpenAICompatibleLLM(
        client,
        model=settings.llm_model,
        provider_name="Sonex Vyas" if settings.llm_provider == "sonex" else "LLM",
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        retry_policy=policy,
    )


def build_speech(settings: Settings, tts: TextToSpeechService) -> SpeechGenerator:
    """Speech generation: config-driven voice selection, temp storage and metadata log."""
    selector = VoiceSelector(
        VoiceConfig.load(settings.tts_voice_config_path, override_voice=settings.sonex_tts_voice_id),
        VoiceCatalog(tts, ttl_seconds=settings.tts_voice_cache_seconds),
    )
    audio_dir = settings.tts_audio_dir or Path(tempfile.gettempdir()) / "voice-agent-tts"
    return SpeechGenerator(
        tts,
        selector,
        store=AudioFileStore(
            audio_dir,
            ttl_seconds=settings.tts_audio_ttl_seconds,
            max_files=settings.tts_audio_max_files,
        ),
        log=JsonlLog(settings.tts_log_path, TtsGenerationRecord),
        log_text=settings.tts_log_text,
    )


def _build_store(settings: Settings) -> ConversationStore:
    if settings.conversation_backend == "sqlite":
        return SQLiteConversationStore(settings.sqlite_path)
    return InMemoryConversationStore(max_conversations=settings.max_conversations)


def build_web_search_llm(
    settings: Settings,
    clients: list[httpx.AsyncClient],
    policy: RetryPolicy,
    transport: httpx.AsyncBaseTransport | None = None,
) -> LLMProvider | None:
    """Groq gpt-oss with the built-in ``browser_search`` tool, if configured."""
    if not settings.web_search_enabled:
        return None
    client = build_http_client(
        base_url=settings.groq_base_url,
        api_key=settings.groq_api_key,
        timeout_seconds=settings.groq_timeout_seconds,
        transport=transport,
    )
    clients.append(client)
    return OpenAICompatibleLLM(
        client,
        model=settings.groq_model,
        provider_name="Groq web search",
        temperature=settings.llm_temperature,
        max_tokens=settings.groq_max_tokens,
        retry_policy=policy,
        # Documented at https://console.groq.com/docs/browser-search
        extra_body={
            "tools": [{"type": "browser_search"}],
            "tool_choice": "required",
            "reasoning_effort": settings.groq_reasoning_effort,
        },
    )


def build_conversations(
    settings: Settings, llm: LLMProvider | None, web: LLMProvider | None = None
) -> ConversationManager:
    """The conversation engine: memory, language handling, LLM and formatting."""
    memory = ConversationMemory(
        _build_store(settings),
        max_history_turns=settings.max_history_turns,
        max_history_chars=settings.max_history_chars,
        ttl_hours=settings.conversation_ttl_hours,
    )
    service = LLMService(llm, deadline_seconds=settings.llm_deadline_seconds) if llm else None
    if service is not None and web is not None:
        web_service = LLMService(web, deadline_seconds=settings.groq_timeout_seconds + 30)
        service = WebSearchRouter(service, web_service, mode=settings.web_search_mode)
    return ConversationManager(
        memory,
        service,
        system_prompt=settings.load_system_prompt(),
        formatter=ResponseFormatter(
            max_chars=settings.reply_max_chars, max_sentences=settings.reply_max_sentences
        ),
    )


def build_container(
    settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None
) -> ServiceContainer:
    """Wire up every service according to ``settings``.

    ``transport`` replaces the network for every provider client (used by the
    end-to-end tests to mock Sonex and the LLM while running the real adapters).
    """
    clients: list[httpx.AsyncClient] = []
    policy = RetryPolicy(
        max_retries=settings.sonex_max_retries,
        backoff_base_seconds=settings.sonex_backoff_base_seconds,
    )

    stt = speech = None
    if settings.sonex_api_key is not None:
        sonex = build_http_client(
            base_url=settings.sonex_base_url,
            api_key=settings.sonex_api_key,
            timeout_seconds=settings.sonex_timeout_seconds,
            transport=transport,
        )
        clients.append(sonex)
        stt = ValmikiService(
            sonex,
            retry_policy=policy,
            convert_rejected_audio=settings.stt_convert_rejected_audio,
        )
        tts = PaniniTTSService(
            sonex,
            output_format=settings.sonex_tts_output_format,
            sample_rate=settings.sonex_tts_sample_rate,
            speed=settings.sonex_tts_speed,
            retry_policy=policy,
        )
        speech = build_speech(settings, tts)
    else:
        logger.warning("SONEX_API_KEY is not set: speech-to-text and text-to-speech are disabled.")

    agent = VoiceAgent(
        stt=stt,
        conversations=build_conversations(
            settings,
            _build_llm(settings, clients, policy, transport),
            build_web_search_llm(settings, clients, policy, transport),
        ),
        speech=speech,
        log=JsonlLog(settings.pipeline_log_path, PipelineMetadata),
        max_concurrent_turns=settings.max_concurrent_turns,
    )
    return ServiceContainer(settings=settings, agent=agent, http_clients=clients)
