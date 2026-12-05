"""Conversation engine: stores, memory, and the required conversation scenarios.

The LLM is a fake, so these tests verify what the engine controls: which history and
instructions reach the model, which language is requested, what is stored, and how
failures behave. How well a real model follows those instructions is measured by the
live evaluation (``scripts/evaluate.py llm``), not here.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from app.conversation import (
    Conversation,
    ConversationManager,
    ConversationMemory,
    ConversationStore,
    InMemoryConversationStore,
    SQLiteConversationStore,
    Turn,
)
from app.conversation.models import utcnow
from app.core.errors import (
    ConfigurationError,
    ConversationNotFoundError,
    EmptyMessageError,
    InvalidConversationIdError,
    ProviderUnavailableError,
    UnsupportedLanguageError,
)
from tests.conftest import FakeLLM, make_conversations


# --- Stores -------------------------------------------------------------------------------
@pytest.fixture(params=["memory", "sqlite"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> ConversationStore:
    if request.param == "sqlite":
        return SQLiteConversationStore(tmp_path / "sub" / "conv.db")
    return InMemoryConversationStore()


async def test_store_conversation_and_turn_crud(store: ConversationStore) -> None:
    await store.save_conversation(Conversation(conversation_id="c1", preferred_language="hi"))
    await store.save_conversation(Conversation(conversation_id="c2"))
    for i in range(5):
        await store.append("c1", Turn(role="user", content=f"m{i}", language="en", metadata={"i": i}))
    await store.append("c2", Turn(role="user", content="other"))

    assert (await store.get_conversation("c1")).preferred_language == "hi"
    assert await store.get_conversation("missing") is None
    turns = await store.get_turns("c1")
    assert [t.content for t in turns] == ["m0", "m1", "m2", "m3", "m4"]
    assert turns[0].metadata == {"i": 0} and len(turns[0].turn_id) == 32
    assert [t.content for t in await store.get_turns("c1", limit=2)] == ["m3", "m4"]
    assert await store.get_turns("c1", limit=0) == []

    assert await store.clear_turns("c1") == 5
    assert await store.get_conversation("c1") is not None
    assert await store.delete_conversation("c2") is True
    assert await store.delete_conversation("c2") is False
    assert await store.get_turns("c2") == []


async def test_store_lists_recent_first_and_prunes(store: ConversationStore) -> None:
    old = Conversation(conversation_id="old")
    old.updated_at = utcnow() - timedelta(days=3)
    await store.save_conversation(old)
    await store.save_conversation(Conversation(conversation_id="new"))
    assert [c.conversation_id for c in await store.list_conversations()] == ["new", "old"]
    assert await store.delete_older_than(utcnow() - timedelta(days=1)) == 1
    assert [c.conversation_id for c in await store.list_conversations()] == ["new"]


async def test_sqlite_store_persists_across_instances(tmp_path: Path) -> None:
    path = tmp_path / "conv.db"
    first = SQLiteConversationStore(path)
    await first.save_conversation(Conversation(conversation_id="s"))
    await first.append("s", Turn(role="assistant", content="नमस्ते", metadata={"audio": {"id": "x"}}))
    turns = await SQLiteConversationStore(path).get_turns("s")
    assert turns[0].content == "नमस्ते"
    assert turns[0].metadata == {"audio": {"id": "x"}}


async def test_in_memory_store_is_bounded() -> None:
    store = InMemoryConversationStore(max_conversations=2)
    for cid in ("a", "b", "c"):
        await store.save_conversation(Conversation(conversation_id=cid))
    assert {c.conversation_id for c in await store.list_conversations()} == {"b", "c"}


# --- Memory -------------------------------------------------------------------------------
async def test_context_window_respects_turn_and_char_limits() -> None:
    memory = ConversationMemory(InMemoryConversationStore(), max_history_turns=2, max_history_chars=30)
    conversation = await memory.create("c")
    for i in range(3):
        await memory.add_exchange(
            conversation, Turn(role="user", content=f"question {i}"), Turn(role="assistant", content=f"answer {i}")
        )
    window = await memory.context_window("c")
    # 2 exchanges allowed, but only ~30 chars: the newest complete exchange fits.
    assert [t.content for t in window] == ["question 2", "answer 2"]
    assert conversation.title == "question 0"
    assert conversation.turn_count == 6


async def test_memory_validates_ids_and_reports_missing() -> None:
    memory = ConversationMemory(InMemoryConversationStore())
    with pytest.raises(InvalidConversationIdError):
        await memory.get_or_create("bad id!")
    with pytest.raises(ConversationNotFoundError):
        await memory.get("nope")


async def test_retention_deletes_idle_conversations() -> None:
    memory = ConversationMemory(InMemoryConversationStore(), ttl_hours=1)
    stale = await memory.create("stale")
    await memory.create("fresh")
    stale.updated_at = utcnow() - timedelta(hours=2)
    await memory.store.save_conversation(stale)
    assert await memory.prune() == 1
    assert [c.conversation_id for c in await memory.list()] == ["fresh"]


# --- Required conversation scenarios ------------------------------------------------------
def history_of(llm: FakeLLM, call: int = -1) -> list[tuple[str, str]]:
    return [(m.role, m.content) for m in llm.calls[call][1:]]


async def test_english_question_then_english_follow_up(fake_llm: FakeLLM) -> None:
    engine = make_conversations(fake_llm)
    fake_llm.replies = ["The Eiffel Tower is in Paris.", "It is about 330 metres tall."]
    first = await engine.respond("Where is the Eiffel Tower?", conversation_id="c")
    second = await engine.respond("How tall is it?", conversation_id="c")

    assert first.language.reply_language.value == "en"
    assert second.language.reply_language.value == "en"
    assert "Reply in clear, conversational English" in fake_llm.system_prompt
    # The follow-up is sent together with the earlier exchange, so "it" can be resolved.
    assert history_of(fake_llm) == [
        ("user", "Where is the Eiffel Tower?"),
        ("assistant", "The Eiffel Tower is in Paris."),
        ("user", "How tall is it?"),
    ]
    assert second.text == "It is about 330 metres tall."
    assert second.llm.usage.total_tokens == 50


async def test_hindi_question_then_hindi_follow_up(fake_llm: FakeLLM) -> None:
    engine = make_conversations(fake_llm)
    fake_llm.replies = ["ताजमहल आगरा में है।", "इसे शाहजहाँ ने बनवाया था।"]
    await engine.respond("ताजमहल कहाँ है?", conversation_id="c")
    second = await engine.respond("इसे किसने बनवाया?", conversation_id="c")

    assert second.language.utterance_language.value == "hi"
    assert second.language.reply_language.value == "hi"
    assert "Devanagari" in fake_llm.system_prompt
    assert ("assistant", "ताजमहल आगरा में है।") in history_of(fake_llm)
    assert second.formatted.language_consistent


async def test_hinglish_question_is_answered_in_hinglish(fake_llm: FakeLLM) -> None:
    engine = make_conversations(fake_llm)
    fake_llm.reply = "Kal ki meeting subah 10 baje hai."
    reply = await engine.respond("Yaar, kal ki meeting kitne baje hai?")

    assert reply.language.reply_language.value == "hinglish"
    prompt = fake_llm.system_prompt
    assert "Hinglish" in prompt and "Do not turn it into pure Hindi or pure English" in prompt
    assert "Roman (Latin) script" in prompt


async def test_code_switched_devanagari_hinglish_keeps_mixed_script(fake_llm: FakeLLM) -> None:
    engine = make_conversations(fake_llm)
    reply = await engine.respond("मुझे कल की meeting का agenda बताओ")
    assert reply.language.reply_language.value == "hinglish"
    assert "Devanagari and the English words in Latin" in fake_llm.system_prompt


async def test_switching_from_hindi_to_english(fake_llm: FakeLLM) -> None:
    engine = make_conversations(fake_llm)
    fake_llm.replies = ["दिल्ली भारत की राजधानी है।", "Mumbai is the largest city by population."]
    await engine.respond("भारत की राजधानी क्या है?", conversation_id="c")
    second = await engine.respond("And which is the biggest city?", conversation_id="c")
    assert second.language.reply_language.value == "en"
    assert second.language.source == "detected"


async def test_explicit_language_request_is_remembered(fake_llm: FakeLLM) -> None:
    engine = make_conversations(fake_llm)
    first = await engine.respond("Please reply in Hindi from now on", conversation_id="c")
    assert first.language.reply_language.value == "hi"
    assert first.language.source == "explicit_request"
    assert first.conversation.preferred_language == "hi"
    second = await engine.respond("What is the capital of France?", conversation_id="c")
    assert second.language.reply_language.value == "hi"
    assert second.language.source == "preference"


async def test_context_dependent_question_uses_history(fake_llm: FakeLLM) -> None:
    engine = make_conversations(fake_llm)
    fake_llm.replies = ["Nice to meet you, Asha.", "Your name is Asha."]
    await engine.respond("My name is Asha and I live in Pune", conversation_id="c")
    await engine.respond("What is my name?", conversation_id="c")
    assert ("user", "My name is Asha and I live in Pune") in history_of(fake_llm)


async def test_ambiguous_question_prompt_asks_for_clarification(fake_llm: FakeLLM) -> None:
    engine = make_conversations(fake_llm)
    engine.system_prompt = (Path("config/system_prompt.txt")).read_text(encoding="utf-8")
    fake_llm.reply = "Which booking do you mean, the train or the hotel?"
    reply = await engine.respond("Can you change it?")
    assert "ask one short clarifying question" in fake_llm.system_prompt
    assert "Do not invent facts" in fake_llm.system_prompt
    assert reply.text.endswith("?")


async def test_short_reply_keeps_the_conversation_language(fake_llm: FakeLLM) -> None:
    engine = make_conversations(fake_llm)
    fake_llm.replies = ["आज मौसम साफ़ रहेगा।", "ठीक है।"]
    await engine.respond("आज मौसम कैसा रहेगा?", conversation_id="c")
    second = await engine.respond("ok", conversation_id="c")  # detected as English
    assert second.language.reply_language.value == "hi"
    assert second.language.source == "conversation"


@pytest.mark.parametrize("text", ["", "   ", "​"])
async def test_empty_transcription_is_rejected_without_calling_the_llm(fake_llm: FakeLLM, text: str) -> None:
    engine = make_conversations(fake_llm)
    with pytest.raises(EmptyMessageError):
        await engine.respond(text)
    assert fake_llm.calls == []


# --- Other behaviour ----------------------------------------------------------------------
async def test_reply_is_formatted_for_speech_and_names_numbers_kept(fake_llm: FakeLLM) -> None:
    engine = make_conversations(fake_llm)
    fake_llm.reply = "**Sure!** Your order #A-1042 for ₹1,299 ships on 5 March 🚚. See https://x.y/z"
    reply = await engine.respond("Where is my order?")
    assert reply.text == "Sure! Your order #A-1042 for ₹1,299 ships on 5 March. See"
    assert {"removed_markdown", "removed_emoji", "removed_urls"} <= set(reply.formatted.changes)


async def test_custom_system_prompt_per_conversation(fake_llm: FakeLLM) -> None:
    engine = make_conversations(fake_llm)
    await engine.memory.create("c", system_prompt="You are a cricket coach.")
    await engine.respond("How do I bowl a yorker?", conversation_id="c")
    assert fake_llm.system_prompt.startswith("You are a cricket coach.")
    assert "Be brief." not in fake_llm.system_prompt


async def test_client_language_choice_and_auto(fake_llm: FakeLLM) -> None:
    engine = make_conversations(fake_llm)
    reply = await engine.respond("Hello", conversation_id="c", language="hinglish")
    assert reply.language.reply_language.value == "hinglish"
    reply = await engine.respond("Hello again", conversation_id="c", language="auto")
    assert reply.conversation.preferred_language is None
    with pytest.raises(UnsupportedLanguageError):
        await engine.respond("Hello", language="fr")


async def test_llm_failure_stores_nothing(fake_llm: FakeLLM) -> None:
    engine = make_conversations(fake_llm)
    fake_llm.fail = True
    with pytest.raises(ProviderUnavailableError):
        await engine.respond("Hello", conversation_id="c")
    assert await engine.memory.turns("c") == []


async def test_uncommitted_reply_is_saved_by_commit(fake_llm: FakeLLM) -> None:
    engine = make_conversations(fake_llm)
    reply = await engine.respond("Hello", conversation_id="c", commit=False)
    assert await engine.memory.turns("c") == []
    await engine.commit(reply, {"audio": {"audio_id": "a" * 32}})
    turns = await engine.memory.turns("c")
    assert turns[1].metadata["audio"]["audio_id"] == "a" * 32
    assert turns[0].request_id == turns[1].request_id == reply.request_id


async def test_missing_llm_is_a_configuration_error() -> None:
    with pytest.raises(ConfigurationError):
        await make_conversations(None).respond("Hello")
