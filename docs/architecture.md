# Architecture

This page describes how a spoken question becomes a spoken answer, and where each part
lives in the code. The diagrams use [Mermaid](https://mermaid.js.org/), which GitHub
renders directly.

## 1. Components

```mermaid
flowchart LR
    user(["User: Hindi, English or Hinglish"])

    subgraph FE["Frontend: Streamlit (no provider keys)"]
        ui["streamlit_app.py<br/>record, upload, type, play"]
        client["backend.py<br/>BackendClient"]
    end

    subgraph BE["Backend: FastAPI"]
        mw["Middleware<br/>auth token, rate limit, body limit, request ID, CORS"]
        routes["API routes<br/>app/api/"]
        agent["VoiceAgent<br/>app/pipeline/voice_agent.py"]
        val["Audio validation<br/>app/audio/validation.py"]
        conv["Transcode fallback<br/>app/audio/transcode.py (PyAV)"]
        lang["LanguageManager<br/>app/language/"]
        cm["ConversationManager<br/>memory, prompt, ResponseFormatter"]
        store[("Conversation store<br/>memory or SQLite")]
        router["WebSearchRouter<br/>app/services/llm/router.py"]
        speech["SpeechGenerator<br/>voice per language"]
        tmp[("Temporary audio<br/>expires after 15 min")]
        log[("Pipeline log<br/>JSON Lines, no text")]
    end

    subgraph EXT["External providers"]
        valmiki["Sonex Valmiki<br/>POST /v1/transcribe"]
        vyas["Sonex Vyas or any<br/>OpenAI-compatible LLM"]
        groq["Groq gpt-oss<br/>browser_search (optional)"]
        panini["Sonex Pāṇini<br/>POST /v1/speech"]
    end

    user --> ui --> client -->|"HTTPS + Bearer API_AUTH_TOKEN"| mw --> routes --> agent
    agent --> val
    agent -->|"1. speech to text"| valmiki
    valmiki -.->|"rejected compressed file"| conv -.->|"retry once as WAV"| valmiki
    agent --> lang
    agent -->|"2. reply"| cm
    cm <--> store
    cm --> router
    router -->|"most questions"| vyas
    router -->|"questions that need the web"| groq
    agent -->|"3. text to speech"| speech --> panini
    speech --> tmp
    agent --> log
```

- **The composition root.** All concrete providers are created and wired in one place:
  [app/container.py](../app/container.py). Everything else depends on the abstract
  `SpeechToTextService`, `LLMProvider` and `TextToSpeechService` interfaces, so providers can be swapped
  and replaced with fakes in tests.
- **One HTTP path.** Every provider call goes through `send_with_retries`
  ([app/services/http.py](../app/services/http.py)). It handles timeouts, exponential
  backoff with jitter, `Retry-After` (capped), retries for 429 and 5xx only, and typed
  errors.
- **Secrets stay in the backend.** The Sonex and Groq keys are `SecretStr` values. They
  are sent only in the `Authorization` header of their own provider. The frontend holds
  only the backend URL and the backend's own access token.

## 2. One voice turn

```mermaid
sequenceDiagram
    autonumber
    participant UI as Streamlit UI
    participant API as FastAPI
    participant VA as VoiceAgent
    participant STT as Sonex Valmiki
    participant LLM as LLM (Vyas / Groq)
    participant TTS as Sonex Pāṇini

    UI->>API: POST /api/v1/voice-turn (audio file, options)
    API->>API: check token, rate limit, size
    API->>VA: voice_turn(audio)
    VA->>VA: validate format (magic bytes), size, duration
    VA->>STT: upload the whole file
    alt Valmiki rejects a compressed file
        VA->>VA: convert to 16 kHz mono WAV
        VA->>STT: retry once
    end
    STT-->>VA: transcript (no language field)
    VA->>VA: decide the reply language
    VA->>LLM: system prompt + recent history + transcript
    LLM-->>VA: reply text
    VA->>VA: clean up for speech (no markdown, URLs or citation marks, limited sentences)
    VA->>TTS: reply text + voice for that language
    TTS-->>VA: audio
    VA->>VA: save temporary audio, write PipelineMetadata
    VA-->>API: TurnResult
    API-->>UI: transcript, reply, audio (URL or base64), metadata
```

Processing is **upload-and-wait**: each stage starts after the previous one has
finished. Nothing is streamed during a turn, and every response says so
(`metadata.processing = "upload_and_wait"`).

## 3. Failure handling

```mermaid
stateDiagram-v2
    [*] --> Validation
    Validation --> Rejected: bad format, too large, empty
    Validation --> Transcription
    Transcription --> Rejected: STT error or no speech
    Transcription --> Reply
    Reply --> Failed: LLM error
    Reply --> Speech
    Speech --> Partial: TTS error
    Speech --> Completed
    Rejected --> [*]: HTTP 4xx or 5xx error
    Failed --> [*]: 200, status failed, transcript kept
    Partial --> [*]: 200, status partial, reply text kept
    Completed --> [*]: 200, status completed
```

- **Nothing is lost.** When the LLM fails, the transcript is still returned and stored.
  When TTS fails, the reply text is still returned. The UI then offers "Retry reply"
  or "Generate audio".
- **Retries.** Only provider rate limits (429) and outages (5xx) are retried, and they
  count towards `attempts` in the metadata.

## 4. Choosing the reply language

Valmiki returns text only, without a language. The language is therefore decided in
`app/language/manager.py`, in this order:

1. **An explicit request in the utterance.** Examples: "reply in English", "Hindi mein
   bolo", "हिंदी में बताओ". The request is also stored as the conversation's
   preference.
2. **The conversation's stored preference.** It is set by such a request, or by the
   client's `language` option.
3. **The detected language of the utterance.** Detection looks at the script
   (Devanagari or Latin) and a Hinglish word list.
4. **The previous turn's language.** Used when the utterance is too short or unclear.
5. **The default language.**

Hinglish written entirely in Devanagari is detected as Hindi. See
[conversation-and-pipeline.md](conversation-and-pipeline.md) for the full rules.

## 5. Web search routing (optional)

```mermaid
flowchart TD
    q["User message"] --> live{"Obviously needs live data?<br/>news, weather, prices, scores, 'search'<br/>(English, Hinglish, Devanagari)"}
    live -->|yes| web["Groq gpt-oss + browser_search"]
    live -->|no| primary["Main LLM (Vyas)<br/>told to answer [[WEB_SEARCH]] if it needs the web"]
    primary --> check{"Reply is the marker,<br/>or says it has no information?"}
    check -->|no| done["Reply"]
    check -->|yes| web
    web -->|ok| done
    web -->|fails| fb{"Usable main-model reply?"}
    fb -->|yes| done
    fb -->|"no (only the marker)"| err["Error: web search unavailable"]
```

Web search is used only when `GROQ_API_KEY` is set and `WEB_SEARCH_MODE` is not `off`.
Each turn records its route in `metadata.providers.llm_route` and `llm_route_reason`.

## 6. Deployment layouts

```mermaid
flowchart LR
    subgraph local["docker compose (local)"]
        b1["frontend :8501<br/>published on 127.0.0.1 only"] --> b2["backend :8000<br/>internal network only<br/>read-only filesystem, SQLite volume"]
    end
    subgraph render["Render free tier (backend)"]
        r1["Streamlit Community Cloud<br/>or any Streamlit host"] -->|"HTTPS + token"| r2["backend web service<br/>Docker, 512 MB, sleeps when idle<br/>in-memory conversations"]
    end
```

Step-by-step instructions are in [deployment.md](deployment.md).

## 7. Where things live

| Concern | Code |
|---|---|
| Settings and validation | [app/core/config.py](../app/core/config.py) |
| Errors and HTTP status codes | [app/core/errors.py](../app/core/errors.py) |
| Request IDs, body limit | [app/core/middleware.py](../app/core/middleware.py) |
| Auth token, client rate limiting | [app/api/security.py](../app/api/security.py), [app/core/rate_limit.py](../app/core/rate_limit.py) |
| Audio checks, WAV helpers, transcoding | [app/audio/](../app/audio/) |
| Valmiki adapter | [app/services/stt/valmiki.py](../app/services/stt/valmiki.py) |
| LLM adapters and web-search routing | [app/services/llm/](../app/services/llm/) |
| Pāṇini adapter | [app/services/tts/](../app/services/tts/) |
| Voices per language, temporary audio | [app/speech/](../app/speech/), [config/voices.json](../config/voices.json) |
| Conversation memory and prompts | [app/conversation/](../app/conversation/), [config/system_prompt.txt](../config/system_prompt.txt) |
| Pipeline and per-turn metadata | [app/pipeline/](../app/pipeline/) |
| Evaluation | [app/evaluation/](../app/evaluation/), [scripts/evaluate.py](../scripts/evaluate.py) |
