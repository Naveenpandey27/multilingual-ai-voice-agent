# syntax=docker/dockerfile:1
# FastAPI backend: Valmiki STT -> LLM -> Pāṇini TTS.
# Build:  docker build -t voice-agent-backend .
# Secrets are NOT baked in: pass them at run time (docker compose env_file, or the
# hosting platform's secret manager).

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first so code changes do not reinstall them.
COPY requirements/backend.txt requirements/constraints.txt requirements/
RUN pip install -r requirements/backend.txt -c requirements/constraints.txt

# Unprivileged user. /app/data holds the only persistent state (SQLite, JSONL logs);
# generated audio goes to a temporary folder that is never persisted.
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin app \
    && mkdir -p /app/data /tmp/voice-agent-tts \
    && chown app:app /app/data /tmp/voice-agent-tts

COPY app/ app/
COPY config/ config/

# Pre-compile bytecode: the app user cannot write .pyc files at run time, and on small
# CPU shares (Render free tier: 0.1 CPU) recompiling on every start costs many seconds.
RUN python -m compileall -q app "$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"

USER app

# Safe defaults; override at run time. ENVIRONMENT=production refuses to start without
# API_AUTH_TOKEN (see docs/deployment.md).
ENV ENVIRONMENT=production \
    LOG_JSON=true \
    TTS_AUDIO_DIR=/tmp/voice-agent-tts \
    PORT=8000

EXPOSE 8000

# /ready: conversation store answers and the audio folder is writable. Calls no paid API.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/ready' % os.environ.get('PORT', '8000'), timeout=4)"

# PORT is set by platforms such as Cloud Run. Client addresses are taken from
# X-Forwarded-For only for proxies listed in FORWARDED_ALLOW_IPS (uvicorn default: 127.0.0.1).
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port \"${PORT}\" --proxy-headers --no-server-header"]
