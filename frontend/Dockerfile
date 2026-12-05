# syntax=docker/dockerfile:1
# Streamlit frontend. Contains no provider code and never receives provider keys: it only
# needs BACKEND_URL and, if the backend requires one, BACKEND_API_TOKEN.
# Build from the repository root:  docker build -f frontend/Dockerfile -t voice-agent-frontend .

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY frontend/requirements.txt frontend/requirements.txt
COPY requirements/constraints.txt requirements/constraints.txt
RUN pip install -r frontend/requirements.txt -c requirements/constraints.txt

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin app

COPY .streamlit/config.toml .streamlit/config.toml
COPY frontend/ frontend/

USER app

ENV BACKEND_URL=http://backend:8000 \
    PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/_stcore/health' % os.environ.get('PORT', '8501'), timeout=4)"

# 0.0.0.0 inside the container; what is reachable from outside is decided by the port
# mapping (docker-compose publishes it on 127.0.0.1 only).
CMD ["sh", "-c", "exec streamlit run frontend/streamlit_app.py --server.address=0.0.0.0 --server.port=\"${PORT}\" --server.headless=true"]
