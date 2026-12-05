# Deployment guide

How to run the voice agent locally (with or without Docker) and how to deploy it.

The simplest hosted setup is:
- the backend on **Render's free web service** ([render.yaml](../render.yaml)), and
- the frontend on **Streamlit Community Cloud**.

**Google Cloud Run** is documented as an alternative for the backend. In every case,
secrets live in the hosting platform's secret settings, never in the repository.

> **Status.** The Docker setup was built and tested locally:
> - both containers report healthy
> - the frontend reaches the backend only with the token
> - conversations survive a backend restart
> - the backend refuses to start in production without `API_AUTH_TOKEN`
>
> The backend image was also run under Render free-tier limits (`--memory=512m
> --cpus=0.1`, `PORT=10000`, production mode):
> - it became ready in about 33 s
> - idle memory was about 49 MB
> - a 5-minute MP3 that had to be converted to WAV peaked at 83 MB
> - nothing was killed or restarted
>
> The cloud configurations below have **not** been deployed yet; they are prepared for
> you to run with your own accounts.

## How the pieces connect

```
 Browser ──HTTPS──▶ Streamlit frontend ──HTTPS + Bearer token──▶ FastAPI backend ──▶ Sonex (STT, LLM, TTS)
                    secrets: BACKEND_URL,                         secrets: SONEX_API_KEY,
                             BACKEND_API_TOKEN                             API_AUTH_TOKEN
```

- The browser only talks to Streamlit. Streamlit calls the backend from the server side,
  including audio downloads, so the token and the backend address never reach the
  browser.
- **Provider keys (`SONEX_API_KEY`, `LLM_API_KEY`) exist only in the backend's
  environment.** The frontend image, the frontend secrets and the repository never
  contain them.
- `API_AUTH_TOKEN` on the backend and `BACKEND_API_TOKEN` on the frontend are the same
  random value. Generate it with:
  `python -c "import secrets; print(secrets.token_urlsafe(32))"`.

## Health checks

| Endpoint | Service | Meaning | Use it for |
|---|---|---|---|
| `GET /health` | backend | Process is up; shows which providers are configured and whether auth is required | Liveness probe |
| `GET /ready` | backend | Conversation store answers **and** the temporary audio folder is writable. Returns 503 if not. Missing keys show as `disabled`. Never calls a paid API. | Readiness/startup probe, `HEALTHCHECK` |
| `GET /_stcore/health` | frontend | Streamlit server is up | `HEALTHCHECK` |

Both endpoints are open (no token needed) and return no secrets.

## Storage: what persists and what doesn't

| Data | Local Docker | Render free / Cloud Run |
|---|---|---|
| Conversations | SQLite in the named volume `backend-data` → `/app/data` (`CONVERSATION_BACKEND=sqlite`) | Memory (`CONVERSATION_BACKEND=memory`). The disk is wiped on restart, redeploy and sleep, so SQLite would be lost anyway. Conversations last until the next restart or sleep. |
| JSONL metadata logs | Same volume | Written to the temporary disk and lost on restart. The same information is in the stdout logs (`LOG_JSON=true`) in the platform's log viewer. |
| Generated audio | `tmpfs` at `/tmp`, deleted after `TTS_AUDIO_TTL_SECONDS` (15 min) | `/tmp`, same TTL. **Playback does not depend on it.** The frontend asks for the audio inside the reply (`include_audio_base64`) and caches it in the browser session. |
| Uploaded voice | Never stored. Starlette may spool uploads over 1 MB to `/tmp` during the request. | Same |
| Frontend | Nothing is stored | Nothing is stored |

The backend container's filesystem is read-only (`read_only: true`). The only writable
places are the data volume and `/tmp`.

---

## 1. Local setup with Docker

Requires Docker Desktop (or Docker Engine with Compose v2).

```powershell
copy .env.example .env          # bash: cp .env.example .env
```

Edit `.env`:

- `SONEX_API_KEY`: your key.
- `API_AUTH_TOKEN`: a random token (command above). Compose passes it to the frontend
  as `BACKEND_API_TOKEN`; nothing else from `.env` reaches the frontend.
- Leave `ENVIRONMENT=development` for local use. With `ENVIRONMENT=production` a token
  is required, and `/docs` is off.

Then:

```powershell
docker compose up --build       # first build takes a few minutes
```

- Open **http://localhost:8501**. The UI is published on `127.0.0.1` only.
- The backend has **no published port**. Only the frontend can reach it, over the
  private compose network.
- To call the API yourself, run a command inside the frontend container:
  `docker compose exec frontend python -c "import urllib.request; print(urllib.request.urlopen('http://backend:8000/ready').read())"`
- Alternatively, add `ports: ["127.0.0.1:8000:8000"]` to the backend service while
  developing.

Useful commands:

```powershell
docker compose ps                       # health of both containers
docker compose logs -f backend          # JSON logs with request IDs
docker compose down                     # stop (conversations stay in the volume)
docker compose down -v                  # stop and DELETE stored conversations and logs
$env:FRONTEND_PORT="8600"; docker compose up    # if 8501 is taken
```

To try the stack without spending credits, use an env file with `LLM_PROVIDER=mock`
and an empty `SONEX_API_KEY`:

```powershell
$env:BACKEND_ENV_FILE="my-test.env"; docker compose --env-file my-test.env up
```

## 2. Local setup without Docker

Requires Python 3.11+ (tested with 3.13).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1                     # bash: source .venv/bin/activate
pip install -r requirements.txt                  # backend + frontend + tests
copy .env.example .env                           # then set SONEX_API_KEY
```

Two terminals:

```powershell
uvicorn app.main:app --reload                                        # API: http://localhost:8000
streamlit run frontend/streamlit_app.py --server.address localhost   # UI:  http://localhost:8501
```

- Always pass `--server.address localhost`. The UI has no login, and every message
  spends credits.
- If the backend has an `API_AUTH_TOKEN`, give it to the frontend in one of two ways:
  - `$env:BACKEND_API_TOKEN="<token>"` before `streamlit run`
  - copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill it in

Run the tests with `pytest`. They make no network calls.

---

## 3. Production deployment

### 3a. Backend on Render (free web service)

Render builds the backend from the existing [Dockerfile](../Dockerfile) and runs it
with HTTPS. Nothing about speech-to-text, the LLM or text-to-speech changes. The
image already:
- listens on `0.0.0.0:$PORT` (Render sets `PORT=10000`)
- serves `/health` and `/ready`
- pre-compiles its Python code so it starts faster on the free tier's 0.1 CPU

**What the free tier means for this app** ([Render: free instances](https://render.com/docs/free)):

| Free-tier fact | Effect here |
|---|---|
| 512 MB RAM, 0.1 CPU | Measured peak of 83 MB, so memory is fine. A voice turn with a 5-minute MP3 that needs converting took about 21 s of processing at 0.1 CPU. `MAX_CONCURRENT_TURNS=2` keeps parallel turns from slowing each other down. |
| One instance only | The rate limiter and in-memory conversations need exactly one instance, so this is fine. |
| Sleeps after 15 minutes without traffic; waking takes about a minute (plus about 30 s for this app to start) | The first message after a quiet period is slow. The frontend waits up to `FRONTEND_REQUEST_TIMEOUT` (120 s). |
| Temporary disk, wiped on restart, redeploy and sleep; no persistent disk on the free tier | Conversations are lost when the service sleeps or restarts. Audio is unaffected (it comes inside the reply). To keep conversations, you would need a database (for example Render Postgres), which this app does not support yet. |
| Render may restart free services at any time | Safe. Startup needs no state, and in production the backend refuses to start without `API_AUTH_TOKEN`. |
| 750 free instance hours per workspace per month | Time asleep doesn't count. |

**Before you start: put the code in a Git repository.** Render deploys from GitHub,
GitLab or Bitbucket, and this folder is not a Git repository yet.

```powershell
git init
git add .
git status                 # .env, data/ and .venv/ must NOT be listed
git check-ignore .env      # must print ".env"
git commit -m "Voice agent"
# create an empty PRIVATE repository on GitHub, then:
git remote add origin https://github.com/<you>/<repo>.git
git branch -M main
git push -u origin main
```

#### Option A: Blueprint (uses `render.yaml`, recommended)

1. In the Render dashboard, choose **New → Blueprint** and connect the repository.
2. Render reads [render.yaml](../render.yaml) and asks for the values marked `sync: false`:

   | Variable | Enter |
   |---|---|
   | `SONEX_API_KEY` | your `vsk_…` key |
   | `GROQ_API_KEY` | your Groq key for web search, or leave empty to disable it |
   | `CORS_ALLOW_ORIGINS` | leave empty for the Streamlit frontend (it calls the API from its server, so it needs no CORS). Only for browser-based clients: comma-separated origins such as `https://your-app.streamlit.app`, with no `*` and no trailing slash. |

3. **Apply**. `API_AUTH_TOKEN` is generated by Render. Open the service's
   **Environment** tab and copy it for the frontend.

#### Option B: Manual web service

**New → Web Service**, connect the repository, then enter:

| Field | Value |
|---|---|
| Language / Runtime | **Docker** |
| Branch | `main` |
| Region | **Singapore** (closest to India; can't be changed later) |
| Root Directory | *(empty)* |
| Dockerfile Path | `./Dockerfile` |
| Docker Build Context Directory | `.` |
| Docker Command | *(empty: the Dockerfile's command already uses `$PORT`)* |
| Instance Type | **Free** |
| Health Check Path (Advanced) | `/ready` |
| Auto-Deploy | On commit |

Environment variables (**Environment → Add Environment Variable**):

| Key | Value | Secret? |
|---|---|---|
| `ENVIRONMENT` | `production` | no |
| `LOG_JSON` | `true` | no |
| `CONVERSATION_BACKEND` | `memory` | no |
| `LLM_PROVIDER` | `sonex` | no |
| `MAX_CONCURRENT_TURNS` | `2` | no |
| `RATE_LIMIT_PER_MINUTE` | `30` | no |
| `SONEX_API_KEY` | your `vsk_…` key | **yes** |
| `API_AUTH_TOKEN` | output of `python -c "import secrets; print(secrets.token_urlsafe(32))"` | **yes** |
| `GROQ_API_KEY` | optional, for web search | **yes** |
| `CORS_ALLOW_ORIGINS` | optional (see Option A) | no |

Do **not** set:
- `PORT`: Render sets it.
- `FORWARDED_ALLOW_IPS=*`: trusting every forwarded address would let any client fake
  its address and get around the rate limit. The rate limit therefore applies to all
  traffic arriving through Render's proxy together; with the Streamlit frontend, that
  is the only client anyway.
- `ALLOW_UNAUTHENTICATED`.

#### Check the deployment

```powershell
$URL = "https://voice-agent-backend.onrender.com"     # your service URL
curl.exe $URL/health        # {"status":"ok",...,"environment":"production","auth_required":true}
curl.exe $URL/ready         # {"status":"ready","checks":{...}}
curl.exe -i $URL/api/v1/conversations                                       # 401
curl.exe -H "Authorization: Bearer <API_AUTH_TOKEN>" $URL/api/v1/conversations   # 200 []
```

- `/docs` returns 404 in production. That's expected.
- The first request after the service has slept can take a minute or more.

### 3b. Alternative backend: Google Cloud Run

Cloud Run runs the backend image with HTTPS, scaling to zero when idle, and with
secrets from Secret Manager. You need a Google Cloud project with billing enabled and
the `gcloud` CLI. Replace `PROJECT_ID` and `REGION` (for example `asia-south1`, Mumbai)
throughout.

```bash
gcloud config set project PROJECT_ID
gcloud services enable run.googleapis.com artifactregistry.googleapis.com \
    cloudbuild.googleapis.com secretmanager.googleapis.com

# 1. Secrets (typed into the terminal, never written to a file in the repo)
printf '%s' 'vsk_your_key'      | gcloud secrets create sonex-api-key --data-file=-
printf '%s' 'your-random-token' | gcloud secrets create voice-agent-api-token --data-file=-

# Let the Cloud Run runtime service account read them
PROJECT_NUMBER=$(gcloud projects describe PROJECT_ID --format='value(projectNumber)')
for s in sonex-api-key voice-agent-api-token; do
  gcloud secrets add-iam-policy-binding $s \
    --member="serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" \
    --role=roles/secretmanager.secretAccessor
done

# 2. Build the image (uses ./Dockerfile; .gcloudignore keeps .env out of the upload)
gcloud artifacts repositories create voice-agent --repository-format=docker --location=REGION
gcloud builds submit --tag REGION-docker.pkg.dev/PROJECT_ID/voice-agent/backend:latest .

# 3. Deploy (edit REGION and PROJECT_ID in the image line of the YAML first)
gcloud run services replace deploy/cloudrun/backend.service.yaml --region REGION

# 4. Allow requests to reach the service; the app's own bearer token protects /api/*
gcloud run services add-iam-policy-binding voice-agent-backend --region REGION \
    --member=allUsers --role=roles/run.invoker

# 5. Verify
URL=$(gcloud run services describe voice-agent-backend --region REGION --format='value(status.url)')
curl $URL/health                 # {"status":"ok", ..., "auth_required":true}
curl $URL/ready                  # {"status":"ready", ...}
curl -i $URL/api/v1/conversations                                   # 401 without the token
curl -H "Authorization: Bearer your-random-token" $URL/api/v1/conversations   # 200
```

What [deploy/cloudrun/backend.service.yaml](../deploy/cloudrun/backend.service.yaml) sets:

- **Environment:** `ENVIRONMENT=production`. API docs are off, and the backend refuses to
  start without `API_AUTH_TOKEN`.
- **Secrets:** both come from Secret Manager (`secretKeyRef`). Nothing secret is in the YAML.
- **Scaling:** `maxScale: 1`, because the rate limiter and the in-memory conversations
  are per instance. `minScale: 0` means conversations are lost after the instance goes
  idle and shuts down; set it to `"1"` to keep them, at the cost of an always-on instance.
- **Probes:** `/ready` as the startup probe, `/health` as the liveness probe.
- **Proxy addresses:** `FORWARDED_ALLOW_IPS` is deliberately left unset. Trusting every
  forwarded address (`*`) would let a client choose its own address with an
  `X-Forwarded-For` header and get around the rate limit. As a result, the rate limit
  applies to all traffic arriving through Google's front end together. With the
  Streamlit frontend, that is the only client anyway.

If an organization policy forbids `allUsers`, keep the service private and put an
authenticating proxy in front of it. The Streamlit Cloud frontend can then no longer
call it directly.

**Updating:** run `gcloud builds submit ...` again, then
`gcloud run services replace ...`. Rotate the token with
`gcloud secrets versions add voice-agent-api-token --data-file=-`, redeploy, and update
the frontend secret.

### 3c. Frontend on Streamlit Community Cloud

1. Push the repository to GitHub. `.env`, `.streamlit/secrets.toml` and `data/` are
   git-ignored. Check with `git status` that no secret file is staged.
2. On https://share.streamlit.io choose **Create app**, then pick the repository and branch.
3. Set **Main file path** to `frontend/streamlit_app.py`.
   - Community Cloud installs `frontend/requirements.txt`, which sits next to the
     entry point: Streamlit and httpx only.
   - It reads the theme from `.streamlit/config.toml` at the repository root.
4. **Advanced settings:**
   - **Python version:** 3.11 or newer.
   - **Secrets:** paste only these two lines:
     ```toml
     BACKEND_URL = "https://voice-agent-backend.onrender.com"   # or your Cloud Run URL
     BACKEND_API_TOKEN = "the backend's API_AUTH_TOKEN"
     ```
     The frontend reads them from environment variables or Streamlit secrets
     (`frontend/backend.py`). **Do not** add `SONEX_API_KEY` here.
5. Deploy. After deploying, go to **Share** and make the app **private**, inviting only
   the people who should use it. The app has no login of its own, and every message
   spends your Sonex credits.

Check it:

- The sidebar's *Services* row shows Valmiki STT, LLM and Pāṇini TTS in green.
- A typed message gets a reply.

### Alternative: frontend on Cloud Run

```bash
gcloud builds submit --config deploy/cloudrun/frontend.cloudbuild.yaml     --substitutions=_IMAGE=REGION-docker.pkg.dev/PROJECT_ID/voice-agent/frontend:latest .
```

Then deploy that image:

- Pass `BACKEND_URL` as an environment variable and `BACKEND_API_TOKEN` from Secret
  Manager.
- Use a single instance with session affinity (`--session-affinity`), because Streamlit
  keeps a WebSocket open to each browser.
- Put Identity-Aware Proxy (or another login) in front of it. A public UI with no login
  would let anyone spend your credits.

---

## 4. Environment configuration

The full list, with comments, is in [.env.example](../.env.example). Which variables go where:

| Variable | Backend | Frontend | Secret? |
|---|---|---|---|
| `SONEX_API_KEY` | ✅ required for STT, TTS, Vyas | ❌ never | **Yes** (Secret Manager) |
| `LLM_API_KEY` (only for `openai_compatible`) | ✅ | ❌ never | **Yes** |
| `GROQ_API_KEY` (web search, optional) | ✅ | ❌ never | **Yes** (Secret Manager) |
| `API_AUTH_TOKEN` | ✅ required in production | — | **Yes** |
| `BACKEND_API_TOKEN` (same value) | — | ✅ | **Yes** (Streamlit secrets) |
| `BACKEND_URL` | — | ✅ | No |
| `ENVIRONMENT` | `production` in the cloud | — | No |
| `LLM_PROVIDER`, `LLM_MODEL`, `LLM_BASE_URL` | ✅ | — | No |
| `CONVERSATION_BACKEND` | `sqlite` with a volume, otherwise `memory` | — | No |
| `RATE_LIMIT_PER_MINUTE`, `MAX_CONCURRENT_TURNS` | ✅ | — | No |
| `ALLOW_UNAUTHENTICATED` | only behind an authenticating proxy | — | No |
| `CORS_ALLOW_ORIGINS` | only for browser-based clients: comma-separated exact origins, no `*` in production | — | No |
| `FORWARDED_ALLOW_IPS` | only the IP addresses of your own reverse proxy, never `*` | — | No |
| `FRONTEND_REQUEST_TIMEOUT` | — | optional, default 120 s | No |

Rules:

- **Never commit `.env`.** It is in `.gitignore`, `.dockerignore` and `.gcloudignore`.
- Images contain no secrets. They are passed in at run time.
- In the cloud, put secrets in the platform's secret manager, not in plain environment
  variables in a YAML file or a dashboard field.

---

## 5. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Backend exits at start: `API_AUTH_TOKEN is required when ENVIRONMENT=production` | Production mode without a token (the image defaults to production) | Set `API_AUTH_TOKEN`, or `ENVIRONMENT=development` for local Docker |
| `docker compose up`: `env file .env not found` | No `.env` | `copy .env.example .env` and fill it in |
| Frontend stays "waiting" / `dependency failed to start` | Backend not healthy | `docker compose logs backend`; check `/ready` output |
| UI: "The backend requires an API token" | Frontend token missing or different | Same value in `API_AUTH_TOKEN` (backend) and `BACKEND_API_TOKEN` (frontend) |
| UI: "Can't reach the backend at …" | Wrong `BACKEND_URL`, or the Render service is still waking up | Docker: `http://backend:8000`; Render: `https://<name>.onrender.com`; Cloud Run: the `https://…run.app` URL. No trailing path. After a sleep, wait a minute and refresh. |
| Render deploy fails with "no open ports detected" | Server didn't start (usually a missing `API_AUTH_TOKEN` in production) | Read the deploy log; set the missing variable. Don't set `PORT` yourself. |
| Render: conversations are gone | The free service slept (15 min idle) or restarted; the disk is temporary | Expected on the free tier; audio of existing replies stays playable in the open browser tab |
| Render: first reply takes over a minute | Waking from sleep, plus about 30 s of startup on 0.1 CPU | Expected on the free tier. A paid instance does not sleep. |
| Browser client: CORS error | Origin not in `CORS_ALLOW_ORIGINS` | Add the exact origin (scheme + host, no trailing slash) and redeploy |
| Services row shows STT/TTS red | `SONEX_API_KEY` not set on the **backend** | Add it to `.env` or Secret Manager, then restart or redeploy |
| `provider_quota_exceeded` | Sonex balance used up | Top up on the Sonex dashboard |
| `rate_limited` (429) | More than `RATE_LIMIT_PER_MINUTE` paid requests | Wait a minute or raise the limit |
| Conversations disappear on Cloud Run | In-memory store, and the instance scaled to zero | Expected with `minScale: 0`; set `minScale: "1"` |
| `/ready` returns 503 with `audio_storage: failed` | `/tmp` not writable (for example `read_only` without the tmpfs) | Keep the `tmpfs: /tmp` entry, or point `TTS_AUDIO_DIR` to a writable folder |
| Audio fails to play: "This audio has expired" | Generated audio is kept for 15 minutes | Press **Generate audio** again, or raise `TTS_AUDIO_TTL_SECONDS` |
| Port 8501 already in use | Another Streamlit is running | `$env:FRONTEND_PORT="8600"` before `docker compose up` |
| Docker: `open //./pipe/dockerDesktopLinuxEngine` | Docker Desktop not running | Start Docker Desktop and wait until it is ready |
| `/docs` returns 404 | Docs are off in production | `ENABLE_API_DOCS=true` (only for trusted networks) |
| Streamlit Cloud build fails on dependencies | Wrong main file path, so the wrong requirements file is used | Main file must be `frontend/streamlit_app.py` |

To trace a failed request, every API error includes a `request_id`. Search the backend
logs for it: `docker compose logs backend | findstr <request_id>`, or use the Cloud
Logging query `jsonPayload.request_id="<id>"`.
