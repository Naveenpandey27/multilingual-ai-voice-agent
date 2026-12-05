# Contributing

Thank you for your interest in improving the Multilingual AI Voice Agent. This guide
explains how to set up the project, what a good change looks like, and the rules that
keep the project safe and honest.

## Ground rules

1. **Never commit secrets.** `.env`, `.streamlit/secrets.toml` and any API key or token
   stay out of the repository. Use `.env.example` for new settings, with an empty
   value or a safe default.
2. **Never commit voice recordings or personal data.** Audio files are git-ignored
   everywhere. Do not force-add them. Do not paste real transcripts, names or phone
   numbers into issues, tests or docs. Use synthetic text.
3. **Do not invent provider behaviour.** Sonex and Groq endpoints, parameters, limits
   and prices must come from their official documentation. Link the source in the
   code or the docs. If something is undocumented, say so and handle it defensively;
   do not guess.
4. **Do not invent results.** Benchmarks, latency numbers and screenshots must come
   from a real run, labelled with the date, sample size and conditions. Numbers from
   mock providers are never presented as results.
5. **Keep the tests offline.** The default `pytest` run must not touch the network or
   spend credits.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env               # LLM_PROVIDER=mock works without any key
pytest
```

The architecture is described in [docs/architecture.md](docs/architecture.md), and the
API in [docs/api.md](docs/api.md).

## Making a change

1. **Open an issue first** for anything larger than a small fix, so the approach can
   be agreed before you write it.
2. **Create a branch** from `main`, for example `fix/upload-error-message` or
   `feat/streaming-tts-replies`.
3. **Keep the layers separate.**
   - Provider code lives in `app/services/`, behind the abstract interfaces.
   - Wiring happens only in `app/container.py`.
   - The frontend talks only to the backend API; it never calls a provider or holds a
     provider key.
4. **Add or update tests.**
   - Provider adapters are tested with `httpx.MockTransport`, using responses shaped
     like the documented ones.
   - Pipeline and conversation logic are tested with the fakes in `tests/conftest.py`.
   - Frontend changes are tested with Streamlit `AppTest`, as in
     `tests/test_frontend.py`.
5. **Update the docs.**
   - A new setting goes in `.env.example`; `tests/test_config.py` checks that the file
     still loads.
   - Update `docs/api.md` if you change a route.
   - If you change a record model, regenerate the schemas with
     `python -m scripts.export_schemas`; `tests/test_schemas.py` checks they are
     current.
6. **Run the checks:**

   ```bash
   pytest
   ruff check .        # optional: pip install ruff
   ```

## Live tests (optional, paid)

Tests that call the real Sonex API are in `tests/integration/` and are skipped by
default. They use your own credits. Run them only when you change a provider adapter:

```bash
RUN_SONEX_INTEGRATION=1 pytest -m integration
```

The evaluation scripts print an estimated cost and ask before any paid step. Do not add
`--yes` to scripts or CI jobs that other people run.

## Commit messages

Use short, imperative messages with a type prefix:

```
feat(stt): convert rejected compressed audio to WAV and retry once
fix(frontend): keep the uploaded file when a turn fails
docs(api): document the /ready endpoint
test(web-search): cover Groq failure after the escalation marker
chore(deps): pin av to 19.0.2 in constraints
```

Common types: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `chore`, `ci`.

## Pull requests

A good pull request:

- explains what changes, and why;
- links the issue it fixes;
- says how it was tested: offline tests, or a live check with its date and sample size;
- contains no secrets, recordings or personal data, including in screenshots;
- updates the docs and `.env.example` where needed.

## Reporting security issues

Do not open a public issue for a security problem. See [SECURITY.md](SECURITY.md).
