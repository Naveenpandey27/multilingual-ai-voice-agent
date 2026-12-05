# Security policy

## Reporting a vulnerability

Please **do not open a public issue** for a security problem. Use GitHub's private
vulnerability reporting instead: open the repository's **Security** tab and choose
**Report a vulnerability**. Include the steps to reproduce the problem and its impact.
Never include real API keys or tokens.

## If you leaked a key

If a Sonex, Groq or `API_AUTH_TOKEN` value was ever committed, pushed, pasted or logged:

1. **Revoke the key with the provider first.** For Sonex, use the
   [dashboard](https://www.sonexlabs.com/dashboard). Deleting the commit is not enough,
   because Git history and forks keep it.
2. Create a new key and update it wherever it is configured: `.env`, Render, Cloud Run
   secrets, Streamlit secrets.
3. Check the provider's usage page for calls you did not make.

## How the project protects secrets

- Provider keys exist only in the backend's environment. They are held as `SecretStr`
  and sent only in the `Authorization` header of their own provider.
- The frontend receives only the backend URL and the backend's access token.
- `.env`, `.env.*` (except `.env.example`), `.streamlit/secrets.toml`, `data/` and all
  audio files are git-ignored.
- In production, the backend refuses to start without `API_AUTH_TOKEN`, and it rejects
  `CORS_ALLOW_ORIGINS=*`.
- Error messages from providers are shortened and never include keys.

Known limitations, including the single shared token, are listed in
[docs/production-readiness.md](docs/production-readiness.md).
