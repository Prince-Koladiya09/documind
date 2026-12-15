# Security

- Keep `GEMINI_API_KEY` in `.env` (git-ignored) or your secret manager. Never commit it; rotate it if it leaks.
- Pre-commit (gitleaks, private-key detection) and CI (gitleaks) scan for secrets.
- The API has no authentication and is intended for local or trusted-network use. Do not expose it publicly without
  adding auth (non-goal for v1).
- Report vulnerabilities privately to the repository owner.
