# Deploying to Vercel

One Vercel project on the Hobby (free) plan serves the API and the page. The daily digest runs separately, on GitHub Actions.

## What gets deployed

- `app.py` defines `app = FastAPI(...)`, which Vercel detects as the entry point.
- The page is `web/`, the static export of the Next.js app in `frontend/`. It's built locally and committed (`cd frontend && npm run build`), so Vercel needs no Node.js step.
- Python 3.12, from `.python-version`, with the dependencies in `requirements.txt` (no PyTorch or Ultralytics).
- `vercel.json` sets the region (`sin1`, Singapore, near the database), a 60 s limit, and the files left out of the bundle.
- The bundle is about 420 MB uncompressed, against Vercel's 500 MB limit for Python.

## 1. Create the database

Create a [Neon](https://neon.tech) project with two branches: `main` for production and `dev` for previews and local work. For each one, copy the **pooled** connection string (its host contains `-pooler`).

The app creates and migrates its tables on the first request.

## 2. Import the repository

At [vercel.com/new](https://vercel.com/new), import the repository. Keep the root directory and the build settings as they are.

## 3. Set the environment variables

| Variable | Production | Preview |
| --- | --- | --- |
| `DATABASE_URL` | Neon `main`, pooled | Neon `dev`, pooled |
| `RATE_LIMIT_SALT` | a random secret | a different random secret |
| `LLM_API_KEY` | Gemini API key | the same key |
| `DISCORD_WEBHOOK_URL` | alerts webhook | the same webhook |
| `ALERTS_ENABLED` | `true` | `false` |
| `LLM_MODEL` | optional | optional |

- Generate a salt with `python -c "import secrets; print(secrets.token_hex(32))"`.
- Mark the secrets as sensitive. Changes apply to new deployments only, so redeploy after editing a value.

## 4. Check a preview, then go live

Pushing a branch creates a preview deployment. With Vercel's standard protection, previews need a Vercel login and the production domain is public. On the preview, check that:

1. `/api/health` returns `{"status":"ok","database":"ok"}`. If the database is `unreachable`, retry after a few seconds: it may be waking up.
2. `/docs` loads.
3. A photo gives verdicts first, then the summary, and appears in History.

Merging to `main` deploys to production.

## 5. Set up the daily digest

In the GitHub repository's **Settings → Secrets and variables → Actions**, add `DATABASE_URL` (Neon `main`), `LLM_API_KEY` and `DISCORD_DIGEST_WEBHOOK_URL`. The workflow runs daily, or on demand from the **Actions** tab.

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| 500 "not configured correctly: RATE_LIMIT_SALT…" | The salt is missing or shorter than 32 characters |
| 503 "waking up or unreachable" on every request | `DATABASE_URL` is wrong for this environment, or isn't the pooled string |
| Summaries are always "standard" | `LLM_API_KEY` is missing |
| No Discord alert | `ALERTS_ENABLED` isn't `true` |
| Build fails on size | A new dependency took the bundle over 500 MB |

Build errors are in the deployment's build log. Python errors are in the project's runtime logs. Neither shows secrets.
