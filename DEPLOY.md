# Deployment

> **本文档描述的是备选部署方案（Vercel + 自托管后端）。**
> **当前实际上线的公开 Demo 走的是 Streamlit Community Cloud**，权威步骤见
> [`deploy/streamlit/DEPLOY_STREAMLIT.md`](deploy/streamlit/DEPLOY_STREAMLIT.md)。
> 之所以保留本文档：受限网络下的镜像推送方法（第 4 节）仍然有用。
> 若你只是想部署 Demo，请直接看 `deploy/streamlit/DEPLOY_STREAMLIT.md`。

## 1. Frontend (Next.js) → Vercel
```bash
cd web
cp .env.local.example .env.local   # or set in Vercel dashboard
# set NEXT_PUBLIC_API_URL to your backend URL (VPS)
vercel --prod
```
Vercel auto-detects Next.js. Set the env var `NEXT_PUBLIC_API_URL` in the
project settings to point at the deployed backend.

## 2. Backend (FastAPI) → VPS / Docker Spaces

```bash
pip install -r requirements.txt
uvicorn serve.app:app --host 0.0.0.0 --port 8000
```

`serve/models/` already contains the exported TorchScript weights, so the service
starts in ML mode out of the box. Point the frontend's `NEXT_PUBLIC_API_URL` at this
backend.

## 3. Local (dev) — both together
```bash
# terminal 1
uvicorn serve.app:app --reload --port 8000
# terminal 2
cd web && pnpm install && pnpm dev
# open http://localhost:3000
```

## Notes
- The frontend calls the backend via `NEXT_PUBLIC_API_URL`. If that env var is
  **unset**, the frontend uses the same-origin relative path `/api/*`, and the
  Next.js dev server (`next.config.mjs` rewrites) proxies it to the local
  FastAPI service at `http://localhost:8000` — perfect for local dev with no
  CORS issues. In production, set `NEXT_PUBLIC_API_URL` to your deployed
  backend (e.g. your VPS URL) so the browser calls it directly.
- CORS is **off by default** in `serve/app.py`. With `NEXT_PUBLIC_API_URL`
  unset the frontend calls the same-origin `/api/*` path and needs no CORS at
  all; if the browser must call this service directly, set `ALLOWED_ORIGINS`
  to the frontend's origin.

### Environment variables

All of them are optional; the defaults are what the service uses when nothing
is set.

| Variable | Default | What it does |
|---|---|---|
| `ALLOWED_ORIGINS` | *(empty — no cross-origin access)* | Comma-separated CORS allow-list. Empty means no CORS middleware is installed. Set it to your frontend origin if the browser calls this service directly. |
| `MAX_UPLOAD_BYTES` | `10485760` (10 MB) | Hard cap on the request body, enforced **while the body streams** (ASGI middleware) so an oversized upload is cut off instead of being received in full first. |
| `MAX_INPUT_PIXELS` | `1200000` (~1.2 MP) | Hard cap on the decoded pixel count, checked from the image header before decoding. Matches the Streamlit demo. The old 4 MP default let a single 16.8 KB PNG allocate ~2.2 GB. |
| `MAX_CONCURRENT_INFERENCE` | `1` | How many inferences may run at once. Concurrent inferences stack their memory peaks linearly (measured: two 4 MP requests = exactly 2x one), and torch already saturates every core for one inference, so serialising is both faster and cheaper here. |
| `INFERENCE_QUEUE_TIMEOUT` | `30` | Seconds a request may wait for an inference slot before being shed with 503. |
| `ENABLE_API_DOCS` | `0` | Set to `1` to mount `/docs`, `/redoc` and `/openapi.json`. Off by default: they publish the full route inventory. |
| `RATE_LIMIT_CAPACITY` | `30` | Token bucket size per client IP (burst). |
| `RATE_LIMIT_REFILL_PER_SEC` | `0.5` | Token refill rate per second, i.e. ~30 requests/minute sustained. |
| `RATE_LIMIT_BUCKET_IDLE_SECONDS` | `3600` | Idle buckets are swept after this long, so the limiter cannot pin memory. |
| `TRUSTED_PROXY_IPS` | *(empty)* | Comma-separated IPs of reverse proxies you control. **Only when the direct peer is listed here is `X-Forwarded-For` honoured** — otherwise the header is ignored, because a client that can spoof it can also rotate it to dodge the rate limiter entirely. |

> Running behind nginx/Cloudflare? Put the proxy's address in
> `TRUSTED_PROXY_IPS` (e.g. `127.0.0.1` for a local nginx), otherwise every
> request will look like it comes from the proxy and share one rate-limit
> bucket.

## 4. Pushing to GitHub from a restricted network (e.g. an offline build box)
When the environment cannot reach `github.com` directly (TLS reset / proxy
whitelist), use a public GitHub mirror that the network *can* reach, e.g.
`ghproxy.net`. It proxies both `git` traffic and resolves the target repo
server-side, so the client never needs direct access to GitHub.

```bash
TOKEN=<YOUR_FINE_GRAINED_TOKEN>   # a fine-grained token with `repo` scope
# set the remote to go through the mirror (auth travels via the mirror):
git remote set-url origin \
  "https://oauth2:${TOKEN}@ghproxy.net/https://github.com/USER/REPO.git"
git push -u origin main
# to verify what landed:
git ls-tree -r --name-only origin/main
```

Caveats:
- The token passes through the third-party mirror — **rotate/revoke it right
  after pushing**, and only grant `repo` scope.
- If the repo was created with an auto-generated initial file (e.g. a LICENSE),
  merge it first: `git fetch origin main && git merge origin/main --allow-unrelated-histories`.
- Other mirrors that sometimes work: `fastgit.org`, `mirror.ghproxy.com`.
- This is only needed where GitHub is unreachable; on a normal machine just use
  `git push` with the plain `https://github.com/USER/REPO.git` URL.

## 5. Dependency audit: what is accepted and why

CI audits `requirements.lock.txt` with `pip-audit` (pinned version, OSV
service). That lock currently resolves to **23 known vulnerabilities in 2
packages** — 22 in `torch 2.6.0+cpu`, 1 in `pillow 13.0.0`. They are **not**
fixed, they are accepted on purpose, and each ID is listed with its reason in
[`.pip-audit-ignore`](.pip-audit-ignore).

**Why they are not reachable.** The one upload endpoint is `POST /api/predict`,
which takes an image plus `task`/`scale`. The image is decoded with PIL; no
model file or checkpoint is ever accepted from a client. The weights are the
TorchScript files committed under `serve/models/` and are read with
`torch.jit.load` only. The two offline scripts that do call `torch.load`
(`scripts/protocol_matrix.py`, `scripts/verify_batch.py`) pass
`weights_only=True` and only ever read this repository's own checkpoints. The
reported `torch.load` deserialization issues therefore have no path from a
request to a sink.

**Why they are not upgraded.** The PyTorch CPU index publishes no wheel newer
than `2.6.0+cpu` for Python 3.11 — the base image and CI both pin 3.11, and
`paper/FACTS.md` records the Py 3.11 / 3.13 environments. Clearing the rest
means a Python 3.12 base image, which changes CI, the image and the
cross-environment evidence at once. The `pillow` entry has no fix version at
all.

**What this does not do.** It does not turn the audit off: the IDs are passed
as `--ignore-vuln`, so any vulnerability *not* in the list still fails the job,
including newly disclosed ones. Re-open this when the base image moves to a
Python whose CPU wheels go beyond 2.6.0, or immediately if the service ever
starts accepting model files from clients.
