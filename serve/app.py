"""FastAPI inference service for the image restoration / enhancement website.

Endpoints
---------
  GET  /api/health          -> service status (which engines are ML vs classical)
  POST /api/predict         -> upload an image, get before/after as base64 PNG

The service uses trained TorchScript models when present in ``serve/models/``;
otherwise it transparently falls back to classical baselines so the site works
out of the box.

Run locally:
    uvicorn serve.app:app --reload --port 8000
"""

from __future__ import annotations

import base64
import io
import json
import os
import threading
import time

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from .classical import run_classical
from .model_loader import (
    get_sr_model,
    get_lowlight_model,
    predict_sr,
    predict_lowlight,
    looks_underexposed,
    mean_luminance,
    LOWLIGHT_MIN_GAIN,
)

# ---------------------------------------------------------------------------
# Interactive docs.
#
# `/docs` and `/openapi.json` publish the full route and schema inventory.
# That is a convenience for local development and an information leak on a
# public deployment: it tells a visitor exactly which endpoints exist, what
# they accept and which error shapes they return, which is reconnaissance
# this service otherwise gives away for free. `docs/API.md` is the hand-
# written reference and does not depend on either endpoint.
#
# Off by default; set ENABLE_API_DOCS=1 to bring them back.
# ---------------------------------------------------------------------------
_ENABLE_DOCS = os.getenv("ENABLE_API_DOCS", "0").strip().lower() in ("1", "true", "yes")

app = FastAPI(
    title="CV Restoration API",
    version="1.1.0",
    docs_url="/docs" if _ENABLE_DOCS else None,
    redoc_url="/redoc" if _ENABLE_DOCS else None,
    openapi_url="/openapi.json" if _ENABLE_DOCS else None,
)


# ---------------------------------------------------------------------------
# Resource limits. Without these, a single large
# upload can produce a multi-GB base64 response (SR x4 grows output linearly)
# and OOM the host. All limits are overridable via env vars.
# ---------------------------------------------------------------------------
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))   # 10 MB

# ---------------------------------------------------------------------------
# Pixel cap: 1.2 MP, not 4 MP.
#
# A byte cap alone does not bound memory, and neither does a pixel cap set
# from the INPUT size, because the peak is driven by the ACTIVATIONS, which
# for SR are allocated at the OUTPUT resolution. Measured on this service
# (CPU, torch 2.x, one request at a time):
#
#   2000x2000 (4 MP) SR x4 -> process RSS +2242 MB, 8.3 s
#   2000x2000 (4 MP) SR x2 -> process RSS +2289 MB, 14.9 s
#   2000x2000 (4 MP) lowlight -> process RSS +1585 MB, 3.4 s
#
# The upload that produced all three was a 16.8 KB PNG, so the amplification
# is ~130000x. SRResNet's upsample conv emits 64*scale^2 channels at the
# low-res resolution and PixelShuffle then materialises 64 channels at
# lr*scale; at 4 MP that is ~1 GB per tensor. The peak is essentially the
# same for x2 and x4 (both ~2.2 GB) because the extra channels of the x4
# upsample conv are paid for by its smaller spatial grid.
#
# So the cap is set from the measured cost per pixel rather than from what a
# "reasonable photo" is: SR peaks at ~512 bytes per input pixel and the
# low-light U-Net at ~400, so 4 MP buys ~2 GB per request. 1.2 MP keeps a
# single request near 600 MB, which is what the public Streamlit demo has
# used all along (`deploy/streamlit/streamlit_app.py`, MAX_INPUT_PIXELS =
# 1_200_000). The two surfaces were inconsistent; this aligns them, and the
# Streamlit figure is the one that has been running in production.
# ---------------------------------------------------------------------------
MAX_INPUT_PIXELS = int(os.getenv("MAX_INPUT_PIXELS", str(1_200_000)))         # ~1.2 MP

# ---------------------------------------------------------------------------
# Concurrency cap.
#
# The pixel cap bounds ONE request. `run_in_threadpool` hands inference to
# anyio's default worker pool (40 threads), so N simultaneous large uploads
# allocate N times the per-request peak: measured, two concurrent 4 MP SR x4
# requests reached +4272 MB, i.e. exactly 2x the single-request figure. The
# rate limiter does not help -- its bucket holds 30 tokens, which is enough
# to launch 30 concurrent inferences from one IP.
#
# A semaphore around the inference call bounds the sum instead of each term.
# Queued requests wait rather than being refused, so a burst is serialised
# instead of being turned into an OOM; the wait is bounded by
# INFERENCE_QUEUE_TIMEOUT so a stuck queue sheds load with 503 instead of
# holding connections open indefinitely.
# ---------------------------------------------------------------------------
MAX_CONCURRENT_INFERENCE = int(os.getenv("MAX_CONCURRENT_INFERENCE", "1"))
INFERENCE_QUEUE_TIMEOUT = float(os.getenv("INFERENCE_QUEUE_TIMEOUT", "30"))

# A threading semaphore, not an asyncio one. The inference runs in a worker
# thread (run_in_threadpool), so blocking here blocks only that thread and
# never the event loop. An asyncio.Semaphore would be wrong twice over: it
# binds to the event loop that first awaits it, and TestClient runs each
# request on a fresh loop, so a module-level instance would raise "bound to a
# different event loop" on the second request.
#
# The default is 1 because torch already uses every core for one inference, so
# two concurrent ones do not share the work -- they contend for it. Measured
# with four 1.2 MP SR x4 requests (2.4 s each when alone):
#
#   limit=1 -> all four 200, 7.5 s total, peak RSS +931 MB
#   limit=2 -> all four 200, 9.1 s total, peak RSS +1560 MB
#
# Serialising is both faster and cheaper here. Raise it only on a host where
# the inference is not already saturating the CPU.
_INFERENCE_SEM = threading.BoundedSemaphore(MAX_CONCURRENT_INFERENCE)


# ---------------------------------------------------------------------------
# Streaming body-size limit.
#
# The byte check in the `predict` handler could never be an early exit:
# `image: UploadFile = File(...)` makes FastAPI parse the multipart body
# BEFORE the handler runs, so by the time any handler-level check executes the
# upload has already been received and spooled to a temporary file.
# Measured on this service: a 40 MB chunked upload (no Content-Length) was
# written to /tmp in full -- the process's open file descriptors showed a
# 41.9 MB deleted temp file -- and only then rejected with 413. The handler's
# Content-Length check is equally late, for the same reason.
#
# So the limit has to live at the ASGI layer, where the body is still a
# stream. This wraps `receive`, counts what actually arrives, and aborts the
# request as soon as the cap is passed, without waiting for the rest.
# ---------------------------------------------------------------------------
class _BodyTooLarge(Exception):
    """Raised from the wrapped `receive` once the cap is exceeded."""


class _BodySizeLimitMiddleware:
    """Abort a request whose body exceeds ``MAX_UPLOAD_BYTES`` while streaming.

    Reads ``serve.app.MAX_UPLOAD_BYTES`` per request rather than capturing it
    at construction, so the existing tests that monkeypatch the module
    attribute keep working and the limit stays a single source of truth.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") not in ("POST", "PUT", "PATCH"):
            await self.app(scope, receive, send)
            return

        limit = MAX_UPLOAD_BYTES

        # Content-Length is advisory (a chunked request omits it) but when it
        # is present and already over the cap there is nothing to wait for.
        for name, value in scope.get("headers", ()):
            if name == b"content-length":
                try:
                    if int(value) > limit:
                        await self._reject(send, limit)
                        return
                except ValueError:
                    pass  # malformed: fall through to the streaming count
                break

        received = 0
        rejected = False

        async def limited_receive():
            nonlocal received, rejected
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit and not rejected:
                    # Answer now rather than raising: the exception would be
                    # swallowed by Starlette's multipart parser, which turns
                    # any failure during form parsing into a generic 400
                    # ("There was an error parsing the body") -- measured.
                    # Sending the 413 here is what makes the client see the
                    # real reason, and `rejected` stops the app from sending a
                    # second response on top of it.
                    rejected = True
                    await self._reject(send, limit)
                    raise _BodyTooLarge
            return message

        async def tracked_send(message):
            # Once the 413 has gone out, drop anything the app tries to send.
            # Starlette catches _BodyTooLarge, reports it as a body-parsing
            # error and emits its own 400; letting that through would corrupt
            # the response already on the wire.
            if rejected:
                return
            await send(message)

        try:
            await self.app(scope, limited_receive, tracked_send)
        except _BodyTooLarge:
            pass  # the 413 has already been sent

    @staticmethod
    async def _reject(send, limit: int):
        body = json.dumps({"error": f"upload too large (>{limit} bytes)"}).encode()
        await send({
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        })
        await send({"type": "http.response.body", "body": body})


app.add_middleware(_BodySizeLimitMiddleware)

# Align PIL's own decompression-bomb ceiling with our pixel cap, so an image
# whose header understates its real dimensions still trips PIL's guard rather
# than allocating unbounded memory on decode. PIL warns at *this* value and
# raises at 2x it.
Image.MAX_IMAGE_PIXELS = MAX_INPUT_PIXELS

# ---------------------------------------------------------------------------
# CORS.
#
# The service has no authentication and no user data, so an open CORS policy
# is not a data leak -- but it does let any page on the internet drive
# inference with the visitor's connection, i.e. use this host as free CPU.
# A wildcard default makes that the out-of-the-box behaviour, and the one
# deployment step most likely to be forgotten.
#
# So the default is now: no cross-origin access at all. The Next.js frontend
# does not need it -- with NEXT_PUBLIC_API_URL unset it calls the same-origin
# `/api/*` path and next.config.mjs proxies it (see web/lib/api.ts). Set
# ALLOWED_ORIGINS to the frontend's origin when the browser must call this
# service directly. `*` still works if explicitly configured.
# ---------------------------------------------------------------------------
_ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "")
ALLOWED_ORIGINS = [o.strip() for o in _ALLOWED_ORIGINS.split(",") if o.strip()]

if ALLOWED_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_methods=["GET", "POST"],
        # Only what the frontend actually sends. A wildcard here would let a
        # cross-origin caller attach arbitrary headers, which is more surface
        # than a form upload needs.
        allow_headers=["Content-Type", "Accept"],
    )

# ---------------------------------------------------------------------------
# Security response headers.
#
# The API returns JSON and base64 PNGs, never HTML it generates, so the main
# risk these address is a browser being told to treat a response as
# something it is not: nosniff stops MIME confusion on an upload echoed back,
# and DENY stops the JSON endpoints being framed.
#
# This is a raw ASGI middleware rather than `@app.middleware("http")`, which
# installs Starlette's BaseHTTPMiddleware. That matters for ordering:
# `add_middleware` prepends, so whichever middleware is registered LAST ends
# up outermost. BaseHTTPMiddleware buffers the whole request body before
# calling the inner app, so if it sat outside `_BodySizeLimitMiddleware` the
# body would be received in full before the streaming limit ever saw it --
# measured: the request came back 400 with an unparsed body instead of the
# 413 the limit produces. Registering both as raw ASGI middleware, in this
# order, keeps the size limit on the outside.
# ---------------------------------------------------------------------------
_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
}


class _SecurityHeadersMiddleware:
    """Add the security headers to every response, without touching the body."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = message.setdefault("headers", [])
                present = {name.lower() for name, _ in headers}
                for key, value in _SECURITY_HEADERS.items():
                    if key.lower().encode() not in present:
                        headers.append((key.lower().encode(), value.encode()))
            await send(message)

        await self.app(scope, receive, send_with_headers)


app.add_middleware(_SecurityHeadersMiddleware)


# ---------------------------------------------------------------------------
# Rate limiting. Inference is CPU-bound and can run for seconds, so a client
# that hammers /api/predict can starve every other request. There is no auth
# on this service, so a per-IP token bucket is the cheapest way to bound that.
#
# Deliberately in-process and in-memory: this is a single-instance demo, and
# pulling in a Redis-backed limiter would add a dependency and an ops concern
# for no real gain here. If the service is ever scaled to multiple instances,
# this limiter must move to a shared store or it will over-admit by N.
#
# Defaults: 30 requests burst, refilled at 0.5/s (~30/min). Override via env.
# ---------------------------------------------------------------------------
RATE_LIMIT_CAPACITY = int(os.getenv("RATE_LIMIT_CAPACITY", "30"))
RATE_LIMIT_REFILL_PER_SEC = float(os.getenv("RATE_LIMIT_REFILL_PER_SEC", "0.5"))

# ---------------------------------------------------------------------------
# Reverse-proxy trust.
#
# The limiter keys on the client IP, so the IP we derive must NOT be
# client-controllable. `X-Forwarded-For` is trivially spoofable: a client can
# send a different value on every request and land in a fresh bucket each
# time, which defeats the throttle completely. Measured on this service:
# 40 requests from one IP -> 30x200 then 10x429, while the same 40 requests
# with a rotating `X-Forwarded-For` -> 40x200, no limit at all. A throttle
# that any client can switch off is not a throttle.
#
# So the header is honoured ONLY when the direct peer is a proxy we control.
# List those peers in TRUSTED_PROXY_IPS (comma-separated). When it is empty
# -- the default -- the header is ignored and the socket peer is used.
# ---------------------------------------------------------------------------
TRUSTED_PROXY_IPS = {
    ip.strip() for ip in os.getenv("TRUSTED_PROXY_IPS", "").split(",") if ip.strip()
}

# Buckets are keyed by IP, so an attacker who can vary the key could also
# grow the dict without bound. Entries are swept once they have been idle
# for a while, which bounds the memory a single client can pin.
_BUCKET_IDLE_SECONDS = float(os.getenv("RATE_LIMIT_BUCKET_IDLE_SECONDS", "3600"))
_MAX_BUCKETS = 10_000

_rate_buckets: dict[str, tuple[float, float]] = {}  # ip -> (tokens, last_ts)


def _client_ip(request) -> str:
    # The socket peer is the only address we can trust by default.
    peer = request.client.host if request.client else "unknown"
    if TRUSTED_PROXY_IPS and peer in TRUSTED_PROXY_IPS:
        # We are behind a proxy we control, so the first hop it added is the
        # real client. Only the first entry is used: the rest of the chain is
        # whatever the client sent.
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()
    return peer


def _sweep_buckets(now: float) -> None:
    """Drop buckets that have been idle long enough to be re-created free."""
    stale = [ip for ip, (_, last) in _rate_buckets.items()
             if now - last > _BUCKET_IDLE_SECONDS]
    for ip in stale:
        _rate_buckets.pop(ip, None)
    if len(_rate_buckets) > _MAX_BUCKETS:
        # Still too many: drop the oldest ones first.
        order = sorted(_rate_buckets.items(), key=lambda kv: kv[1][1])
        for ip, _ in order[: len(_rate_buckets) - _MAX_BUCKETS]:
            _rate_buckets.pop(ip, None)


def _rate_limited(ip: str) -> bool:
    """Return True if this IP is over budget. Cheap token-bucket refill."""
    now = time.monotonic()
    tokens, last = _rate_buckets.get(ip, (float(RATE_LIMIT_CAPACITY), now))
    tokens = min(float(RATE_LIMIT_CAPACITY), tokens + (now - last) * RATE_LIMIT_REFILL_PER_SEC)
    if tokens < 1.0:
        _rate_buckets[ip] = (tokens, now)
        return True
    _rate_buckets[ip] = (tokens - 1.0, now)
    if len(_rate_buckets) > _MAX_BUCKETS:
        _sweep_buckets(now)
    return False


def _img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "engines": {
            "sr_scale2": "ml" if get_sr_model(2) else "classical",
            "sr_scale4": "ml" if get_sr_model(4) else "classical",
            "lowlight": "ml" if get_lowlight_model() else "classical",
        },
    }


@app.post("/api/predict")
async def predict(
    request: Request,
    image: UploadFile = File(...),
    task: str = Form("sr"),
    scale: int = Form(4),
):
    # Throttle before doing any work: this endpoint is unauthenticated and the
    # body read below is already cheap to abuse.
    if _rate_limited(_client_ip(request)):
        return JSONResponse(
            status_code=429,
            content={"error": "too many requests; slow down"},
            headers={"Retry-After": "2"},
        )

    # No byte-size check here on purpose. By the time this handler runs,
    # FastAPI has already parsed the multipart body into a spooled temp file
    # (`image: UploadFile = File(...)`), so a Content-Length check at this
    # point rejects nothing early -- measured: a 40 MB chunked upload was
    # fully written to /tmp before the handler's check produced its 413. The
    # real limit is `_BodySizeLimitMiddleware`, which counts the body while it
    # streams. `_predict_sync` keeps a post-read check as the backstop for any
    # path that reaches it without going through the middleware.
    raw = await image.read()

    # The inference is CPU-bound and can take seconds; running it directly in
    # the event loop would stall every other request (including /api/health).
    # Hand the whole thing -- semaphore included -- to a worker thread.
    #
    # The semaphore MUST be acquired inside that thread. Acquiring it here,
    # in the coroutine, blocks the event loop for the whole wait: a waiting
    # request stops every other request from being served, including the one
    # holding the semaphore, which cannot release it because its own
    # completion needs the loop. Measured with the wait in the coroutine and
    # MAX_CONCURRENT_INFERENCE=1: four 1.2 MP requests took 90 s and three of
    # them were shed as 503, while a single request alone takes 2.4 s. With
    # the wait moved into the thread, the same four requests serialise and
    # each still takes ~2.4 s.
    return await run_in_threadpool(_predict_guarded, raw, task, scale)


def _predict_guarded(raw: bytes, task: str, scale: int):
    """Take the inference slot, then run ``_predict_sync``; runs in a thread.

    Bounding concurrency bounds the SUM of the per-request memory peaks. Two
    concurrent 4 MP SR x4 requests were measured at +4272 MB -- exactly 2x the
    single-request peak -- and the rate limiter's 30-token bucket is enough to
    launch 30 of them at once, so the pixel cap alone does not bound memory.
    The wait is bounded so a stuck queue sheds load with 503 instead of
    holding connections open indefinitely.
    """
    if not _INFERENCE_SEM.acquire(timeout=INFERENCE_QUEUE_TIMEOUT):
        return JSONResponse(
            status_code=503,
            content={"error": "server busy; retry shortly"},
            headers={"Retry-After": "5"},
        )
    try:
        return _predict_sync(raw, task, scale)
    finally:
        _INFERENCE_SEM.release()


def _predict_sync(raw: bytes, task: str, scale: int):
    """Blocking inference body; runs in a worker thread (see `predict`)."""
    if task not in ("sr", "lowlight"):
        return JSONResponse(
            status_code=422, content={"error": "task must be 'sr' or 'lowlight'"}
        )
    if scale not in (2, 4):
        # Fall back to x4, the only scale with a trained weight: an unknown
        # scale should not silently land on the bicubic baseline.
        scale = 4

    # Reject oversized uploads before decoding them.
    if len(raw) > MAX_UPLOAD_BYTES:
        return JSONResponse(
            status_code=413,
            content={"error": f"upload too large (>{MAX_UPLOAD_BYTES} bytes)"},
        )

    # Validate the PIXEL COUNT from the header *before* decoding.
    # A byte-size cap alone does not bound memory: a 61 KB PNG can declare
    # 8000x8000 = 64 MP, and `.convert("RGB")` allocates ~385 MB to decode it
    # (measured). Repeating that request is a trivial OOM/DoS. PIL exposes
    # `.size` from the header without decoding, so we reject on dimensions
    # first and only then pay for the decode. `Image.MAX_IMAGE_PIXELS` (set to
    # our cap above) makes PIL raise during `open()` for oversized headers;
    # we surface that as 413 so the message matches the real reason.
    try:
        probe = Image.open(io.BytesIO(raw))
        pw, ph = probe.size
    except Image.DecompressionBombError:
        return JSONResponse(
            status_code=413,
            content={"error": f"image too large (limit {MAX_INPUT_PIXELS} pixels); "
                              f"downscale it first."},
        )
    except Exception:
        return JSONResponse(
            status_code=422, content={"error": "uploaded file is not a valid image"}
        )
    if pw * ph > MAX_INPUT_PIXELS:
        return JSONResponse(
            status_code=413,
            content={"error": f"image too large ({pw}x{ph} = {pw * ph} pixels; "
                              f"limit {MAX_INPUT_PIXELS}); downscale it first."},
        )

    try:
        original = probe.convert("RGB")
    except Image.DecompressionBombError:
        # Header understated the true size; PIL trips during decode.
        return JSONResponse(
            status_code=413,
            content={"error": f"image too large (limit {MAX_INPUT_PIXELS} pixels); "
                              f"downscale it first."},
        )
    except Exception:
        # Backstop for any other decode failure. 422 rather than 500.
        return JSONResponse(
            status_code=422, content={"error": "uploaded file is not a valid image"}
        )

    lr_display = None
    if task == "sr":
        ml_result = predict_sr(original, scale)
        engine = "ml" if ml_result is not None else "classical"
        result = ml_result if ml_result is not None else run_classical(original, task, scale)
        # "before" = the same low-res input upscaled by the classical bicubic
        # baseline, so before/after share one resolution and one reference frame
        # (the model's true output is lr*scale).
        lr = original.resize((max(1, original.width // scale),
                              max(1, original.height // scale)), Image.BICUBIC)
        before = lr.resize((lr.width * scale, lr.height * scale), Image.BICUBIC)
        # Extra field for the 3-panel frontends: the model's ACTUAL low-res input
        # (nearest-upscaled to `before`'s size for display). This keeps the demo
        # aligned with what SR really does ("map a low-res image to a high-res
        # one") and avoids the misleading "original vs reconstruction"
        # comparison (a full-res upload can never be beaten by a model that only
        # sees lr=input/scale).
        lr_display = lr.resize(before.size, Image.NEAREST)
        # The classical SR baseline returns orig*scale, while the ML output and
        # `before` are ~orig. Force `after` to `before`'s size so the comparison
        # slider stays pixel-aligned. This is a display-only resize, NOT a hidden
        # upscale; in the ML path the sizes already match (no-op).
        if result.size != before.size:
            result = result.resize(before.size, Image.BICUBIC)
    else:  # lowlight
        is_dark, _stats = looks_underexposed(original)
        ml_result = predict_lowlight(original) if is_dark else None
        guard_rejected = False
        if ml_result is not None:
            # OUTPUT guard: an enhancement that DARKENS its input is wrong by
            # definition -> discard it. Catches dark synthetic art, which passes
            # the input gate because it genuinely is dark.
            gain = mean_luminance(ml_result) - mean_luminance(original)
            if gain < LOWLIGHT_MIN_GAIN:
                ml_result = None
                guard_rejected = True
        engine = "ml" if ml_result is not None else "classical"
        result = ml_result if ml_result is not None else run_classical(original, task, scale)
        before = original

    # When no trained weight exists for the chosen task/scale, say so
    # explicitly instead of silently falling back to a classical baseline.
    if engine == "classical" and task == "lowlight" and guard_rejected:
        note = ("Classical adaptive-gamma baseline. The self-trained low-light "
                "U-Net was tried and DISCARDED because its output was DARKER "
                "than the input -- an 'enhancement' that darkens is wrong by "
                "definition. This happens when the image is dark but is not an "
                "underexposed photograph (e.g. night-scene artwork or a game "
                "screenshot): the model is trained on LOL-v1 real night photos "
                "and crushes shadows outside that domain.")
    elif engine == "classical" and task == "lowlight":
        note = ("Classical adaptive-gamma baseline. This image is not a low-light "
                "PHOTO, so the self-trained low-light U-Net was skipped: it is "
                "trained on LOL-v1 (real night photographs) and only helps a "
                "genuinely underexposed photo. The image is either already "
                "well-exposed, or it is a screenshot / synthetic image rather "
                "than a photograph. Running the model anyway would crush the "
                "shadows and DARKEN the picture (measured: median luminance "
                "0.26 -> 0.06). Upload a genuinely dark photo to exercise it.")
    elif engine == "classical":
        note = ("Classical baseline in use: no trained weight found for "
                f"{task} x{scale} (train & export one to switch to ML).")
    elif task == "sr":
        note = ("Super-resolution maps a LOW-RES input to a high-res output. "
                f"For a fair comparison, the middle panel shows the model's true "
                f"input (original downscaled by x{scale}). A model that only sees "
                f"1/{scale**2} of the pixels cannot out-detail a full-res original.")
    else:
        note = "Powered by a trained PyTorch model."

    payload = {
        "task": task,
        "scale": scale,
        "engine": engine,
        "before": _img_to_b64(before),
        "after": _img_to_b64(result),
        "note": note,
    }
    # 3-panel frontends use `lr` (the model's actual input); 2-panel ones ignore it.
    if lr_display is not None:
        payload["lr"] = _img_to_b64(lr_display)
    return payload


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
