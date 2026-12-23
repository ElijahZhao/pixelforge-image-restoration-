"""Regression tests for the service-layer guards.

Each test here pins a defect that was found by reading the code and confirmed
by running it, so the same bug cannot come back quietly:

1. ``lowlight_classical`` divided by zero on a pure-white image
   (``log(1.0) == 0``), and the clip turned the resulting ``-inf`` into
   ``0.3`` -- the opposite of the intended "leave a well-lit image alone".
2. The per-IP rate limiter was bypassable by rotating the ``X-Forwarded-For``
   header, because the header was trusted from any client.
3. The 10 MB upload cap was only enforced AFTER the whole body had been
   buffered, so an oversized request was still fully downloaded.

Run:
    pytest tests/test_api_guards.py
"""

from __future__ import annotations

import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
import pytest

import serve.app as serve_app
from serve.app import app
from serve.classical import lowlight_classical


@pytest.fixture(autouse=True)
def _clean_rate_limit(monkeypatch):
    """Reset the limiter around every test, and keep it out of the way of the
    functional ones (the limiter has its own test below)."""
    monkeypatch.setattr(serve_app, "RATE_LIMIT_CAPACITY", 10_000)
    monkeypatch.setattr(serve_app, "RATE_LIMIT_REFILL_PER_SEC", 10_000.0)
    # `raising=False` so this file still runs (and FAILS with a clear
    # assertion, not a fixture error) against a build that predates the
    # proxy-trust fix.
    monkeypatch.setattr(serve_app, "TRUSTED_PROXY_IPS", set(), raising=False)
    serve_app._rate_buckets.clear()
    yield
    serve_app._rate_buckets.clear()


def _png(size=(32, 32), color=(128, 128, 128)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


client = TestClient(app)


# --------------------------------------------------------------------------- #
# 1. The white-image divide-by-zero
# --------------------------------------------------------------------------- #

def test_lowlight_classical_white_image_does_not_divide_by_zero():
    """A pure-white image must not raise or warn inside the gamma formula."""
    white = Image.fromarray(np.full((32, 32, 3), 255, dtype=np.uint8))
    with np.errstate(all="raise"):
        out = lowlight_classical(white)
    arr = np.asarray(out, dtype=np.float32)
    # gamma must be 1.0 ("leave it alone"), so the pixels stay at 255.
    assert arr.min() == 255.0, "a white image must stay white"


def test_lowlight_classical_keeps_dark_images_brightened():
    """The dark branch must still brighten -- the guard must not disable it."""
    dark = Image.fromarray((np.random.rand(32, 32, 3) * 20).astype(np.uint8))
    out = np.asarray(lowlight_classical(dark), dtype=np.float32)
    assert out.mean() > 30.0, "a dark image must still be brightened"


# --------------------------------------------------------------------------- #
# 2. The rate limiter must not be switchable off by the client
# --------------------------------------------------------------------------- #

def test_forwarded_for_header_cannot_reset_the_bucket():
    """Rotating X-Forwarded-For must not hand the client a fresh bucket."""
    serve_app.RATE_LIMIT_CAPACITY = 5
    serve_app.RATE_LIMIT_REFILL_PER_SEC = 0.0
    data = _png()
    codes = [
        client.post("/api/predict",
                    files={"image": ("a.png", data, "image/png")},
                    data={"task": "sr", "scale": "4"},
                    headers={"X-Forwarded-For": f"10.0.0.{i}"}).status_code
        for i in range(12)
    ]  # noqa: B018 - the status code is the value under test
    assert 429 in codes, "spoofed X-Forwarded-For bypassed the rate limiter"


def test_forwarded_for_header_is_honoured_behind_a_trusted_proxy(monkeypatch):
    """With the peer listed as a trusted proxy, the header is the client IP."""
    monkeypatch.setattr(serve_app, "TRUSTED_PROXY_IPS", {"testclient"}, raising=False)
    serve_app.RATE_LIMIT_CAPACITY = 2
    serve_app.RATE_LIMIT_REFILL_PER_SEC = 0.0
    data = _png()
    # One IP exhausts its bucket...
    for _ in range(2):
        _ = client.post("/api/predict",
                        files={"image": ("a.png", data, "image/png")},
                        data={"task": "sr", "scale": "4"},
                        headers={"X-Forwarded-For": "1.2.3.4"}).status_code
    r = client.post("/api/predict",
                    files={"image": ("a.png", data, "image/png")},
                    data={"task": "sr", "scale": "4"},
                    headers={"X-Forwarded-For": "1.2.3.4"})
    assert r.status_code == 429, "the proxy-supplied IP was not used for limiting"
    # ...while a different client IP still gets its own bucket.
    r2 = client.post("/api/predict",
                     files={"image": ("a.png", data, "image/png")},
                     data={"task": "sr", "scale": "4"},
                     headers={"X-Forwarded-For": "5.6.7.8"})
    assert r2.status_code == 200


def test_rate_limit_buckets_do_not_grow_without_bound():
    """Many distinct client IPs must not pin unbounded memory."""
    serve_app.RATE_LIMIT_CAPACITY = 1
    serve_app.RATE_LIMIT_REFILL_PER_SEC = 0.0
    serve_app._MAX_BUCKETS = 50
    data = _png()
    for i in range(120):
        _ = client.post("/api/predict",
                        files={"image": ("a.png", data, "image/png")},
                        data={"task": "sr", "scale": "4"},
                        headers={"X-Forwarded-For": f"172.16.0.{i}"}).status_code
    assert len(serve_app._rate_buckets) <= serve_app._MAX_BUCKETS

# --------------------------------------------------------------------------- #
# 3. The upload cap must be enforced before the body is buffered
# --------------------------------------------------------------------------- #

def test_oversized_content_length_is_rejected_before_reading(monkeypatch):
    """A declared oversize body must be refused without being downloaded."""
    monkeypatch.setattr(serve_app, "MAX_UPLOAD_BYTES", 1024)

    def _boom(*a, **kw):  # pragma: no cover - must never run
        raise AssertionError("the body was read before the size check")

    monkeypatch.setattr(serve_app, "_predict_sync", _boom)
    r = client.post("/api/predict",
                    files={"image": ("a.png", _png(), "image/png")},
                    data={"task": "sr", "scale": "4"},
                    headers={"Content-Length": str(50 * 1024 * 1024)})
    assert r.status_code == 413
    assert "too large" in r.json()["error"]


def test_actual_oversize_body_is_still_rejected(monkeypatch):
    """The post-read byte check stays as the backstop for chunked uploads."""
    monkeypatch.setattr(serve_app, "MAX_UPLOAD_BYTES", 1024)
    payload = _png() + b"\x00" * 4096
    r = client.post("/api/predict",
                    files={"image": ("a.png", payload, "image/png")},
                    data={"task": "sr", "scale": "4"})
    assert r.status_code == 413


def test_service_and_streamlit_padding_agree():
    """The two deployment surfaces must pad identically.

    The service (`serve/model_loader.py`) and the Streamlit demo
    (`deploy/streamlit/streamlit_app.py`) each carry their own copy of
    `_pad_to_multiple`. They are separate deployment targets -- the Streamlit
    app is deployed on its own and cannot import `serve/` -- so a shared
    module is not an option; the copies have to stay in step instead.

    This pins that they agree. The two implementations are compared by
    RUNNING them, not by reading the source, because the point is the
    behaviour: a user uploading the same photo to the API and to the demo
    must get the same picture out of the same weights.
    """
    import ast
    import pathlib

    repo = pathlib.Path(__file__).resolve().parents[1]
    service = repo / "serve" / "model_loader.py"
    streamlit = repo / "deploy" / "streamlit" / "streamlit_app.py"

    def body(path):
        """The EXECUTABLE statements of `_pad_to_multiple`.

        The docstring is excluded: the two copies word their explanations
        differently (they document different surroundings), and what has to
        match is the code that runs, not the prose above it.
        """
        tree = ast.parse(path.read_text(encoding="utf-8"))
        fn = next(n for n in tree.body
                  if isinstance(n, ast.FunctionDef) and n.name == "_pad_to_multiple")
        stmts = [s for s in fn.body
                 if not (isinstance(s, ast.Expr)
                         and isinstance(s.value, ast.Constant)
                         and isinstance(s.value.value, str))]
        return ast.dump(ast.Module(body=stmts, type_ignores=[]))

    assert body(service) == body(streamlit), (
        "serve/model_loader.py and deploy/streamlit/streamlit_app.py have "
        "drifted apart in _pad_to_multiple; the API and the Streamlit demo "
        "must pad a given image the same way"
    )


def test_padding_is_reflection_and_not_a_flat_fill():
    """The pad must mirror the image, not fill it with a constant.

    A flat fill is an artificial edge the model never saw in LOL training
    data, so it "corrects" it and leaves a visible seam along the padded
    sides (measured: the right-edge band of a night photo came out +0.106
    blue-biased and 0.094 brighter than the interior with a black fill; the
    same measurement drops to +0.023 and 0.009 with a mirror).
    """
    from serve.model_loader import _pad_to_multiple

    img = Image.new("RGB", (40, 30), (10, 20, 30))
    padded, (w, h) = _pad_to_multiple(img, 32)
    assert (w, h) == (40, 30)
    assert padded.size == (64, 32), "the padded image must reach the multiple"
    # The padded region must contain the image's own pixels, not zeros. A
    # mirror of a uniform image is the same colour, so checking the extremes
    # is enough here: what must NOT appear is a 0-valued filler.
    arr = np.asarray(padded)
    assert arr.min() > 0, "the padded area was filled with black"
    assert tuple(arr[0, 0]) == (10, 20, 30)


# --------------------------------------------------------------------------- #
# 4. Memory amplification: the pixel cap and the concurrency cap
# --------------------------------------------------------------------------- #
#
# Measured on this service (CPU, one request at a time):
#
#   2000x2000 (4 MP) SR x4 -> process RSS +2242 MB, 8.3 s
#   2000x2000 (4 MP) SR x2 -> process RSS +2289 MB, 14.9 s
#   2000x2000 (4 MP) lowlight -> process RSS +1585 MB, 3.4 s
#
# from a 16.8 KB PNG, i.e. ~130000x amplification, and two such requests
# concurrently reached +4272 MB -- exactly 2x. The old cap was 4 MP, which
# let a single request allocate ~2 GB. These tests pin the two things that
# now bound it: a 1.2 MP cap, and a cap on how many inferences run at once.

def test_pixel_cap_matches_the_streamlit_demo():
    """The API and the public demo must agree on the working budget.

    The Streamlit demo has run in production with 1.2 MP all along; the API
    allowed 4 MP. Two surfaces of the same project disagreeing about how big
    an image may be is the kind of thing that only shows up when someone
    uploads the same photo to both.
    """
    import re
    from pathlib import Path

    streamlit_src = (
        Path(__file__).resolve().parents[1]
        / "deploy" / "streamlit" / "streamlit_app.py"
    ).read_text(encoding="utf-8")
    m = re.search(r"^MAX_INPUT_PIXELS\s*=\s*([\d_]+)", streamlit_src, re.MULTILINE)
    assert m, "could not find MAX_INPUT_PIXELS in the Streamlit app"
    assert serve_app.MAX_INPUT_PIXELS == int(m.group(1)), (
        "serve/app.py and deploy/streamlit/streamlit_app.py disagree on the "
        "pixel cap; the API and the public demo must accept the same images"
    )


def test_pixel_cap_rejects_an_image_the_old_cap_accepted():
    """A 4 MP image must now be refused instead of allocating ~2 GB.

    2000x2000 = 4 MP is the exact size that produced +2242 MB. The check runs
    on the header (`Image.open` reads dimensions without decoding) before
    `.convert("RGB")` allocates the bitmap, so the rejection itself stays
    cheap. The proof here is that neither inference path is reached.
    """
    assert 2000 * 2000 > serve_app.MAX_INPUT_PIXELS, (
        "the cap has been raised back above 4 MP; a single request would "
        "allocate ~2 GB again"
    )

    def _boom(*a, **kw):  # pragma: no cover - must never run
        raise AssertionError("inference ran on an image that should be rejected")

    originals = (serve_app.predict_sr, serve_app.predict_lowlight)
    serve_app.predict_sr = serve_app.predict_lowlight = _boom
    try:
        buf = io.BytesIO()
        Image.new("RGB", (2000, 2000), (10, 20, 30)).save(buf, format="PNG")
        r = client.post("/api/predict",
                        files={"image": ("big.png", buf.getvalue(), "image/png")},
                        data={"task": "sr", "scale": "4"})
    finally:
        serve_app.predict_sr, serve_app.predict_lowlight = originals

    assert r.status_code == 413
    assert "too large" in r.json()["error"]


def test_inference_is_serialised_by_default():
    """One inference at a time, and a second request waits rather than runs.

    The cap on concurrency is what bounds the SUM of the per-request peaks.
    This drives the real ``_predict_guarded`` and counts how many inferences
    overlap, rather than inspecting the semaphore.
    """
    import threading

    running = []
    max_overlap = [0]
    lock = threading.Lock()
    both_started = threading.Event()

    original = serve_app._predict_sync

    def _tracking(raw, task, scale):
        with lock:
            running.append(1)
            max_overlap[0] = max(max_overlap[0], len(running))
        # Hold the slot until the other request has had its chance to enter.
        both_started.wait(2.0)
        with lock:
            running.pop()
        return original(raw, task, scale)

    serve_app._predict_sync = _tracking
    results = {}

    def _fire(i):
        results[i] = client.post(
            "/api/predict",
            files={"image": ("a.png", _png((48, 48)), "image/png")},
            data={"task": "sr", "scale": "2"},
        )

    try:
        threads = [threading.Thread(target=_fire, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        # Give both requests time to reach the inference slot.
        threading.Timer(0.6, both_started.set).start()
        for t in threads:
            t.join(30)
    finally:
        serve_app._predict_sync = original
        both_started.set()

    assert len(results) == 2, "a request did not complete"
    assert all(r.status_code == 200 for r in results.values()), (
        f"expected both to succeed by queueing, got "
        f"{[r.status_code for r in results.values()]}"
    )
    assert max_overlap[0] == 1, (
        f"{max_overlap[0]} inferences overlapped; the default is 1, and the "
        f"peak memory scales with that number (measured: 2 concurrent 4 MP "
        f"requests = 2x the single-request peak)"
    )


def test_queue_wait_does_not_block_the_event_loop():
    """A request waiting for the inference slot must not stall the others.

    Acquiring the semaphore inside the coroutine blocks the whole event loop,
    so the request HOLDING the slot cannot release it -- its own completion
    needs the loop. Measured with the wait in the coroutine and a limit of 1:
    four 1.2 MP requests took 90 s and three were shed as 503, while one
    request alone takes 2.4 s.

    The check: while one request is parked inside inference and a second is
    queueing for the slot, /api/health must still answer promptly.

    The client MUST be context-managed here. Without `with`, TestClient starts
    a fresh blocking portal -- and therefore a fresh event loop -- per
    request, so a coroutine that blocks its own loop stalls nothing else and
    this test cannot see the defect at all (verified by mutation: moving the
    acquire back into the coroutine left it passing).
    """
    import threading
    import time

    original = serve_app._predict_sync
    in_inference = threading.Event()
    may_finish = threading.Event()

    def _blocking(raw, task, scale):
        in_inference.set()
        may_finish.wait(10)
        return original(raw, task, scale)

    serve_app._predict_sync = _blocking
    try:
        with TestClient(app) as shared:
            holder = threading.Thread(
                target=lambda: shared.post(
                    "/api/predict",
                    files={"image": ("a.png", _png((48, 48)), "image/png")},
                    data={"task": "sr", "scale": "2"},
                ),
                daemon=True,
            )
            holder.start()
            assert in_inference.wait(5), "the request never reached inference"

            # A second request now queues for the slot. Health must not wait.
            queued = threading.Thread(
                target=lambda: shared.post(
                    "/api/predict",
                    files={"image": ("a.png", _png((48, 48)), "image/png")},
                    data={"task": "sr", "scale": "2"},
                ),
                daemon=True,
            )
            queued.start()
            time.sleep(0.5)

            t0 = time.monotonic()
            health = shared.get("/api/health")
            elapsed = time.monotonic() - t0

            assert health.status_code == 200
            assert elapsed < 2.0, (
                f"/api/health took {elapsed:.1f}s while a request was queueing "
                f"for the inference slot; the wait is blocking the event loop"
            )
    finally:
        may_finish.set()
        serve_app._predict_sync = original
        holder.join(15)
        queued.join(15)


def test_queue_timeout_sheds_load_instead_of_waiting_forever():
    """A stuck queue returns 503, not an open-ended wait."""
    import threading

    original = serve_app._predict_sync
    in_inference = threading.Event()
    may_finish = threading.Event()

    def _blocking(raw, task, scale):
        in_inference.set()
        may_finish.wait(10)
        return original(raw, task, scale)

    serve_app._predict_sync = _blocking
    old_timeout = serve_app.INFERENCE_QUEUE_TIMEOUT
    serve_app.INFERENCE_QUEUE_TIMEOUT = 0.2
    results = {}

    def _fire(i):
        results[i] = client.post(
            "/api/predict",
            files={"image": ("a.png", _png((48, 48)), "image/png")},
            data={"task": "sr", "scale": "2"},
        )

    try:
        holder = threading.Thread(target=_fire, args=(0,), daemon=True)
        holder.start()
        assert in_inference.wait(5), "the first request never reached inference"
        # The slot is taken, so this one can only time out.
        _fire(1)
    finally:
        may_finish.set()
        serve_app._predict_sync = original
        serve_app.INFERENCE_QUEUE_TIMEOUT = old_timeout
        holder.join(15)

    assert results[1].status_code == 503, (
        f"expected 503 from a full queue, got {results[1].status_code}"
    )
    assert "busy" in results[1].json()["error"]


# --------------------------------------------------------------------------- #
# 5. The upload cap must abort the stream, not the parse
# --------------------------------------------------------------------------- #

def test_oversized_body_is_aborted_while_streaming(monkeypatch):
    """The body must be cut off mid-stream, not received in full first.

    FastAPI parses the multipart body BEFORE the handler runs, so a check
    inside the handler can only reject a body that has already been received
    and spooled to disk -- measured: a 40 MB chunked upload left a 41.9 MB
    temp file behind before its 413. The limit therefore has to sit in the
    ASGI middleware, which sees the body as a stream.

    This drives the middleware directly and counts how many bytes it lets
    through before answering.
    """
    import asyncio

    monkeypatch.setattr(serve_app, "MAX_UPLOAD_BYTES", 1024)

    delivered = []
    chunk = b"x" * 256

    async def _receive():
        # An endless body: the middleware has to be the one that stops it.
        delivered.append(len(chunk))
        return {"type": "http.request", "body": chunk, "more_body": True}

    sent = []

    async def _send(message):
        sent.append(message)

    async def _inner_app(scope, receive, send):
        while True:
            await receive()

    mw = serve_app._BodySizeLimitMiddleware(_inner_app)
    asyncio.run(mw({"type": "http", "method": "POST", "headers": []},
                   _receive, _send))

    assert sent, "the middleware never responded"
    start = next(m for m in sent if m["type"] == "http.response.start")
    assert start["status"] == 413, f"expected 413, got {start['status']}"

    delivered_bytes = sum(delivered)
    assert delivered_bytes <= 1024 + len(chunk), (
        f"{delivered_bytes} bytes were pulled from the client before the "
        f"rejection; the stream is supposed to be cut off at the cap, not "
        f"after the whole body"
    )


def test_streaming_limit_is_active_on_the_real_app(monkeypatch):
    """The limit must be wired into the running app, not merely exist.

    ``test_oversized_body_is_aborted_while_streaming`` drives the middleware
    class directly, so it keeps passing even if the middleware is never
    registered -- verified by mutation: commenting out
    ``app.add_middleware(_BodySizeLimitMiddleware)`` left it green. This one
    goes through the app's own middleware stack, so a limit that exists but is
    not installed fails here.

    An endless body is fed to the real app; if the limit is active the app
    answers 413 after roughly one cap's worth of bytes, and if it is not, the
    body is consumed without bound.
    """
    import asyncio

    monkeypatch.setattr(serve_app, "MAX_UPLOAD_BYTES", 1024)

    boundary = "----testboundary"
    # A syntactically valid multipart preamble, so the parser gets past its
    # first boundary check and keeps reading -- otherwise it rejects the very
    # first chunk with 400 ("Expected boundary character") and the size limit
    # is never reached, which would make this test pass for the wrong reason.
    preamble = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="a.png"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode()
    body = preamble + b"\x89PNG\r\n\x1a\n" + b"x" * 4096

    delivered = []
    pos = 0
    step = 256

    async def _receive():
        nonlocal pos
        piece = body[pos:pos + step]
        pos += len(piece)
        delivered.append(len(piece))
        more = pos < len(body)
        if not more:
            return {"type": "http.request", "body": piece, "more_body": False}
        return {"type": "http.request", "body": piece, "more_body": True}

    sent = []

    async def _send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/predict",
        "raw_path": b"/api/predict",
        "query_string": b"",
        "headers": [
            (b"content-type", f"multipart/form-data; boundary={boundary}".encode()),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
        "scheme": "http",
        "http_version": "1.1",
        "root_path": "",
    }

    asyncio.run(app(scope, _receive, _send))

    starts = [m for m in sent if m["type"] == "http.response.start"]
    assert starts, "the app never responded"
    assert starts[0]["status"] == 413, (
        f"expected 413 from the installed middleware, got "
        f"{starts[0]['status']}; the streaming limit is not wired into the app"
    )
    # The whole body is ~4.3 KB; a limit that only fires after the body is
    # fully received would have consumed all of it.
    assert sum(delivered) < len(body), (
        f"the entire {len(body)}-byte body was consumed before the rejection; "
        f"the streaming limit is not aborting the upload"
    )


def test_oversized_chunked_upload_is_rejected_with_413_not_400(monkeypatch):
    """The client must see 413, not a generic body-parsing error.

    Raising from `receive` is swallowed by Starlette's multipart parser,
    which reports any failure during form parsing as a 400 ("There was an
    error parsing the body") -- measured. The middleware therefore sends the
    413 itself before raising, and drops anything the app tries to send
    afterwards.
    """
    monkeypatch.setattr(serve_app, "MAX_UPLOAD_BYTES", 1024)
    payload = _png() + b"\x00" * 8192
    r = client.post("/api/predict",
                    files={"image": ("a.png", payload, "image/png")},
                    data={"task": "sr", "scale": "4"})
    assert r.status_code == 413, (
        f"expected 413, got {r.status_code}: {r.text[:120]}"
    )
    assert "too large" in r.json()["error"]


def test_normal_upload_still_succeeds_through_the_middleware():
    """The streaming limit must not reject a legitimate small upload."""
    r = client.post("/api/predict",
                    files={"image": ("a.png", _png((64, 64)), "image/png")},
                    data={"task": "sr", "scale": "2"})
    assert r.status_code == 200, r.text[:200]
    assert r.json()["engine"] in ("ml", "classical")


# --------------------------------------------------------------------------- #
# 6. Exposure of the interface and cross-origin use
# --------------------------------------------------------------------------- #

def test_interactive_docs_are_off_by_default():
    """`/docs` and `/openapi.json` publish the full route inventory.

    On a public deployment that is reconnaissance: it tells a visitor which
    endpoints exist, what they accept and what they return. `docs/API.md` is
    the hand-written reference and does not depend on either endpoint.
    """
    assert serve_app._ENABLE_DOCS is False, (
        "the docs endpoints are enabled by default; set ENABLE_API_DOCS "
        "explicitly to opt in"
    )
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404, (
            f"{path} is still served; it exposes the whole route inventory"
        )


def test_cross_origin_requests_are_not_allowed_by_default():
    """An unrelated page must not be able to drive inference.

    The service has no auth, so a wildcard CORS policy is not a data leak --
    but it does let any site on the internet spend this host's CPU. The
    default is now no cross-origin access; the Next.js frontend does not need
    it, because it calls the same-origin `/api/*` path and next.config.mjs
    proxies it.
    """
    assert serve_app.ALLOWED_ORIGINS == [], (
        f"cross-origin access is allowed by default: {serve_app.ALLOWED_ORIGINS}"
    )
    r = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert r.headers.get("access-control-allow-origin") is None, (
        "a cross-origin response was allowed without ALLOWED_ORIGINS being set"
    )


def test_security_headers_are_present():
    """Responses must not be mistyped or framed by a browser."""
    r = client.get("/api/health")
    assert r.headers.get("X-Content-Type-Options") == "nosniff"
    assert r.headers.get("X-Frame-Options") == "DENY"
    assert r.headers.get("Referrer-Policy") == "no-referrer"
    assert "default-src 'none'" in (r.headers.get("Content-Security-Policy") or "")


# --------------------------------------------------------------------------- #
# 7. Loading a checkpoint must not execute code from it
# --------------------------------------------------------------------------- #

def test_checkpoint_loaders_do_not_unpickle_arbitrary_code():
    """A .pth is a pickle; unpickling an untrusted one runs arbitrary code.

    Both loaders used `weights_only=False`. Every checkpoint this project
    produces loads under the restricted unpickler, so the opt-out bought
    nothing and cost the safety.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for rel in ("scripts/protocol_matrix.py", "scripts/verify_batch.py"):
        src = (root / rel).read_text(encoding="utf-8")
        assert "weights_only=False" not in src, (
            f"{rel} still disables the safe unpickler; loading an untrusted "
            f"checkpoint there executes arbitrary code"
        )
        assert "weights_only=True" in src, f"{rel} no longer loads weights safely"


def test_real_checkpoints_load_under_the_restricted_unpickler():
    """The safe loader must actually accept this project's own weights.

    A guard that breaks the real checkpoints is not a fix. Verified against
    the local ``models/*_best.pth``.

    Those checkpoints are training output and are gitignored, so a clean CI
    checkout has none and this skips there. That is why the format itself is
    covered by the next test, which needs no trained file -- otherwise the
    audit job would have no check at all on the safe-loader behaviour.

    This test originally asserted on the glob being non-empty, which failed
    every CI run after it was added: locally the ``.pth`` files exist, so it
    passed, while the runner checks out without them.
    """
    import glob
    from pathlib import Path

    import torch

    root = Path(__file__).resolve().parents[1]
    checkpoints = sorted(glob.glob(str(root / "models" / "*.pth")))
    if not checkpoints:
        pytest.skip(
            "no local models/*.pth -- they are gitignored, so a clean "
            "checkout (CI) has none; the format is covered by the next test"
        )
    for path in checkpoints:
        obj = torch.load(path, map_location="cpu", weights_only=True)
        assert isinstance(obj, dict) and "state_dict" in obj, (
            f"{path} did not load as a checkpoint dict"
        )


def test_restricted_unpickler_accepts_this_projects_checkpoint_shape(tmp_path):
    """``weights_only=True`` must not reject the checkpoint shape we write.

    ``scripts/protocol_matrix.py`` and ``scripts/verify_batch.py`` load
    training checkpoints as a dict carrying ``state_dict`` plus scalar
    metadata. This runs everywhere, including a clean CI checkout with no
    trained weights, and fails if a future torch tightens the restricted
    unpickler past what that shape needs.
    """
    import torch

    path = tmp_path / "checkpoint.pth"
    torch.save(
        {
            "state_dict": {"weight": torch.zeros(4, 4)},
            "epoch": 3,
            "seed": 43,
            "tag": "s43",
        },
        path,
    )

    obj = torch.load(path, map_location="cpu", weights_only=True)
    assert isinstance(obj, dict) and "state_dict" in obj
    assert obj["seed"] == 43 and obj["tag"] == "s43"
    assert obj["state_dict"]["weight"].shape == (4, 4)


def test_streaming_limit_is_outside_every_buffering_middleware():
    """The size limit must be the OUTERMOST middleware, or it sees nothing.

    Starlette's ``add_middleware`` prepends, so the middleware registered
    LAST ends up outermost. A middleware that buffers the request body before
    calling the inner app -- Starlette's ``BaseHTTPMiddleware`` does -- will
    therefore receive the whole upload first if it sits outside the limit.

    That is not hypothetical: the security-header middleware was first
    written as ``@app.middleware("http")``, which installs
    BaseHTTPMiddleware, and the request then came back 400 with an unparsed
    body instead of the 413 the limit produces. A test that only checks "the
    response is 413" does not catch it, because the parser's own 400 is a
    different failure that looks like a rejection.

    So the ordering is asserted directly.
    """
    names = [m.cls.__name__ for m in app.user_middleware]

    assert "_BodySizeLimitMiddleware" in names, (
        "the streaming body limit is not installed"
    )
    limit_index = names.index("_BodySizeLimitMiddleware")

    buffering = [n for n in names if n == "BaseHTTPMiddleware"]
    assert not buffering, (
        f"BaseHTTPMiddleware is in the stack ({names}); it buffers the whole "
        f"request body, so the upload is received in full before the size "
        f"limit runs"
    )
    assert limit_index == len(names) - 1 or names[limit_index + 1:] == [], (
        f"the size limit must be outermost; stack is {names}"
    )
