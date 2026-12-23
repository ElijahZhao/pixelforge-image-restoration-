# Inference service image for PixelForge (serve/).
#
# Scope note: this image runs the FastAPI backend only. The Next.js frontend
# in web/ is a separate build target - it deploys as static/Node output
# (Vercel or its own container) and talks to this service over HTTP. Bundling
# both into one image would drag a Node toolchain into an image that only
# needs Python, for no benefit.
#
# Build:
#   docker build -t pixelforge-serve .
#   # behind a slow link to PyPI, use a mirror for everything but torch:
#   docker build --build-arg PIP_INDEX_URL=https://mirrors.tencent.com/pypi/simple/ \
#       -t pixelforge-serve .
# Run:
#   docker run -p 8000:8000 pixelforge-serve
#   docker run -p 8000:8000 -e ALLOWED_ORIGINS=https://your-frontend pixelforge-serve

FROM python:3.11-slim

# Where every dependency except torch comes from. Kept as a build arg so a
# mirror can be substituted without editing this file; the default matches what
# the lock file used to hard-code.
ARG PIP_INDEX_URL=https://mirrors.tencent.com/pypi/simple/
ENV PIP_INDEX_URL=${PIP_INDEX_URL}

# torch's CPU wheels pull in libgomp at import time; without it the process
# dies on `import torch` with a cryptic shared-object error. Everything else
# is self-contained in the wheels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install deps first so the layer is cached across code edits. We install the
# lock file (fully pinned) rather than requirements.txt, so the image matches
# what CI audits with pip-audit.
COPY requirements.lock.txt ./

# Two steps, on purpose.
#
# 1) torch/torchvision come from the PyTorch index alone, with --no-deps.
#    That index is not torch-only: it mirrors the whole of PyPI and links
#    every file to files.pythonhosted.org. Used as an --extra-index-url (as
#    the lock file used to do) it makes pip merge those candidates for EVERY
#    package, so ordinary dependencies get pulled from that host too --
#    measured on a restricted network: 11 kB/s and a read timeout, against
#    11 MB/s from a mirror. --no-deps keeps the dependency lookup out of it.
# 2) Everything else comes from the lock file, which therefore carries no
#    index line of its own. torch's own dependencies are pinned there, and
#    pip skips torch itself because step 1 already installed that exact
#    version.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --no-deps \
        --index-url https://download.pytorch.org/whl/cpu \
        torch==2.6.0+cpu torchvision==0.21.0+cpu \
    && pip install --no-cache-dir -r requirements.lock.txt

# Bake the trained weights into the image: serve/model_loader.py looks for
# them under serve/models/ and falls back to the classical baseline when they
# are missing. Shipping them means the container starts in ML mode, not
# fallback mode.
COPY serve/ ./serve/
# `train/` is not imported by the service at runtime (verified: serve/ imports
# only fastapi, torch, torchvision, numpy, PIL and the stdlib), so this copy
# is not needed to serve requests. It is kept so that `train/export.py` can be
# run inside the container to produce a fresh TorchScript weight into
# serve/models/ -- the weights shipped above were produced by exactly that
# script. It costs ~600 KB and is the only reason it is here.
COPY train/ ./train/

# Run as a non-root user. The service only reads weights and writes nothing
# to disk, so it needs no ownership of the app tree.
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Healthcheck hits the endpoint the app already exposes, so an orchestrator
# can tell "process up" from "process actually serving".
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health').status==200 else 1)"

CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
