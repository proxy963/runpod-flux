# syntax=docker/dockerfile:1.7
#
#   slim  ~9 GB    runtime + handler, no weights. For iterating on handler code.
#   full  ~43 GB on disk, 27.65 GB compressed pull. Adds the 33.75 GB diffusers
#         subset of FLUX.1-dev.
#
#   docker build --target slim --platform linux/amd64 -t flux-serverless:slim .
#   docker build --target full --platform linux/amd64 \
#       --secret id=hf_token,env=HF_TOKEN -t <user>/flux-serverless:v1 .
#
# Layer order keeps iteration cheap. The weights are fetched in their own stage
# and copied into the final image underneath the code layers, so a handler fix
# rebuilds and re-pushes kilobytes. The downloader stage installs only
# huggingface_hub, which means a requirements.txt change no longer re-downloads
# 34 GB; only an edit to src/model.py does, because model.py is the downloader's
# one input. (A base change still re-snapshots the two weight COPY layers
# locally, which takes a few minutes of disk time but no network.)
#
# The HF token enters as a BuildKit secret. An ARG would be recorded in
# `docker history`, and an ENV would be baked into the image.

ARG PYTHON_BASE=python:3.12-slim@sha256:57cd7c3a7a273101a6485ba99423ee568157882804b1124b4dd04266317710de

FROM ${PYTHON_BASE} AS base

# Baked build identity, echoed as worker.build in every response. Releases are
# verified from the data path — during rolling releases the console shows the new
# version while stale workers keep serving the old one. Declared here, assigned
# as the LAST layer of each runnable stage so it never invalidates build cache.
ARG BUILD_ID=dev

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    MODEL_PATH=/models/FLUX.1-dev

WORKDIR /app

# torch comes from the PyTorch index to pin the CUDA flavor explicitly. Installed
# in its own layer so a requirements.txt edit does not re-download the ~3 GB wheel.
# cu128 adds Blackwell kernels (B200 sm_100, RTX PRO 6000 sm_120) that the cu124
# build lacked — cu124 covered sm_50-90 only and crash-looped on Blackwell hosts.
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Import-check the dependency stack so a mis-pin fails the build instead of a
# billed worker. The handler itself cannot be imported here; it needs a GPU.
RUN python -c "import runpod, torch, diffusers; from diffusers import FluxPipeline"

# --------------------------------------------------------------------------
FROM base AS slim

COPY handler.py test_input.json ./
COPY src ./src
ARG BUILD_ID
ENV BUILD_ID=${BUILD_ID}
CMD ["python3", "-u", "handler.py"]

# --------------------------------------------------------------------------
# The downloader does not build on `base`: it needs nothing but huggingface_hub,
# and keeping it independent means torch or requirements changes never
# invalidate the 34 GB download.
FROM ${PYTHON_BASE} AS downloader

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app

# Same pins as requirements.txt so the fetch behaves identically to the runtime.
RUN pip install --no-cache-dir huggingface_hub==1.26.0 hf-xet==1.5.2

COPY src/model.py ./src/model.py

# Two downloads (~9.9 GB encoders, ~23.8 GB transformer) rather than one, so a
# dropped connection restarts from the smaller boundary. Each RUN removes the
# hf caches (the session cache under /root and the per-file resume bookkeeping
# under the target's .cache) so verify audits exactly the tree that ships.
RUN --mount=type=secret,id=hf_token,required=true \
    HF_TOKEN="$(cat /run/secrets/hf_token)" python3 src/model.py download --layer encoders \
    && rm -rf /root/.cache/huggingface /models/FLUX.1-dev/.cache

RUN --mount=type=secret,id=hf_token,required=true \
    HF_TOKEN="$(cat /run/secrets/hf_token)" python3 src/model.py download --layer transformer \
    && rm -rf /root/.cache/huggingface /models/FLUX.1-dev/.cache

# Runs after the ~34 GB download: a missing or duplicated shard fails the build.
RUN python3 src/model.py verify

# Split the tree so the final image gets two weight layers instead of one 34 GB
# blob. Pushes and pulls resume at the layer boundary.
RUN mkdir -p /models-transformer/FLUX.1-dev \
    && mv /models/FLUX.1-dev/transformer /models-transformer/FLUX.1-dev/transformer

# --------------------------------------------------------------------------
FROM base AS full

# Weights first (~10 GB, then ~23.8 GB), code last: the only layers a handler
# fix touches are the small ones on top. Copying all of src/ into the downloader
# instead would put the worker code upstream of the weights, and every code edit
# would re-download 34 GB.
COPY --from=downloader /models /models
COPY --from=downloader /models-transformer /models

# Guard against the mv/COPY reconstruction above drifting in a future edit; a
# mistake there would ship a 43 GB image with no transformer.
RUN test -f /models/FLUX.1-dev/model_index.json \
    && test -d /models/FLUX.1-dev/transformer \
    && test -d /models/FLUX.1-dev/vae

COPY handler.py test_input.json ./
COPY src ./src

# The weights are in the image, so the worker has no reason to reach Hugging
# Face. Offline mode makes an unexpected fetch fail immediately instead of
# silently downloading 34 GB on a billed GPU, and removes any need for a token
# at runtime. Only set on `full`; `slim` relies on the fallbacks in src/app.py.
ENV HF_HUB_OFFLINE=1

ARG BUILD_ID
ENV BUILD_ID=${BUILD_ID}
CMD ["python3", "-u", "handler.py"]
