# syntax=docker/dockerfile:1.7
# Parakeet TDT speech-to-text, RunPod serverless worker (linux/amd64, NVIDIA GPU, CUDA 12).
#
# Everything is pinned: base images by digest, Python packages by uv.lock (hashes), models by Hugging Face
# commit + sha256 (models.json). Model layers come first and code last, so a code change re-pulls a few KB.

ARG PYTHON_IMAGE=python:3.12.16-slim-trixie@sha256:83a3d520b9b3bb2e3e81f8fec33f263e4f51c64f08673e16aba0830a2d4a5a4b
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.11.26@sha256:3d868e555f8f1dbc324afa005066cd11e1053fc4743b9808ca8025283e65efa5
ARG FFMPEG_IMAGE=mwader/static-ffmpeg:9.1-1@sha256:52d9dd0ea1d6521e6205634f27bb187860b1c5a4bb8f7f1279aded27184ae138

# ---- models: fetched at pinned revisions, every file checked against its sha256 ----------------------------
FROM ${PYTHON_IMAGE} AS fetch
WORKDIR /build
COPY models.json scripts/fetch_models.py ./

FROM fetch AS model-vad
RUN python fetch_models.py models.json silero-vad /models

FROM fetch AS model-v2
RUN python fetch_models.py models.json parakeet-tdt-0.6b-v2 /models

FROM fetch AS model-v3
RUN python fetch_models.py models.json parakeet-tdt-0.6b-v3 /models

# ---- Python environment from the lock file -----------------------------------------------------------------
FROM ${UV_IMAGE} AS uv
FROM ${PYTHON_IMAGE} AS deps
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /build
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --python /usr/local/bin/python3.12

FROM ${FFMPEG_IMAGE} AS ffmpeg

# ---- runtime -----------------------------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS runtime
LABEL org.opencontainers.image.title="parakeet-runpod-worker" \
      org.opencontainers.image.description="NVIDIA Parakeet TDT speech-to-text for RunPod serverless (onnx-asr, CUDA 12)" \
      org.opencontainers.image.licenses="MIT"

RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin worker

COPY --from=ffmpeg /ffmpeg /ffprobe /usr/local/bin/
COPY --from=model-vad /models/ /models/
COPY --from=model-v2 /models/ /models/
COPY --from=model-v3 /models/ /models/
COPY --from=deps /opt/venv /opt/venv

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODELS_DIR=/models \
    HF_HUB_OFFLINE=1 \
    RUNPOD_LOG_LEVEL=INFO \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/nvidia/cublas/lib:/opt/venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:/opt/venv/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib:/opt/venv/lib/python3.12/site-packages/nvidia/cudnn/lib:/opt/venv/lib/python3.12/site-packages/nvidia/cufft/lib:/opt/venv/lib/python3.12/site-packages/nvidia/curand/lib:/opt/venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib

WORKDIR /app
COPY models.json handler.py ./
COPY parakeet_worker ./parakeet_worker

USER 10001
CMD ["python", "-u", "handler.py"]
