# syntax=docker/dockerfile:1.7

FROM python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY docker/requirements-serving.txt ./
RUN pip install --no-cache-dir --only-binary=:all: -r requirements-serving.txt


FROM python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d AS runtime

ARG MODEL_NAME=blend_catboost_80_analog_20
ARG ARTIFACTS_DIR=docker_artifacts
ARG APP_VERSION=dev
ARG MODEL_VERSION=local

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME="/tmp" \
    MPLCONFIGDIR="/tmp/matplotlib" \
    PATH="/opt/venv/bin:$PATH" \
    PM25_HOST="0.0.0.0" \
    PORT="8000" \
    PM25_APP_VERSION="${APP_VERSION}" \
    PM25_MODEL_VERSION="${MODEL_VERSION}" \
    PM25_CHECKPOINT_PATH="/app/artifacts/${MODEL_NAME}.joblib" \
    PM25_MATRICES_PATH="/app/artifacts/matrices.npz" \
    PM25_MANIFEST_PATH="/app/artifacts/model_manifest.json"

RUN groupadd --gid 10001 appuser && \
    useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin appuser && \
    install -d -m 0755 /app/artifacts

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
# Place large cached model artifacts before app code so frontend/source edits reuse model layers
COPY --chmod=0444 ${ARTIFACTS_DIR}/${MODEL_NAME}.joblib /app/artifacts/${MODEL_NAME}.joblib
COPY --chmod=0444 ${ARTIFACTS_DIR}/matrices.npz /app/artifacts/matrices.npz
COPY --chmod=0444 ${ARTIFACTS_DIR}/model_manifest.json /app/artifacts/model_manifest.json
# Retained in-image alongside model_manifest.json (PM25_MANIFEST_PATH) for runtime auditability
COPY --chmod=0444 production_model.json /app/production_model.json
COPY source/ /app/source/
COPY frontend/ /app/frontend/

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-B", "-c", "import os, urllib.request; port = (os.environ.get('PORT') or '').strip() or '8000'; urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health', timeout=3).read()"]

ENTRYPOINT ["python", "-B", "frontend/server.py"]
