# Docker & CD Deployment Guide

English | [简体中文](README.zh-CN.md)

> These Markdown docs are for repository maintenance and operations only. They are excluded from the Docker build context via `docker/Dockerfile.dockerignore` (`**/*.md`) and do not trigger the CD workflow (`!**/*.md` in `.github/workflows/cd.yml`).

## Directory Structure

- `docker/Dockerfile`: Multi-stage production serving image based on digest-pinned `python:3.10-slim`.
- `docker/Dockerfile.dockerignore`: Excludes `.git`, raw data, tests, Markdown docs, and local `model_artifacts/`, keeping only runtime serving files in the build context.
- `docker/requirements-serving.txt`: Container serving dependencies pinned in sync with the root `requirements.txt` (including `matplotlib==3.10.9`, since `catboost==1.2.10` declares `matplotlib` as a transitive dependency and pinning prevents floating installs).
- `docker/README.md` / `docker/README.zh-CN.md`: Bilingual Docker & CD documentation (excluded from the final image).

## Image Behavior & Security Design

1. **Two-stage build**:
   - The `builder` stage creates `/opt/venv` and installs `docker/requirements-serving.txt` with `--only-binary=:all:` so multi-arch QEMU builds never fall back to source compilation.
   - The `runtime` stage copies only `/opt/venv`, `frontend/`, `source/`, `production_model.json`, and the staged model artifacts (`<model_name>.joblib`, `matrices.npz`, `model_manifest.json`). Model artifacts and `production_model.json` are copied with `--chmod=0444` to remain readable regardless of host umask.
2. **Non-root & read-only runtime**: Runs as unprivileged user `appuser` (UID/GID `10001`, `--no-create-home`), sets `HOME=/tmp` and `MPLCONFIGDIR=/tmp/matplotlib` to writable temp paths, and operates with `--read-only` and `--cap-drop=ALL`.
3. **Default server settings & lifecycle**:
   - Bind address: `PM25_HOST=0.0.0.0`, default port: `PORT=8000`.
   - Entrypoint: `python -B frontend/server.py`.
   - Built-in `HEALTHCHECK` probes `http://127.0.0.1:${PORT}/api/health` every 30s.
   - On `SIGTERM`, performs bounded graceful shutdown, draining in-flight requests within the timeout and exiting cleanly with exit code `0`.
4. **Model configuration**: Driven by `production_model.json` at the repository root (currently `blend_catboost_80_analog_20` with validation MSE gate `<= 35.0`).
5. **Multi-arch support**: Images published from `main` to GHCR are multi-arch OCI Indexes (`linux/amd64` + `linux/arm64`); pulling `:prod` or `@sha256:...` automatically selects the host's native architecture.

## Local Build & Run

Run from the repository root:

```bash
# 1. Rebuild prepared data and train/export the configured production model bundle under model_artifacts/current
python -B -m source.prepare
python -B -m source.prepare_recent_weather
python -B -m source.build_experiment_matrices
python -B -m source.build_release_model \
  --config production_model.json \
  --output-dir model_artifacts

# 2. Verify SHA-256 checksums + MSE gate and stage real (non-symlink) files into docker_artifacts/ (matches CD)
python3 -B source/verify_release_bundle.py \
  --bundle-dir model_artifacts/current \
  --model-name blend_catboost_80_analog_20 \
  --max-val-mse 35.0 \
  --stage-dir docker_artifacts

# 3. Build the image (requires BuildKit for docker/Dockerfile.dockerignore; default in Docker 23+)
DOCKER_BUILDKIT=1 docker build \
  -f docker/Dockerfile \
  --build-arg MODEL_NAME=blend_catboost_80_analog_20 \
  --build-arg ARTIFACTS_DIR=docker_artifacts \
  --build-arg APP_VERSION=local \
  --build-arg MODEL_VERSION=local \
  -t pm25-serving:local \
  .

# 4. Run with production hardening flags
docker run -d --name pm25-serving \
  -p 127.0.0.1:8000:8000 \
  --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  --cap-drop=ALL \
  --security-opt=no-new-privileges:true \
  --memory=1536m \
  pm25-serving:local

# 5. Verify service health
curl -fsS http://127.0.0.1:8000/api/health
```

## CD Pipeline Behavior (`.github/workflows/cd.yml`)

CD handles **automated training/caching, building, hardened smoke testing, signing, and GHCR tag promotion**. Host deployment is performed manually by pulling the verified image and restarting the container; CD does not connect to target servers.

### Triggers & Branch Behavior

- **Push to `main` (or manual `workflow_dispatch` on `main` with empty `rollback_digest`)**:
  1. **Config & raw data verification**: Validates `production_model.json` and verifies SHA-256 checksums of all versioned raw observations.
  2. **Model cache & training**: Looks up cached model artifacts by a deterministic code/data fingerprint. On cache hit, the pure-stdlib verifier `source/verify_release_bundle.py` checks `SHA256SUMS`, `model_manifest.json`, and the MSE gate before reusing; otherwise the pipeline retrains from scratch (or when `force_retrain=true` is checked on manual dispatch). The same script verifies and stages real artifacts into `docker_artifacts/` prior to the Docker build.
  3. **Multi-arch build & hardened smoke tests**: Builds `linux/amd64,linux/arm64` via QEMU + Buildx and pushes `:candidate-sha-<12-char-sha>` to GHCR, then runs the exact pushed digest on `ubuntu-latest` (`linux/amd64`) with production hardening flags to verify `/api/health`, `/`, `/api/meta`, `/api/predict/origin`, `/api/predict/custom`, UID `10001`, and bounded `SIGTERM` graceful shutdown. (Note: smoke tests cover `linux/amd64`; on first `linux/arm64` host deployment, manually verify image pull and inference endpoints.)
  4. **Monotonic promotion guard**: Verifies that the commit currently backing `:prod` on GHCR is an ancestor of the target commit so queued older runs cannot overwrite newer releases (unwraps multi-arch OCI Indexes; same-commit `force_retrain=true` updates are allowed).
  5. **Signing & promotion**: Signs and verifies the digest with keyless Sigstore Cosign OIDC (`--recursive`, covering both the OCI Index and platform child manifests), generates a SLSA build provenance attestation, promotes `:prod` and `:sha-<12-char-sha>` to the exact signed digest, and prints ready-to-run verification commands in the GitHub Actions Summary.
- **Manual `workflow_dispatch` on non-`main` branches (empty `rollback_digest`)**:
  - Builds a local `linux/amd64` dry-run image (`pm25-candidate:smoke`, `load: true`) and runs hardened smoke tests without pushing to GHCR, signing, or touching `:prod`.
- **Concurrency protection**: `promote-production` and `rollback-production` share a single serialized queue (`cancel-in-progress: false`, `queue: max`) so `:prod` updates never race and new pushes cannot cancel queued rollbacks.

### GHCR Tag Conventions

| Tag | Description |
|---|---|
| `:prod` | Latest verified and signed production image recommended for deployment |
| `:sha-<12-char-sha>` | Signed release tag corresponding to a specific commit |
| `:candidate-sha-<12-char-sha>` | Candidate image pushed during build (before signing/promotion; kept as an audit trail and can be pruned periodically via GHCR retention settings) |

## Manual Production Pull & Verification

After a successful `main` release, copy the image `digest` and `cosign verify` command directly from the GitHub Actions run Summary:

```bash
IMAGE_REF="ghcr.io/ricardoypeng/singapore-air-quality-forecasting"
DIGEST="sha256:<64-hex-char digest from GitHub Actions Summary>"

# 1. Optional: verify the image signature using the same Cosign major version as CD (v2.x)
cosign verify \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  --certificate-identity "https://github.com/ricardoypeng/singapore-air-quality-forecasting/.github/workflows/cd.yml@refs/heads/main" \
  "${IMAGE_REF}@${DIGEST}"

# 2. Pull the image (exact digest recommended; :prod also works and auto-matches amd64/arm64)
docker pull "${IMAGE_REF}@${DIGEST}"

# 3. Replace and start the container (use -p 127.0.0.1:8000:8000 if fronted by a local Nginx/Caddy reverse proxy)
docker rm -f pm25-serving 2>/dev/null || true
docker run -d --name pm25-serving \
  --restart unless-stopped \
  -p 8000:8000 \
  --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  --cap-drop=ALL \
  --security-opt=no-new-privileges:true \
  --memory=1536m \
  "${IMAGE_REF}@${DIGEST}"
```

## Explicit Rollback Procedure

To point GHCR `:prod` back to an earlier signed release:

1. In GitHub Actions, open **CD (Config-Driven Train, Verify, Promote & Sign)** and click **Run workflow**.
2. Select branch **`main`** (non-`main` rollbacks are rejected immediately by `reject-non-main-rollback`).
3. Enter the target historical image's full `sha256:<64-hex-chars>` digest in `rollback_digest`.
4. The workflow skips training and building, verifies the target digest's Cosign signature (must be issued by `cd.yml@refs/heads/main` of this repository), and repoints `:prod` to that exact digest.
5. On the deployment host, pull the updated `:prod` (or the target `@sha256:...` digest) and restart the container.
