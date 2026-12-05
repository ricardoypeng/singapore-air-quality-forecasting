# Docker 与 CD 部署说明

[English](README.md) | 简体中文

> 本文档仅用于仓库内维护与运维说明，已通过 `docker/Dockerfile.dockerignore`（`**/*.md`）排除出 Docker 构建上下文，且不会触发 CD 工作流（`.github/workflows/cd.yml` 中配置了 `!**/*.md`）。

## 目录结构

- `docker/Dockerfile`：多阶段构建生产推理镜像（基于固定 digest 的 `python:3.10-slim`）。
- `docker/Dockerfile.dockerignore`：排除 `.git`、原始数据、测试、Markdown 文档与本地 `model_artifacts/`，仅保留运行服务必需文件。
- `docker/requirements-serving.txt`：容器推理环境依赖（与根目录 `requirements.txt` 保持同步锁定；因 `catboost==1.2.10` 声明了 `matplotlib` 为传递依赖，显式锁定 `matplotlib==3.10.9` 以避免安装浮动版本）。
- `docker/README.md` / `docker/README.zh-CN.md`：中英文 Docker 与 CD 说明文档，不进入最终镜像。

## 镜像行为与安全设计

1. **两阶段构建**：
   - `builder` 阶段创建 `/opt/venv` 并以 `--only-binary=:all:` 安装 `docker/requirements-serving.txt`，避免多架构 QEMU 构建时意外回退到源码编译。
   - `runtime` 阶段仅复制 `/opt/venv`、`frontend/`、`source/`、`production_model.json` 以及构建期暂存的模型产物（`<model_name>.joblib`、`matrices.npz`、`model_manifest.json`），其中模型产物与配置文件均显式以 `--chmod=0444` 写入，避免受宿主机 umask 影响。
2. **非 root 与只读运行**：容器内置无登录用户 `appuser`（UID/GID `10001`，`--no-create-home`），并将 `HOME=/tmp`、`MPLCONFIGDIR=/tmp/matplotlib` 指向可写临时目录，配合只读根文件系统（`--read-only`）与 `--cap-drop=ALL` 运行。
3. **默认配置与端口**：
   - 监听地址：`PM25_HOST=0.0.0.0`，默认端口：`PORT=8000`。
   - 启动命令：`python -B frontend/server.py`。
   - 内置 `HEALTHCHECK` 每 30 秒访问 `http://127.0.0.1:${PORT}/api/health`。
   - 收到 `SIGTERM` 时执行有界优雅关机，等待在途请求结束并在超时内干净退出（退出码 `0`）。
4. **模型配置来源**：由仓库根目录 `production_model.json` 决定生产模型（当前为 `blend_catboost_80_analog_20`，验证集 MSE 门禁 `<= 35.0`）。
5. **双架构支持**：`main` 分支发布到 GHCR 的镜像为 `linux/amd64` + `linux/arm64` 双架构 OCI Index，不同架构主机拉取 `:prod` 或 `@sha256:...` 时会自动匹配原生架构。

## 本地构建与运行

在仓库根目录执行：

```bash
# 1. 准备数据并训练/导出当前生产模型产物（会在 model_artifacts/current 下生成）
python -B -m source.prepare
python -B -m source.prepare_recent_weather
python -B -m source.build_experiment_matrices
python -B -m source.build_release_model \
  --config production_model.json \
  --output-dir model_artifacts

# 2. 校验产物 SHA-256 与 MSE 门禁，并将真实文件暂存到 docker_artifacts/（与 CD 完全一致）
python3 -B source/verify_release_bundle.py \
  --bundle-dir model_artifacts/current \
  --model-name blend_catboost_80_analog_20 \
  --max-val-mse 35.0 \
  --stage-dir docker_artifacts

# 3. 构建镜像（需启用 BuildKit 以生效 docker/Dockerfile.dockerignore，Docker 23+ 默认开启）
DOCKER_BUILDKIT=1 docker build \
  -f docker/Dockerfile \
  --build-arg MODEL_NAME=blend_catboost_80_analog_20 \
  --build-arg ARTIFACTS_DIR=docker_artifacts \
  --build-arg APP_VERSION=local \
  --build-arg MODEL_VERSION=local \
  -t pm25-serving:local \
  .

# 4. 以生产加固参数启动容器
docker run -d --name pm25-serving \
  -p 127.0.0.1:8000:8000 \
  --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  --cap-drop=ALL \
  --security-opt=no-new-privileges:true \
  --memory=1536m \
  pm25-serving:local

# 5. 验证服务健康状态
curl -fsS http://127.0.0.1:8000/api/health
```

## CD 流水线行为（`.github/workflows/cd.yml`）

CD 负责**自动构建、测试、签名并更新 GHCR 标签**；部署侧由人工手动拉取镜像并重启容器，CD 不会自动连接目标主机。

### 触发与分支行为

- **推送到 `main`（或 `main` 上手动触发且未填 `rollback_digest`）**：
  1. **数据与配置校验**：校验 `production_model.json` 参数及原始数据 SHA-256。
  2. **模型缓存与训练**：按代码/数据指纹查缓存；缓存命中时由纯标准库脚本 `source/verify_release_bundle.py` 校验 `SHA256SUMS`、`model_manifest.json` 与 MSE 门禁，通过则直接复用，否则重新训练（手动触发时可勾选 `force_retrain=true` 强制跳过缓存重训）；构建前同样由该脚本完成校验并将真实产物暂存至 `docker_artifacts/`。
  3. **双架构构建与加固冒烟测试**：通过 QEMU + Buildx 构建 `linux/amd64,linux/arm64` 双架构原生镜像并推送候选索引 `:candidate-sha-<12位commit>` 到 GHCR，随后在 `ubuntu-latest`（`linux/amd64`）runner 上按生产加固参数启动容器，验证 `/api/health`、`/`、`/api/meta`、`/api/predict/origin`、`/api/predict/custom`、UID `10001` 与 `SIGTERM` 优雅退出。（注：冒烟测试仅覆盖 `linux/amd64` 运行时；首次在 `linux/arm64` 主机部署时建议手动确认一次拉取与推理接口。）
  4. **单调防覆盖检查**：检查当前 GHCR 上 `:prod` 的 commit 是否为本次 commit 的祖先，防止旧队列任务覆盖新版本（支持解析多架构 OCI Index；同 commit 上手动 `force_retrain=true` 允许覆盖更新）。
  5. **签名与晋升**：使用 Cosign（无密钥 OIDC，开启 `--recursive` 覆盖 OCI Index 及各架构子清单）签名并验签，生成 SLSA 构建来源证明，最后将 `:prod` 与 `:sha-<12位commit>` 指向本次镜像的精确 digest，并在 GitHub Actions Summary 中输出验证命令。
- **非 `main` 分支手动触发（未填 `rollback_digest`）**：
  - 仅在 runner 本地以 `load: true` 构建 `linux/amd64` 单架构镜像（`pm25-candidate:smoke`）并执行加固冒烟测试（Docker Buildx `load: true` 仅支持单架构），**不推送 GHCR、不签名、不影响 `:prod`**。
- **并发保护**：`promote-production` 与 `rollback-production` 共享同一个串行队列（`cancel-in-progress: false`、`queue: max`），避免多个任务并发改写 `:prod`，也不会因新提交而取消排队中的回滚。

### GHCR 标签约定

| 标签 | 说明 |
|---|---|
| `:prod` | 当前生产推荐拉取的最新已验证镜像 |
| `:sha-<12位commit>` | 对应 commit 的已签名发布版本标签 |
| `:candidate-sha-<12位commit>` | 构建阶段推送的候选镜像（签名与晋升前；默认保留作审计记录，可按需在 GHCR 定期清理） |

## 生产环境手动拉取与验签

每次 `main` 发布成功后，可在 GitHub Actions 运行页的 Summary 中直接复制镜像 `digest` 与 `cosign verify` 命令。

```bash
IMAGE_REF="ghcr.io/ricardoypeng/singapore-air-quality-forecasting"
DIGEST="sha256:<从 GitHub Actions Summary 复制的 64 位摘要>"

# 1. 可选：使用与 CD 相同主版本的 Cosign（v2.x）校验镜像签名
cosign verify \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  --certificate-identity "https://github.com/ricardoypeng/singapore-air-quality-forecasting/.github/workflows/cd.yml@refs/heads/main" \
  "${IMAGE_REF}@${DIGEST}"

# 2. 拉取镜像（推荐按精确 digest 拉取，也可直接拉取 :prod；自动匹配 amd64/arm64 原生架构）
docker pull "${IMAGE_REF}@${DIGEST}"

# 3. 替换并启动容器（若前置有本机 Nginx/Caddy 等反向代理，建议改为 -p 127.0.0.1:8000:8000）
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

## 显式回滚流程

若新版本线上出现异常，需要把 GHCR `:prod` 切回之前的历史版本：

1. 在 GitHub Actions 中选择 **CD (Config-Driven Train, Verify, Promote & Sign)**，点击 **Run workflow**。
2. 分支选择 **`main`**（非 `main` 分支会被 `reject-non-main-rollback` 直接拒绝）。
3. 在 `rollback_digest` 输入目标历史镜像的完整 `sha256:<64位十六进制>` 摘要。
4. 工作流会跳过训练与构建，校验目标镜像的 Cosign 签名（必须由本仓库 `cd.yml@refs/heads/main` 签发），并将 `:prod` 切回该摘要。
5. 回滚完成后，在部署侧手动拉取新的 `:prod`（或直接拉取目标 `@sha256:...`）并重启容器即可。
