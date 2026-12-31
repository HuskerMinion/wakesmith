# syntax=docker/dockerfile:1
ARG WAKESMITH_ACCEL=cpu

FROM ghcr.io/astral-sh/uv:0.11.16 AS uv

FROM ubuntu:24.04 AS os-cpu
FROM os-cpu AS os-cuda
FROM os-cpu AS os-rocm
FROM --platform=linux/amd64 intel/compute-runtime:26.31.39395.13-runtime-ubuntu24.04 AS os-xpu-amd64
FROM os-xpu-amd64 AS os-xpu

FROM os-cpu AS build-base
COPY --from=uv /uv /usr/local/bin/uv
ENV PATH="/opt/wakesmith/venv/bin:${PATH}" \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    VIRTUAL_ENV=/opt/wakesmith/venv

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --managed-python --python 3.12 /opt/wakesmith/venv

# A version bump should leave the dependency layers cached.
FROM build-base AS requirements
RUN --mount=type=bind,source=pyproject.toml,target=/build/pyproject.toml <<'SH'
python - <<'PYTHON'
import tomllib
from pathlib import Path

project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
Path("/requirements.txt").write_text("\n".join(project["dependencies"]) + "\n")
PYTHON
SH

FROM build-base AS dependencies
# Resolve microWakeWord and WakeSmith together, keeping their transitive Numba
# and enum backport dependencies compatible with Python 3.12.
COPY --from=requirements /requirements.txt ./
COPY src/wakesmith/setup_env.py ./wakesmith/
RUN --mount=type=cache,target=/root/.cache/uv <<'SH'
python - <<'PYTHON'
from pathlib import Path
from wakesmith.setup_env import install_microwakeword

install_microwakeword(
    "-r", "requirements.txt", "numba>=0.61", "backports-strenum<1.3",
    src=Path("/opt/microWakeWord"),
)
PYTHON
SH

FROM dependencies AS torch
ARG WAKESMITH_ACCEL
ARG TARGETARCH
RUN if [ "$WAKESMITH_ACCEL" != cpu ] && [ "$TARGETARCH" != amd64 ]; then \
        echo "GPU images require --platform linux/amd64" >&2; exit 1; \
    fi
# Choose the wheel at build time. The host GPU only needs to be visible at runtime.
RUN --mount=type=cache,target=/root/.cache/uv \
    python -c 'import sys; from wakesmith.setup_env import install_torch; install_torch(sys.argv[1])' "${WAKESMITH_ACCEL}" \
    && uv pip check

FROM build-base AS package
COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv build --wheel --out-dir /wheel

FROM os-${WAKESMITH_ACCEL} AS runtime
LABEL org.opencontainers.image.source="https://github.com/HuskerMinion/wakesmith"

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates espeak-ng git libdrm-amdgpu1 libgomp1 libnuma1 libsndfile1 openssl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 wakesmith \
    && install -d -o wakesmith -g wakesmith /data

COPY --from=dependencies /opt/python /opt/python
COPY --from=torch /opt/wakesmith/venv /opt/wakesmith/venv
# The editable install needs the checkout at the same path in the final image.
COPY --from=dependencies /opt/microWakeWord /opt/microWakeWord

RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=from=package,source=/wheel,target=/wheel \
    uv pip install --python /opt/wakesmith/venv/bin/python --link-mode copy --offline --no-deps /wheel/*.whl \
    && uv pip check --python /opt/wakesmith/venv/bin/python

ENV PATH="/opt/wakesmith/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    WAKESMITH_HOST=0.0.0.0 \
    WAKESMITH_PORT=8765 \
    WAKESMITH_CONTAINER=1 \
    WAKESMITH_HOME=/data \
    HF_HOME=/data/huggingface \
    TORCH_HOME=/data/torch
USER wakesmith
WORKDIR /data
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD ["python", "-c", "import os, socket; host = os.environ['WAKESMITH_HOST']; port = int(os.environ['WAKESMITH_PORT']); socket.create_connection(('127.0.0.1' if host == '0.0.0.0' else host, port), timeout=3).close()"]
ENTRYPOINT ["wakesmith"]
CMD ["serve"]
