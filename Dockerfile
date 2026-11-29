# ==============================================================================
# Multi-stage Dockerfile para izipay-mlops (Python 3.11, usuario no root)
# ==============================================================================
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install .

# ------------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    API_HOST=0.0.0.0 \
    API_PORT=8010

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 mlops \
    && useradd --uid 10001 --gid mlops --create-home --shell /bin/bash mlops

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=mlops:mlops config ./config
COPY --chown=mlops:mlops src ./src
COPY --chown=mlops:mlops main.py pyproject.toml ./

RUN mkdir -p datasets/raw datasets/interim datasets/processed models/registry \
    experiments/optuna reports/validation reports/eda reports/evaluation \
    reports/predictions reports/monitoring logs \
    && chown -R mlops:mlops /app

USER mlops

EXPOSE 8010

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://localhost:8010/health || exit 1

ENTRYPOINT ["python", "main.py"]
CMD ["serve"]
