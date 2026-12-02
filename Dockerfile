# ── Fraud scoring service ──────────────────────────────────────────────────
# Multi-stage build: smaller final image, no build deps at runtime.
#
# Build:   docker build -t fraud-scorer .
# Run:     docker run -p 8000:8000 fraud-scorer                      (live c, shadow a)
# Rollback: docker run -p 8000:8000 -e MODEL_VERSION=a fraud-scorer
# ──────────────────────────────────────────────────────────────────────────

# ── Stage 1: install Python deps ──────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /install

COPY requirements-serve.txt .
RUN pip install --no-cache-dir --prefix=/deps -r requirements-serve.txt


# ── Stage 2: runtime image ────────────────────────────────────────────────
FROM python:3.11-slim

LABEL maintainer="Michael Samuel"
LABEL description="Real-time fraud scoring service (LightGBM + FastAPI)"

# LightGBM needs the OpenMP runtime, which the slim image lacks
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /deps /usr/local

WORKDIR /app

# Service code and the artefacts it loads (no training code or data)
COPY app/ app/
COPY models/lgbm_champion.txt models/lgbm_velocity.txt models/cat_mappings.json \
     models/feature_names.json models/feature_names_c.json models/
COPY output/results.json output/results_c.json output/

# Non-root user
RUN useradd -m -u 1001 scorer
USER scorer

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

EXPOSE 8000

# MODEL_VERSION: "c" = velocity model (live), "a" = Project A model (rollback).
# SHADOW_MODE: request | all | off
ENV MODEL_VERSION=c
ENV SHADOW_MODE=request
ENV VELOCITY_STORE=memory

CMD ["python3", "-m", "uvicorn", "app.main:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--log-level", "info"]
