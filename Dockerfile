# ============================================================
# Survivalence – Multi-stage Dockerfile
# Production-ready AI video intelligence system
# ============================================================

# ---- Stage 1: Builder ----
FROM python:3.11-slim AS builder

WORKDIR /build

# System deps for OpenCV, scipy, etc.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    libgomp1 \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---- Stage 2: Runtime ----
FROM python:3.11-slim AS runtime

# Labels
LABEL maintainer="Survivalence Team"
LABEL description="AI Video Intelligence System for Surveillance Behavior Prediction"
LABEL version="1.0.0"

WORKDIR /app

# System deps needed at runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgl1-mesa-glx \
    libgomp1 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -s /bin/bash survivalence

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY config/ /app/config/
COPY survivalence/ /app/survivalence/
COPY main.py /app/

# Create data directories
RUN mkdir -p /app/data/models /app/data/snapshots /app/data/clips \
             /app/data/retraining_clips /app/data/training_export \
             /app/logs \
    && chown -R survivalence:survivalence /app

# Switch to non-root user
USER survivalence

# Environment
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    SURVIVALENCE_ENV=production \
    SURVIVALENCE_LOG_LEVEL=INFO

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 --start-period=40s \
    CMD curl -f http://localhost:8000/api/system/status || exit 1

EXPOSE 8000

# Run with uvicorn
CMD ["python", "-m", "uvicorn", "survivalence.api.app:create_app", \
     "--factory", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--log-level", "info"]
