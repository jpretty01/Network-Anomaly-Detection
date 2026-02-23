# Network Anomaly Detection System - Dockerfile
# Multi-stage build for a lean production inference image
# Base: python:3.9-slim for minimal attack surface

FROM python:3.9-slim AS base

# Set environment variables for reproducibility and non-interactive installs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install OS-level dependencies required by numpy/scipy/matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── Dependency layer (cached unless requirements.txt changes) ──────────────────
FROM base AS dependencies

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# ── Application layer ──────────────────────────────────────────────────────────
FROM dependencies AS app

# Copy source code
COPY src/ ./src/
COPY deployment/ ./deployment/

# Create directories for data, models, and results
# (mount these as volumes at runtime — do NOT bake data into the image)
RUN mkdir -p data models results

# Copy data README so users know what to place here
COPY data/.gitkeep ./data/.gitkeep

# Non-root user for security best practices
RUN useradd --create-home --shell /bin/bash nads && \
    chown -R nads:nads /app
USER nads

# Default entrypoint: run inference script
# Override at runtime with: docker run nads:latest python src/train_supervised.py
ENTRYPOINT ["python"]
CMD ["src/inference.py", "--help"]

# ── Usage ──────────────────────────────────────────────────────────────────────
# Build:
#   docker build -t nads:latest .
#
# Run inference:
#   docker run --rm \
#     -v $(pwd)/data:/app/data \
#     -v $(pwd)/models:/app/models \
#     -v $(pwd)/results:/app/results \
#     nads:latest src/inference.py --input data/sample_input.csv
#
# Run training:
#   docker run --rm \
#     -v $(pwd)/data:/app/data \
#     -v $(pwd)/models:/app/models \
#     -v $(pwd)/results:/app/results \
#     nads:latest bash -c "python src/train_supervised.py && python src/train_unsupervised.py"
#
# GPU support (requires NVIDIA Container Toolkit):
#   docker run --gpus all --rm -v $(pwd)/data:/app/data nads:latest src/train_supervised.py
