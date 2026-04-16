# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile — face-service
#
# Base image: nvcr.io/nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04
# This provides CUDA 12 + cuDNN which ONNX Runtime GPU requires.
# ─────────────────────────────────────────────────────────────────────────────
FROM nvcr.io/nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

# ── System packages ───────────────────────────────────────────────────────────
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-dev \
    python3-pip \
    python3.11-venv \
    # OpenCV headless system deps
    libglib2.0-0 \
    libgl1 \
    libsm6 \
    libxrender1 \
    libxext6 \
    # Network / RTSP libraries for OpenCV
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libv4l-dev \
    # Misc
    curl \
    git \
 && rm -rf /var/lib/apt/lists/*

# Make python3.11 the default python
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
 && update-alternatives --install /usr/bin/python  python  /usr/bin/python3.11 1 \
 && update-alternatives --install /usr/bin/pip     pip     /usr/bin/pip3      1

# ── Working directory ──────────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ────────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# ── Application code ───────────────────────────────────────────────────────────
COPY . .

# ── Runtime directories (also created in config.py, belt-and-suspenders) ──────
RUN mkdir -p /app/static/unknown /app/models /app/logs

# ── Non-root user for security ─────────────────────────────────────────────────
RUN useradd -m appuser && chown -R appuser /app
USER appuser

# ── Expose API port ─────────────────────────────────────────────────────────────
EXPOSE 8000

# ── Entrypoint ─────────────────────────────────────────────────────────────────
# --workers 1: keep single worker to avoid loading InsightFace models twice
# --loop uvloop: faster async event loop
# --http httptools: faster HTTP parser
CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--loop", "uvloop", \
     "--http", "httptools", \
     "--log-level", "warning"]
