# SaladCloud GPU Worker: LongCat-Video-Avatar (24 GB RTX 4090 / 5090 friendly)
# Exposes a dual-stack IPv6/IPv4 FastAPI service on port 8000 for Salad Container Gateway.

FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    LONGCAT_DIR=/workspace/LongCat-Video \
    LONGCAT_MODEL_DIR=/workspace/models/LongCat-Video \
    HF_HOME=/workspace/hf_cache \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    wget \
    curl \
    libgl1 \
    libglib2.0-0 \
    libsndfile1 \
    build-essential \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Clone official LongCat-Video repository
RUN git clone --depth 1 https://github.com/meituan-longcat/LongCat-Video.git ${LONGCAT_DIR}

WORKDIR ${LONGCAT_DIR}

# Install LongCat Python dependencies (keep torch from base image)
# Upstream requirements_avatar.txt lists non-PyPI packages (libsndfile1 apt pkg, tritonserverclient==0.0.6)
RUN if [ -f requirements.txt ]; then pip install --no-cache-dir -r requirements.txt; fi && \
    if [ -f requirements_avatar.txt ]; then \
        grep -viE '^(libsndfile1|tritonserverclient)([=<>!]|$)' requirements_avatar.txt > /tmp/req_avatar_clean.txt && \
        pip install --no-cache-dir -r /tmp/req_avatar_clean.txt; \
    fi

# Install lightweight SaladCloud API worker dependencies
COPY requirements.txt /workspace/worker_requirements.txt
RUN pip install --no-cache-dir -r /workspace/worker_requirements.txt

# Optional build-time weight pre-baking (set --build-arg PREBAKE_MODELS=1 if you have a large registry)
ARG PREBAKE_MODELS=0
ARG HF_MODEL_ID=meituan-longcat/LongCat-Video
RUN if [ "${PREBAKE_MODELS}" = "1" ]; then \
        mkdir -p "${LONGCAT_MODEL_DIR}" && \
        python3 -c "from huggingface_hub import snapshot_download; snapshot_download('${HF_MODEL_ID}', local_dir='${LONGCAT_MODEL_DIR}', local_dir_use_symlinks=False)"; \
    fi

COPY server.py /workspace/server.py

EXPOSE 8000

# Bind to :: (IPv6 + IPv4 dual-stack) as required by SaladCloud Container Gateway
CMD ["uvicorn", "server:app", "--host", "::", "--port", "8000", "--app-dir", "/workspace"]
