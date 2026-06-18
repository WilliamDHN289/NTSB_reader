# NTSB Narrative Intelligence — CPU-only inference UI
# Targets Hugging Face Spaces (Docker SDK), also runs anywhere Docker runs.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    # Cache the MiniLM model inside the writable app dir (HF Spaces runs as uid 1000)
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/huggingface \
    PORT=7860

WORKDIR /app

# System libs needed by some wheels (lightweight)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only torch first (smaller, no CUDA), then the rest.
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1,<3" \
    && pip install -r requirements.txt

# App code + model/data assets
COPY . .

# Make cache dir writable (HF Spaces non-root user)
RUN mkdir -p /app/.cache/huggingface && chmod -R 777 /app/.cache

EXPOSE 7860

# Honor $PORT (HF sets 7860). Single worker keeps cached models/embeddings in one process.
CMD ["sh", "-c", "uvicorn web_app:app --host 0.0.0.0 --port ${PORT:-7860}"]
