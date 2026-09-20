# CPU-only image: FastEmbed runs on ONNX Runtime, no PyTorch / CUDA.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FASTEMBED_CACHE=/opt/models

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src ./src
COPY scripts ./scripts
COPY eval ./eval
COPY tests ./tests
COPY pytest.ini .env.example ./

# Bake the embedding models into the image (the only build-time download), so the running
# container never needs network access. HF_HUB_OFFLINE then forbids any hub lookups at runtime.
RUN python -c "from src.ingestion import embeddings; embeddings.warmup(); print('embedding models cached')"     && chmod -R a+rX "$FASTEMBED_CACHE"
ENV HF_HUB_OFFLINE=1

RUN useradd --create-home --uid 10001 copilot && mkdir -p /app/data /app/storage && chown -R copilot /app
USER copilot

EXPOSE 8000
# Generate the synthetic pack on first start if the mounted data volume is empty, then serve.
CMD ["sh", "-c", "[ -f data/intranet/manifest.json ] || python scripts/generate_data.py; exec uvicorn src.main:app --host 0.0.0.0 --port 8000"]
