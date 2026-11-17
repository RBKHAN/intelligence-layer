# Render free: FastAPI + static UI. Neo4j Aura + Pinecone external.
# Uses fastembed (ONNX) — PyTorch will not fit in 512MB.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VECTOR_BACKEND=pinecone \
    EMBEDDING_BACKEND=fastembed \
    EMBEDDING_MODEL=all-MiniLM-L6-v2 \
    HF_HOME=/tmp/hf \
    FASTEMBED_CACHE_PATH=/tmp/fastembed

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-render.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements-render.txt

COPY app ./app
COPY core ./core
COPY packs ./packs

ENV PORT=10000
EXPOSE 10000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
