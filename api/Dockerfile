# api/Dockerfile
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SENTENCE_TRANSFORMERS_HOME=/models

# System deps (BLAS helps torch)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl && rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Create model cache dir and PRE-DOWNLOAD models (no runtime download)
RUN mkdir -p /models && python - <<'PY'
from sentence_transformers import SentenceTransformer, CrossEncoder
SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
print("✅ Models cached")
PY

# App
COPY . .
EXPOSE 3000
CMD ["python","-m","uvicorn","main:app","--host","0.0.0.0","--port","3000","--timeout-keep-alive","120"]