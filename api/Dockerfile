FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SENTENCE_TRANSFORMERS_HOME=/models \
    PYTHONPATH=/app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl && rm -rf /var/lib/apt/lists/*

# Python deps
COPY api/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Pre-download models (optional)
RUN mkdir -p /models && python - <<'PY'
from sentence_transformers import SentenceTransformer, CrossEncoder
SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
print("✅ Models cached")
PY

# App code as a proper package
COPY api/ /app/api

EXPOSE 3000
CMD ["uvicorn","api.app:app","--host","0.0.0.0","--port","3000","--workers","1","--timeout-keep-alive","120"]

