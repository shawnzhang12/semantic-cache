import os

# Intent / thresholds
TOP_K = int(os.getenv("TOP_K", "5"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.75"))

# Cross-encoder
CE_ENABLE = os.getenv("CROSSENCODER_ENABLE", "false").lower() == "true"
CE_MODEL_NAME = os.getenv("CROSSENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
CE_ACCEPT = float(os.getenv("CROSSENCODER_ACCEPT", "0.58"))

# Models & providers
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LOCAL_EMBED_DIM = int(os.getenv("LOCAL_EMBED_DIM", "384"))

# TTLs
TS_TTL = int(os.getenv("TTL_TS_SECONDS", str(3600)))                # 1h default
EG_TTL = int(os.getenv("TTL_EVERGREEN_SECONDS", str(7 * 24 * 3600)))# 7d default

# Upstreams
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

PG_CFG = dict(
    host=os.getenv("POSTGRES_HOST", "localhost"),
    port=int(os.getenv("POSTGRES_PORT", "5432")),
    dbname=os.getenv("POSTGRES_DB", "semantic_cache"),
    user=os.getenv("POSTGRES_USER", "semantic"),
    password=os.getenv("POSTGRES_PASSWORD", "semantic"),
)

# OpenAI retry/backoff
OPENAI_MAX_RETRIES = int(os.getenv("OPENAI_MAX_RETRIES", "6"))
OPENAI_BACKOFF_BASE = float(os.getenv("OPENAI_BACKOFF_BASE", "0.5"))
OPENAI_BACKOFF_MAX = float(os.getenv("OPENAI_BACKOFF_MAX", "8.0"))