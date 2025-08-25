import hashlib, numpy as np
from typing import List
from .settings import OPENAI_API_KEY, EMBEDDING_MODEL, LOCAL_EMBED_DIM
from .metrics import embedding_latency
import requests

# Optional local models
_ST_MODEL = None
try:
    from sentence_transformers import SentenceTransformer
    _HAS_ST = True
except Exception:
    _HAS_ST = False

def _use_local_embeddings() -> bool:
    if not OPENAI_API_KEY:
        return True
    return "/" in EMBEDDING_MODEL or EMBEDDING_MODEL.startswith("sentence-transformers")

def _load_st_model():
    global _ST_MODEL
    if _ST_MODEL is None and _HAS_ST and _use_local_embeddings():
        _ST_MODEL = SentenceTransformer(EMBEDDING_MODEL)
    return _ST_MODEL

def generate_deterministic_embedding(text: str, dimension: int = LOCAL_EMBED_DIM) -> List[float]:
    hash_val = int(hashlib.md5(text.encode()).hexdigest(), 16)
    np.random.seed(hash_val % (2**32 - 1))
    return (np.random.random(dimension) * 2 - 1).tolist()

def get_embedding(text: str) -> List[float]:
    try:
        if _use_local_embeddings():
            if not _HAS_ST:
                return generate_deterministic_embedding(text, LOCAL_EMBED_DIM)
            with embedding_latency.time():
                model = _load_st_model()
                vec = model.encode(text, normalize_embeddings=True)
                return vec.tolist()
        else:
            with embedding_latency.time():
                url = "https://api.openai.com/v1/embeddings"
                headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}
                payload = {"input": text, "model": EMBEDDING_MODEL}
                resp = requests.post(url, headers=headers, json=payload, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                return data["data"][0]["embedding"]
    except Exception:
        return generate_deterministic_embedding(text, LOCAL_EMBED_DIM)

# Expose for startup warmup
def warm_embeddings():
    try:
        m = _load_st_model()
        if m:
            m.encode(["warmup"], normalize_embeddings=True)
    except Exception:
        pass