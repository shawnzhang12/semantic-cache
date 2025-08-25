# main.py
from fastapi import FastAPI, Body, HTTPException, Request
from fastapi.responses import Response, JSONResponse
from urllib.parse import parse_qs
from pydantic import BaseModel
from prometheus_client import (
    Counter,
    Histogram,
    CollectorRegistry,
    generate_latest,
    CONTENT_TYPE_LATEST,
)
from psycopg2.extras import Json as PGJson

import os
import time
import json
import requests
import redis
import psycopg2
import unicodedata
import numpy as np
import hashlib
import re
import random
from typing import Optional, Dict, Any, List

# ───────────────────────── Configuration ─────────────────────────

READY = False

TOP_K = int(os.getenv("TOP_K", "5"))
CE_ENABLE = os.getenv("CROSSENCODER_ENABLE", "false").lower() == "true"
CE_MODEL_NAME = os.getenv("CROSSENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
CE_ACCEPT = float(os.getenv("CROSSENCODER_ACCEPT", "0.58"))

# Local embeddings (via SentenceTransformers) are optional
_ST_MODEL = None
try:
    from sentence_transformers import SentenceTransformer
    _HAS_ST = True
except Exception:
    _HAS_ST = False

try:
    from sentence_transformers import CrossEncoder
    _HAS_CE = True
except Exception:
    _HAS_CE = False

_CE_MODEL = None

def _load_ce_model():
    global _CE_MODEL
    if _CE_MODEL is None and _HAS_CE and CE_ENABLE:
        _CE_MODEL = CrossEncoder(CE_MODEL_NAME)
    return _CE_MODEL

app = FastAPI(title="Semantic Cache API", version="0.3.0")

# Upstreams
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.75"))
LOCAL_EMBED_DIM = int(os.getenv("LOCAL_EMBED_DIM", "384"))

PG_CFG = dict(
    host=os.getenv("POSTGRES_HOST", "localhost"),
    port=int(os.getenv("POSTGRES_PORT", "5432")),
    dbname=os.getenv("POSTGRES_DB", "semantic_cache"),
    user=os.getenv("POSTGRES_USER", "semantic"),
    password=os.getenv("POSTGRES_PASSWORD", "semantic"),
)

# Connections
r = redis.Redis.from_url(REDIS_URL, decode_responses=True)

def pg_conn():
    return psycopg2.connect(**PG_CFG)

# ───────────────────────── Metrics ─────────────────────────

registry = CollectorRegistry()
requests_total = Counter("cache_requests_total", "Total requests", registry=registry)
hits_total = Counter("cache_hits_total", "Cache hits", ["clazz"], registry=registry)
misses_total = Counter("cache_misses_total", "Cache misses", ["reason"], registry=registry)
latency = Histogram("cache_latency_seconds", "Latency by stage", ["stage"], registry=registry)
semantic_hits = Counter("semantic_hits_total", "Semantic cache hits", registry=registry)
embedding_latency = Histogram("embedding_latency_seconds", "Embedding generation latency", registry=registry)

# ───────────────────────── Schemas ─────────────────────────

class QueryRequest(BaseModel):
    query: str
    forceRefresh: Optional[bool] = False
    user_id: Optional[str] = "default"

class QueryResponse(BaseModel):
    response: str
    metadata: Dict[str, Any]

# ───────────────────────── Health & Metrics ─────────────────────────

@app.get("/metrics")
def metrics():
    return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

@app.get("/health")
def health():
    return {"status": "healthy", "timestamp": time.time()}

@app.get("/ready")
def ready():
    return {"ready": READY}

@app.get("/health/openai")
def health_openai():
    if not OPENAI_API_KEY:
        raise HTTPException(500, "OPENAI_API_KEY missing")
    try:
        resp = requests.get(
            "https://api.openai.com/v1/models",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            timeout=10,
        )
        resp.raise_for_status()
        return {"ok": True}
    except Exception as e:
        raise HTTPException(502, f"OpenAI reachability failed: {e}")

# ───────────────────────── Normalization & Intent ─────────────────────────

_CONTRACTIONS = {
    "what's": "what is",
    "it's": "it is",
    "i'm": "i am",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "can't": "cannot",
    "don't": "do not",
}
_STOPWORDS = {
    "what","is","the","a","an","in","on","at","of","to","for",
    "me","about","please","let","know","do","you","can","could",
    "tell","give","show",
}
GENERIC_INTENT = {
    "capital","define","definition","meaning","explain","describe",
    "who","what","where","when","why","how","latest","today","now"
}

def _tokenize_basic(text: str) -> List[str]:
    t = re.sub(r"[^a-z0-9\s]+", " ", text.lower())
    return [w for w in t.split() if w]

def distinctive_tokens(text: str) -> set:
    toks = _tokenize_basic(text)
    return {w for w in toks if w not in _STOPWORDS and w not in GENERIC_INTENT}

def _expand_contractions(text: str) -> str:
    t = text
    for k, v in _CONTRACTIONS.items():
        t = t.replace(k, v)
    t = re.sub(r"\b(\w+)'s\b", r"\1", t)
    return t

def normalize_unicode(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    return s.replace("\u00A0", " ").replace("\u202F", " ")

def normalize_prompt(p: str) -> str:
    p = normalize_unicode(p)
    return " ".join(p.strip().lower().split())

def canonicalize_for_cache(p: str, clazz: str) -> str:
    t = _expand_contractions(normalize_unicode(p).lower())
    if clazz == "time_sensitive":
        t = re.sub(r"[^a-z0-9\s]", " ", t)
        toks = [w for w in t.split() if w and w not in _STOPWORDS]
        toks.sort()
        return " ".join(toks)
    else:
        t = re.sub(r"\s+", " ", re.sub(r"[^\S\r\n]+", " ", t)).strip()
        return t

def classify_intent(norm: str) -> str:
    time_sensitive_keywords = ["today","now","price","weather","score","breaking","current","latest"]
    return "time_sensitive" if any(x in norm for x in time_sensitive_keywords) else "evergreen"

TS_TTL = int(os.getenv("TTL_TS_SECONDS", str(3600)))           # default 1h
EG_TTL = int(os.getenv("TTL_EVERGREEN_SECONDS", str(7*24*3600)))  # default 7d
def ttl_for_class(clazz: str) -> int:
    return TS_TTL if clazz == "time_sensitive" else EG_TTL

def cache_key(canonical_prompt: str, model_ver: str = "router-v1", clazz: str = "evergreen") -> str:
    h = hashlib.sha1(canonical_prompt.encode("utf-8")).hexdigest()[:20]
    return f"cache:{model_ver}:{clazz}:{h}"

async def parse_flex_request(request: Request) -> Dict[str, Any]:
    body = await request.body()
    tried = []
    for enc in ("utf-8", "utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            data = json.loads(body.decode(enc))
            break
        except UnicodeDecodeError:
            tried.append(f"decode:{enc}")
        except json.JSONDecodeError:
            tried.append(f"json:{enc}")
    else:
        try:
            qs = parse_qs(body.decode("ascii", errors="ignore"))
            data = {k: v[0] for k, v in qs.items()}
            if "query" not in data:
                raise ValueError("no query in form body")
        except Exception:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid request body; expected JSON or form. Tried: {', '.join(tried)}",
            )

    q = data.get("query")
    if not isinstance(q, str) or not q.strip():
        raise HTTPException(status_code=422, detail="Field 'query' must be a non-empty string")

    force = data.get("forceRefresh", False)
    if isinstance(force, str):
        force = force.strip().lower() in ("1", "true", "yes", "y")

    q = normalize_unicode(q)
    return {"query": q, "forceRefresh": bool(force), "user_id": data.get("user_id", "default")}

# ───────────────────────── Embeddings ─────────────────────────

def _use_local_embeddings() -> bool:
    if not OPENAI_API_KEY:
        return True
    return "/" in EMBEDDING_MODEL or EMBEDDING_MODEL.startswith("sentence-transformers")

def _load_st_model():
    global _ST_MODEL
    if _ST_MODEL is None and _HAS_ST and _use_local_embeddings():
        _ST_MODEL = SentenceTransformer(EMBEDDING_MODEL)
    return _ST_MODEL

def generate_deterministic_embedding(text: str, dimension: int = 384) -> List[float]:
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
    except Exception as e:
        print(f"Embedding error: {e}")
        return generate_deterministic_embedding(text, LOCAL_EMBED_DIM)

# ───────────────────────── Startup Warmup ─────────────────────────

@app.on_event("startup")
def _startup_warm():
    global READY
    t0 = time.time()
    # Redis ping
    try:
        r.ping()
    except Exception as e:
        print(f"Startup: Redis not ready: {e}")

    # Ensure pgvector extension/table
    try:
        conn = pg_conn(); cur = conn.cursor()
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS evergreen_answer (
                id BIGSERIAL PRIMARY KEY,
                prompt_norm TEXT NOT NULL,
                answer JSONB NOT NULL,
                embedding VECTOR({LOCAL_EMBED_DIM}),
                model_ver TEXT DEFAULT %s,
                created_at TIMESTAMPTZ DEFAULT now()
            );
        """, (EMBEDDING_MODEL,))
        cur.execute(
            "CREATE INDEX IF NOT EXISTS evergreen_embedding_ivfflat "
            "ON evergreen_answer USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);"
        )
        conn.commit(); cur.close(); conn.close()
    except Exception as e:
        print(f"Startup: PG/ivfflat init issue: {e}")

    # Warm SentenceTransformer
    try:
        m = _load_st_model()
        if m:
            m.encode(["warmup"], normalize_embeddings=True)
    except Exception as e:
        print(f"Startup: ST warmup failed: {e}")

    # Warm CE
    try:
        if CE_ENABLE:
            ce = _load_ce_model()
            if ce:
                ce.predict([("warmup","warmup")])
    except Exception as e:
        print(f"Startup: CE warmup failed: {e}")

    READY = True
    print(f"✅ Warmup complete in {round(time.time()-t0,2)}s")

# ───────────────────────── Vector DB Ops ─────────────────────────

def find_semantic_match(query_text: str,
                        query_embedding: List[float],
                        threshold: float = 0.86) -> Optional[Dict[str, Any]]:
    try:
        conn = pg_conn(); cur = conn.cursor()
        embedding_str = "[" + ",".join(str(x) for x in query_embedding) + "]"
        cur.execute(
            """
            SELECT id, prompt_norm, answer,
                   1 - (embedding <=> %s::vector) as similarity
            FROM evergreen_answer
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (embedding_str, embedding_str, TOP_K),
        )
        rows = cur.fetchall()
        cur.close(); conn.close()
    except Exception as e:
        print(f"Semantic search error: {e}")
        return None

    if not rows:
        return None

    cands = [
        dict(id=r[0], prompt_norm=r[1], answer=r[2], similarity=float(r[3]))
        for r in rows if float(r[3]) >= threshold
    ]
    if not cands:
        return None

    if CE_ENABLE:
        ce = _load_ce_model()
        if ce is not None:
            pairs = [(query_text, c["prompt_norm"]) for c in cands]
            ce_scores = ce.predict(pairs).tolist()
            for c, s in zip(cands, ce_scores):
                c["ce_score"] = float(s)
            cands.sort(key=lambda x: (x["ce_score"], x["similarity"]), reverse=True)
            best = cands[0]

            q_dist = distinctive_tokens(query_text)
            p_dist = distinctive_tokens(best["prompt_norm"])
            overlap = len(q_dist & p_dist)

            embed_ok  = best["similarity"] >= threshold
            ce_score  = float(best.get("ce_score", 0.0))
            ce_ok     = ce_score >= CE_ACCEPT
            strong_ce = ce_score >= (CE_ACCEPT + 0.07)
            high_embed = best["similarity"] >= max(0.94, threshold + 0.08)

            if embed_ok and ((ce_ok and overlap >= 1) or strong_ce or high_embed):
                return best
            return None

    best = max(cands, key=lambda c: c["similarity"])
    return best if best["similarity"] >= (threshold + 0.03) else None

def store_in_vector_db(prompt_norm: str, answer_obj: Dict[str, Any], embedding: List[float]):
    try:
        conn = pg_conn(); cur = conn.cursor()
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        dim = LOCAL_EMBED_DIM
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS evergreen_answer (
                id BIGSERIAL PRIMARY KEY,
                prompt_norm TEXT NOT NULL,
                answer JSONB NOT NULL,
                embedding VECTOR({dim}),
                model_ver TEXT DEFAULT %s,
                created_at TIMESTAMPTZ DEFAULT now()
            );
        """, (EMBEDDING_MODEL,))
        embedding_str = "[" + ",".join(str(x) for x in embedding) + "]"
        cur.execute(
            """
            INSERT INTO evergreen_answer (prompt_norm, answer, embedding, model_ver)
            VALUES (%s, %s, %s::vector, %s)
            """,
            (prompt_norm, PGJson(answer_obj), embedding_str, EMBEDDING_MODEL),
        )
        conn.commit(); cur.close(); conn.close()
    except Exception as e:
        print(f"Vector DB storage error: {e}")

# ───────────────────────── OpenAI Call ─────────────────────────

def call_openai(prompt: str) -> str:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set in the api container")

    org = os.getenv("OPENAI_ORG_ID")
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }
    if org:
        headers["OpenAI-Organization"] = org

    is_responses = OPENAI_MODEL.startswith("gpt-5")
    url = "https://api.openai.com/v1/responses" if is_responses else "https://api.openai.com/v1/chat/completions"
    payload = (
        {
            "model": OPENAI_MODEL,
            "input": prompt,
        }
        if is_responses
        else {
            "model": OPENAI_MODEL,
            "messages": [{"role": "user", "content": prompt}],
        }
    )

    max_retries = int(os.getenv("OPENAI_MAX_RETRIES", "6"))
    base = float(os.getenv("OPENAI_BACKOFF_BASE", "0.5"))
    max_sleep = float(os.getenv("OPENAI_BACKOFF_MAX", "8.0"))

    for attempt in range(max_retries):
        try:
            print(f"DEBUG: Attempt {attempt + 1}/{max_retries}")
            print("DEBUG OpenAI payload:", payload)
            print("DEBUG OpenAI headers:", {k: (v if k != "Authorization" else v[:20] + "...") for k, v in headers.items()})

            resp = requests.post(url, headers=headers, json=payload, timeout=45)
            print("DEBUG OpenAI resp:", resp.status_code, resp.text[:300])

            if resp.status_code == 429:
                ra = resp.headers.get("retry-after")
                sleep = float(ra) if ra else (base * (2 ** attempt))
                sleep = min(max_sleep, sleep)
                print(f"DEBUG: Rate limited, sleeping {sleep}s")
                time.sleep(sleep)
                continue

            resp.raise_for_status()
            data = resp.json()

            if is_responses:
                out = data.get("output_text")
                if not out:
                    parts = []
                    for item in data.get("output", []):
                        for c in item.get("content", []):
                            if c.get("type") == "output_text":
                                parts.append(c.get("text", ""))
                    out = "".join(parts).strip()
                if not out:
                    raise RuntimeError(f"Unexpected Responses payload shape: {data.keys()}")
                return out
            else:
                return data["choices"][0]["message"]["content"]

        except requests.RequestException as e:
            if attempt < max_retries - 1:
                sleep = min(max_sleep, base * (2 ** attempt))
                print(f"DEBUG: Request error, retrying in {sleep}s: {e}")
                time.sleep(sleep)
                continue
            raise RuntimeError(
                f"OpenAI request failed: {getattr(e.response, 'status_code', '?')} "
                f"{getattr(e.response, 'text', str(e))}"
            )
        except Exception as e:
            if attempt < max_retries - 1:
                sleep = min(max_sleep, base * (2 ** attempt))
                print(f"DEBUG: Unexpected error, retrying in {sleep}s: {e}")
                time.sleep(sleep)
                continue
            raise

# ───────────────────────── API ─────────────────────────

@app.post("/api/query", response_model=QueryResponse)
async def query_route(request: Request):
    data = await parse_flex_request(request)
    payload = QueryRequest(**data)
    return handle_query(payload)

def handle_query(payload: QueryRequest) -> QueryResponse:
    user_query = payload.query
    force_refresh = payload.forceRefresh
    user_id = payload.user_id

    start_time = time.time(); requests_total.inc()

    # Normalize & classify
    norm_prompt = normalize_prompt(user_query)
    intent_class = classify_intent(norm_prompt)

    # Canonical key
    canonical = canonicalize_for_cache(user_query, intent_class)
    redis_key = cache_key(canonical, clazz=intent_class)

    # Evergreen: semantic path first (unless force)
    if intent_class == "evergreen" and not force_refresh:
        with latency.labels("embedding_gen").time():
            query_embedding = get_embedding(user_query)
        with latency.labels("semantic_search").time():
            sm = find_semantic_match(user_query, query_embedding, SIMILARITY_THRESHOLD)
        if sm:
            semantic_hits.inc()
            try:
                r.setex(redis_key, ttl_for_class(intent_class), json.dumps(sm["answer"]))
            except Exception as e:
                print(f"Write-through Redis failed: {e}")
            return QueryResponse(
                response=sm["answer"]["answer"],
                metadata={
                    "source": "cache",
                    "cache_type": "semantic",
                    "similarity": round(sm["similarity"], 3),
                    "intent_class": intent_class,
                    "original_prompt": sm["prompt_norm"],
                    "response_time_ms": round((time.time() - start_time) * 1000, 2),
                },
            )

    # Exact Redis for both classes (skipped when force)
    if not force_refresh:
        with latency.labels("redis_get").time():
            cached = r.get(redis_key)
        if cached:
            hits_total.labels(intent_class).inc()
            co = json.loads(cached)
            return QueryResponse(
                response=co["answer"],
                metadata={
                    "source": "cache",
                    "cache_type": "exact",
                    "intent_class": intent_class,
                    "similarity": 1.0,            # exact canonical hit
                    "original_prompt": canonical,  # or norm_prompt
                    "response_time_ms": round((time.time() - start_time) * 1000, 2),
                },
            )

    # Generate embedding once (for downstream store/semantic)
    with latency.labels("embedding_gen").time():
        query_embedding = get_embedding(user_query)

    print(
        f"DEBUG: Query='{user_query}' -> Intent='{intent_class}' "
        f"-> Canonical='{canonical}' -> Embedding dim={len(query_embedding)}"
    )

    # Evergreen: one more semantic attempt post exact-miss (not on force)
    if intent_class == "evergreen" and not force_refresh:
        with latency.labels("semantic_search").time():
            semantic_match = find_semantic_match(user_query, query_embedding, SIMILARITY_THRESHOLD)
            if semantic_match:
                semantic_hits.inc()
                try:
                    r.setex(redis_key, ttl_for_class(intent_class), json.dumps(semantic_match["answer"]))
                except Exception as e:
                    print(f"Write-through Redis failed: {e}")
                return QueryResponse(
                    response=semantic_match["answer"]["answer"],
                    metadata={
                        "source": "cache",
                        "cache_type": "semantic",
                        "intent_class": intent_class,
                        "similarity": round(semantic_match["similarity"], 3),
                        "original_prompt": semantic_match["prompt_norm"],
                        "response_time_ms": round((time.time() - start_time) * 1000, 2),
                    },
                )

    # Miss → LLM
    misses_total.labels("no_hit").inc()
    try:
        with latency.labels("llm_call").time():
            fresh_answer = call_openai(user_query)
    except Exception as e:
        # Do NOT cache failures; surface them
        raise HTTPException(status_code=502, detail=f"OpenAI call failed: {e}")

    answer_obj = {
        "answer": fresh_answer,
        "ts": time.time(),
        "provider": "openai",
        "model": OPENAI_MODEL,
        "user_id": user_id,
    }

    # Exact cache write-through
    with latency.labels("redis_set").time():
        r.setex(redis_key, ttl_for_class(intent_class), json.dumps(answer_obj))

    # Persist evergreen to vector DB
    if intent_class == "evergreen":
        with latency.labels("vector_store").time():
            store_in_vector_db(norm_prompt, answer_obj, query_embedding)

    return QueryResponse(
        response=fresh_answer,
        metadata={
            "source": "llm",
            "cache_type": "none",
            "intent_class": intent_class,
            "response_time_ms": round((time.time() - start_time) * 1000, 2),
        },
    )

# ───────────────────────── Stats ─────────────────────────

@app.get("/api/stats")
def get_stats():
    try:
        redis_info = r.info()
        conn = pg_conn(); cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM evergreen_answer")
        vector_count = cur.fetchone()[0]
        cur.close(); conn.close()
        return {
            "redis": {
                "connected_clients": redis_info.get("connected_clients", 0),
                "used_memory_human": redis_info.get("used_memory_human", "0B"),
                "total_commands_processed": redis_info.get("total_commands_processed", 0),
            },
            "vector_database": {"total_vectors": vector_count},
            "cache_settings": {
                "similarity_threshold": SIMILARITY_THRESHOLD,
                "embedding_model": EMBEDDING_MODEL,
                "llm_model": OPENAI_MODEL,
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")

# ───────────────────────── Entrypoint ─────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=3000, timeout_keep_alive=120)