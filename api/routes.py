# api/routes.py
import json
import time
import requests
from typing import Dict, Any
from urllib.parse import parse_qs

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from .models import QueryRequest, QueryResponse
from .metrics import (
    registry, requests_total, hits_total, misses_total, latency, semantic_hits
)
from .settings import SIMILARITY_THRESHOLD, OPENAI_API_KEY, OPENAI_MODEL
from .intent import (
    normalize_prompt, canonicalize_for_cache, classify_intent,
    cache_key, normalize_unicode
)
from .embeddings import get_embedding
from .cache_exact import exact_get, exact_set, ttl_for_class
from .vector_store import find_semantic_match, store_in_vector_db, bump_usage

router = APIRouter()
READY = False


@router.get("/metrics")
def metrics_endpoint():
    return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)


@router.get("/health")
def health():
    return {"status": "healthy", "timestamp": time.time()}


@router.get("/ready")
def ready():
    return {"ready": READY}


@router.get("/health/openai")
def health_openai():
    if not OPENAI_API_KEY:
        return {"ok": False, "error": "OPENAI_API_KEY missing"}
    try:
        resp = requests.get(
            "https://api.openai.com/v1/models",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            timeout=10,
        )
        resp.raise_for_status()
        return {"ok": True}
    except Exception as e:
        return {"ok": False, "error": str(e)}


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


@router.post("/api/query", response_model=QueryResponse)
async def query_route(request: Request):
    data = await parse_flex_request(request)
    payload = QueryRequest(**data)
    return handle_query(payload)


def handle_query(payload: QueryRequest) -> QueryResponse:
    user_query = payload.query
    force_refresh = payload.forceRefresh
    user_id = payload.user_id

    start_time = time.time()
    requests_total.inc()

    # Normalize & classify
    norm_prompt = normalize_prompt(user_query)
    intent_class = classify_intent(norm_prompt)

    # Canonical key
    canonical = canonicalize_for_cache(user_query, intent_class)
    redis_key = cache_key(canonical, clazz=intent_class)

    # 2) Exact cache first (both classes), skip if force
    if not force_refresh:
        with latency.labels("redis_get").time():
            cached = exact_get(redis_key)
        if cached:
            hits_total.labels(intent_class).inc()
            co = json.loads(cached)
            return QueryResponse(
                response=co["answer"],
                metadata={
                    "source": "cache",
                    "cache_type": "exact",
                    "intent_class": intent_class,
                    "similarity": 1.0,
                    "original_prompt": canonical,
                    "response_time_ms": round((time.time() - start_time) * 1000, 2),
                },
            )

    # 3) Only now pay the embedding cost (for evergreen semantic)
    if intent_class == "evergreen" and not force_refresh:
        with latency.labels("embedding_gen").time():
            query_embedding = get_embedding(user_query)
        with latency.labels("semantic_search").time():
            sm = find_semantic_match(user_query, query_embedding, SIMILARITY_THRESHOLD)
        if sm:
            semantic_hits.inc(); hits_total.labels(intent_class).inc()
            try: exact_set(redis_key, sm["answer"], intent_class)
            except: pass
            try: bump_usage(sm["id"])
            except: pass
            return QueryResponse(
                response=sm["answer"]["answer"],
                metadata={
                    "source": "cache",
                    "cache_type": "semantic",
                    "similarity": round(sm["similarity"], 3),
                    "intent_class": intent_class,
                    "original_prompt": sm["prompt_norm"],
                    "ttl_seconds": ttl_for_class(intent_class),
                    "response_time_ms": round((time.time() - start_time) * 1000, 2),
                },
            )

    # 4) If we didn’t set query_embedding yet (non-evergreen), avoid NameError:
    if 'query_embedding' not in locals():
        with latency.labels("embedding_gen").time():
            query_embedding = get_embedding(user_query)


    # Evergreen: second semantic attempt after exact miss (unless forced refresh)
    if intent_class == "evergreen" and not force_refresh:
        with latency.labels("semantic_search").time():
            semantic_match = find_semantic_match(user_query, query_embedding, SIMILARITY_THRESHOLD)
        if semantic_match:
            semantic_hits.inc()
            hits_total.labels(intent_class).inc()
            try:
                cache_obj = {**semantic_match["answer"], "_row_id": semantic_match["id"]}
                exact_set(redis_key, cache_obj, intent_class)
            except Exception:
                pass
            try:
                bump_usage(semantic_match["id"])
            except Exception:
                pass
            return QueryResponse(
                response=semantic_match["answer"]["answer"],
                metadata={
                    "source": "cache",
                    "cache_type": "semantic",
                    "intent_class": intent_class,
                    "similarity": round(semantic_match["similarity"], 3),
                    "original_prompt": semantic_match["prompt_norm"],
                    "ttl_seconds": ttl_for_class(intent_class),
                    "response_time_ms": round((time.time() - start_time) * 1000, 2),
                },
            )
        else:
            misses_total.labels("semantic_miss").inc()

    # Miss → LLM
    from .llm import call_openai
    misses_total.labels("no_hit").inc()
    try:
        with latency.labels("llm_call").time():
            fresh_answer = call_openai(user_query)
    except Exception as e:
        # Do NOT cache failures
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
        exact_set(redis_key, answer_obj, intent_class)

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


# Allow startup toggling from app factory
def set_ready(flag: bool):
    global READY
    READY = flag