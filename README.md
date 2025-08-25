## 1) High-level design & approach

**Two-tier cache** optimized for LLM QA workloads:

**1. Exact cache (Redis)**

- Key = canonicalized prompt + intent class (`evergreen` vs `time_sensitive`)

- TTL by intent (e.g., 7d vs 1h)

- Eviction: Redis configured to `allkeys-lfu` for hot-key retention

- Use cases: exact repeats, retries, burst traffic, “same user same query”

**2. Semantic store (Postgres + pgvector)**

- Evergreen answers persisted with an embedding vector

- Query flow: embed → ANN search (IVFFlat cosine) → optional re-rank with CrossEncoder → thresholded match → answer

- If no suitable match → call LLM → write-through to Redis, persist to pgvector (evergreen only)

**Intent classification**
Very light heuristic split:

- `time_sensitive` if prompt contains words like `today/now/latest/price/weather/score`

- Otherwise `evergreen`
 This determines TTL and whether to attempt semantic recall.

**Why Redis and pgvector?**

- Redis excels at very-fast exact lookups and TTL eviction.

- pgvector gives persistence + ANN recall for “same meaning, different wording”.
- Mainly, wanted to give both a try &rarr; just postgres + pyvector probably sufficient

**Why keep exact caching at all?**
Exact repeats could be common (retries, back button, identical product prompts). Keeping an exact tier prevents unnecessary vector search & model calls and improves tail latency.

---

## 2) Technical considerations (what & why)

- **Embedding model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
Small, fast, multilingual, good semantic recall for a take-home. Can be swapped for OpenAI embeddings via env.

- **CrossEncoder (optional):** `cross-encoder/ms-marco-MiniLM-L-6-v2`
Re-ranks top-K for precision at the cost of a tiny bit of latency. Toggle via env. Interesting for future tests.

- **Normalization & canonicalization:**
  - Normalize Unicode, lowercase, trim.
  - Expand basic contractions.
  - For `time_sensitive`, we strip punctuation and sort remaining tokens to avoid accidental exact cache key collisions due to word order.

- **Thresholding:**
  - Primary filter by cosine similarity.
  - If CE enabled, require CE ≥ accept threshold OR very high cosine.
  - Tunable via env (`SIMILARITY_THRESHOLD`, `CROSSENCODER_ACCEPT`).

- **Eviction/retention:**
  - Redis: LFU policy with 512MB example cap (see docker-compose.yml).
  - Postgres: We store `hit_count` & `last_access_at`. Helpers are provided to:
    - prune “old & cold” (`prune_old_cold(days, min_hits)`)
    - cap by popularity (`cap_by_popularity(keep_n)`)

- **Observability:**
  Prometheus counters/histograms:
  - `cache_requests_total`, `cache_hits_total{clazz}`, `cache_misses_total{reason}`
  - `cache_latency_seconds{stage}` buckets
  - `embedding_latency_seconds`
  Grafana panels for hit rate, misses/sec, LLM calls/sec, and P95 per stage.

**Time-sensitive (TTL) responses**
Right now we stub “live data” (e.g., weather/stock) and still exercise the cache classification. 
Future: add tools/providers and cache short-lived results with class-based TTL.


## 3) Small toy dataset strategy

To keep the repo lean, we don’t bundle large datasets. For demos:

- Use the curated list of ~10–30 example queries (see k6 script below).

- Later on, can import a slice of QQP (Quora's Question Pairs) dataset locally to produce more paraphrases and finetune thresholds. Dataset curation from different sources will be very beneficial, but I'll say out of scope for now.

- For cold/warm demos, truncate the semantic table and flush Redis (see below).

## 4) Set up & run
### 4.1 Dependencies
- Docker & Docker Compose
- (optional) k6 for load testing

### 4.2 Environment
Create a `.env` file at repo root (values shown are current defaults):
```dotenv
# LLM
OPENAI_API_KEY=sk-REPLACE
OPENAI_MODEL=gpt-5-mini

# Embeddings
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
LOCAL_EMBED_DIM=384

# Cache logic
TOP_K=5
SIMILARITY_THRESHOLD=0.86
CROSSENCODER_ENABLE=true
CROSSENCODER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
CROSSENCODER_ACCEPT=0.68

# TTLs (shorten for demos)
TTL_EVERGREEN_SECONDS=600
TTL_TS_SECONDS=120

# Upstreams (internal DNS names via docker network)
REDIS_URL=redis://redis:6379
POSTGRES_HOST=postgres
POSTGRES_PORT=5432
POSTGRES_DB=semantic_cache
POSTGRES_USER=semantic
POSTGRES_PASSWORD=semantic
```

### 1.3 Start services
```bash
# SINGLE COMMAND: build & run core
docker compose up -d postgres redis api

# (optional) start monitoring stack
docker compose --profile monitoring up -d

# health/mets
curl -s localhost:3000/ready
curl -s localhost:3000/metrics | head
```

**Cold start** (no warm cache):
```bash
# exact cache
docker compose exec redis redis-cli FLUSHALL

# semantic store
docker compose exec postgres \
  psql -U semantic -d semantic_cache \
  -c "TRUNCATE TABLE evergreen_answer;"
```

## 5) Quick API tour (curl)
### 5.1 Health/metrics
```bash
curl -s localhost:3000/ready
curl -s localhost:3000/health
curl -s localhost:3000/metrics | head
```

### 5.2 Exact repeat (should become a hit on a second run)
```bash
curl -s localhost:3000/api/query -H "content-type: application/json" \
  -d '{"query":"What is 2+2?"}' | jq
# run again → expect cache hit in metadata  
```

### 5.3 Paraphrase (semantic hit after first seed answer)
```bash
curl -s localhost:3000/api/query -H "content-type: application/json" \
  -d '{"query":"What is the capital of France?"}'

curl -s localhost:3000/api/query -H "content-type: application/json" \
  -d '{"query":"Name France'\''s capital."}'
```

### 5.4 Force refresh (counted as miss → LLM)
```bash
curl -s localhost:3000/api/query -H "content-type: application/json" \
  -d '{"query":"What is the capital of France?","forceRefresh":true}'
```

### 5.5 Time-sensitive stub
```bash
curl -s localhost:3000/api/query -H "content-type: application/json" \
  -d '{"query":"What is the weather like today in New York?"}'
```

### 6) Load testing with k6

```bash
docker run --rm -i --network host grafana/k6 run - < load/k6-semantic.js
```

## 7) Monitoring
### Prometheus
- UI: http://localhost:9090
- Scrapes:
  - API: `api:3000/metrics`
  - Redis exporter: `redis_exporter:9121`
  - Postgres exporter: `postgres_exporter:9187`
  - Node exporter: `node_exporter:9100`
  - cAdvisor: `cadvisor:8080`
- Example queries:
  - `sum(rate(cache_requests_total[1m]))`
  - `sum(rate(cache_hits_total[1m]))`
  - `sum(rate(cache_misses_total[1m]))`
  - `sum(rate(cache_latency_seconds_bucket[1m])) by (le,stage)`

![Prometheus ScreenShot](images/prometheus.png "Prometheus Display")


### Grafana
- UI: http://localhost:3001 (user: `admin`, pass: `admin`)
- Datasource: Prometheus pre-provisioned at `http://prometheus:9090`
- Create a new dashboard and add panels with the PromQL above.
(Alternatively, import a JSON dashboard via **Dashboards → Import.**)

![Grafana ScreenShot](images/grafana.png "Grafana Display")
*Here we see that the cache hit starts around 20%, and then progresses to 100% on our toy dataset.*

## (Maybe) Scaling & Future Work

- **Serve more requests**
  - Run with multiple workers (Gunicorn + Uvicorn). Rule of thumb: `min(8, cores*2)` workers.
  - Keep reload/dev flags off in prod.

- **Hit-rate & latency**
  - **Exact cache** in Redis with `allkeys-lfu`; short TTL for time-sensitive (e.g., 2–10m), longer for evergreen (e.g., 7d).
  - **Semantic cache** in Postgres/pgvector; keep `TOP_K=5–8` and an IVF index (lists≈100–200).

- **Avoid stampedes**
  - Use a tiny Redis lock around LLM misses so overlapping identical/near-identical requests coalesce.

- **Degrade gracefully under load**
  - Turn **cross-encoder** off by default for throughput; enable when quality matters.
  - Skip/slow vector DB writes when QPS is high; rely on Redis exact hits to absorb bursts.

- **pgvector hygiene**
  - Maintain IVF index, run `ANALYZE`, and prune cold entries (age + low hits). Keep a “cap top-N by popularity” sweep.

- **What to watch in Grafana**
  - Cache hit-rate (overall & by class), p95 end-to-end latency, LLM calls/min, Redis memory/evictions, Postgres query time.

- **Load-test narrative**
  - Cold start (misses, some LLM calls) → warm (hits dominate, latency drops). Use the small paraphrase suite to show this curve.

- **Might come back to**
  - Plug-in live **tools** for weather/stocks/crypto/sports (time-sensitive path).
  - Background warmers & prefetch on popular intents.
  - Per-tenant/user namespaces in keys; basic quotas.
  - pgBouncer + HPA for the API; external managed vector store if rows explode.
  - Better offline eval set (QQP/PAQ-like) to tune thresholds and CE usage.