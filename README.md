# Semantic Cache (Toy Demo)

⚠️ **Disclaimer:** Feel free to just ignore. I hacked this together for fun in a day to get a sense of semantic caching. My background likely doesn't line up with current LLM focused roles.
---

## Run it

One command from the project root:

```bash
docker compose up --build
```
That spins up:
api on `http://localhost:3000`

redis + postgres as backing stores

optional Prometheus/Grafana exporters (if you enable the monitoring profile)

You’ll know it’s ready once you see:

✅ Warmup complete

Some checks:
`curl -s http://localhost:3000/health | jq`
`curl -s http://localhost:3000/ready | jq`
`curl -s http://localhost:3000/health/openai | jq`
`curl -s http://localhost:3000/api/stats | jq`

Query examples:

### First call → LLM
```
curl -s -X POST http://localhost:3000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What is the capital of France?"}' | jq
```
### Same query again → cache exact
```
curl -s -X POST http://localhost:3000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What is the capital of France?"}' | jq
```
### Force bypass cache
```
curl -s -X POST http://localhost:3000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What is the capital of France?","forceRefresh":true}' | jq
```
### Semantic hit (paraphrase)
```
curl -s -X POST http://localhost:3000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query":"Name France’s capital city"}' | jq
The metadata tells you where the answer came from:
```

```
"source":"llm" = fresh call
"cache_type":"exact" = redis exact hit
"cache_type":"semantic" = vector/embedding hit
```

### Nuke state (optional)
If you want to reset everything:


`docker compose down -v`
That clears postgres + redis volumes so you start fresh next run.