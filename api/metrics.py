from prometheus_client import Counter, Histogram, CollectorRegistry

registry = CollectorRegistry()

# Request accounting
requests_total = Counter("cache_requests_total", "Total requests", registry=registry)
hits_total = Counter("cache_hits_total", "Cache hits", ["clazz"], registry=registry)
misses_total = Counter("cache_misses_total", "Cache misses", ["reason"], registry=registry)

# Latency
latency = Histogram("cache_latency_seconds", "Latency by stage", ["stage"], registry=registry)
embedding_latency = Histogram("embedding_latency_seconds", "Embedding generation latency", registry=registry)

# Specialized
semantic_hits = Counter("semantic_hits_total", "Semantic cache hits", registry=registry)