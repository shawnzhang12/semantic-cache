import time
from .cache_exact import r
from .embeddings import warm_embeddings
from .vector_store import init_pg_schema, warm_cross_encoder

def warm_all() -> bool:
    ok = True
    # Redis ping
    try:
        r.ping()
    except Exception:
        ok = False
    # PG schema
    ok = init_pg_schema() and ok
    # Models
    warm_embeddings()
    warm_cross_encoder()
    return ok