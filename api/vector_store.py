# api/vector_store.py
from typing import Optional, Dict, Any, List
import psycopg2
from psycopg2.extras import Json as PGJson

from .settings import (
    PG_CFG, LOCAL_EMBED_DIM, TOP_K,
    CE_ENABLE, CE_MODEL_NAME, CE_ACCEPT,
)
from .intent import distinctive_tokens

# Optional cross-encoder
_CE_MODEL = None
try:
    from sentence_transformers import CrossEncoder
    _HAS_CE = True
except Exception:
    _HAS_CE = False


def _load_ce_model():
    global _CE_MODEL
    if _CE_MODEL is None and _HAS_CE and CE_ENABLE:
        _CE_MODEL = CrossEncoder(CE_MODEL_NAME)
    return _CE_MODEL


def pg_conn():
    return psycopg2.connect(**PG_CFG)


# ───────────────────────── Semantic find ─────────────────────────

def find_semantic_match(
    query_text: str,
    query_embedding: List[float],
    threshold: float = 0.86
) -> Optional[Dict[str, Any]]:
    embedding_str = "[" + ",".join(str(x) for x in query_embedding) + "]"

    try:
        with pg_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, prompt_norm, answer,
                       1 - (embedding <=> %s::vector) AS similarity
                FROM evergreen_answer
                WHERE embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (embedding_str, embedding_str, TOP_K),
            )
            rows = cur.fetchall()
    except Exception:
        return None

    if not rows:
        return None

    cands = [
        dict(id=r[0], prompt_norm=r[1], answer=r[2], similarity=float(r[3]))
        for r in rows
        if float(r[3]) >= threshold
    ]
    if not cands:
        return None

    if CE_ENABLE:
        ce = _load_ce_model()
        if ce is not None:
            pairs = [(query_text, c["prompt_norm"]) for c in cands]
            ce_scores = ce.predict(pairs)
            # Handle numpy array vs list
            ce_scores = ce_scores.tolist() if hasattr(ce_scores, "tolist") else list(ce_scores)
            for c, s in zip(cands, ce_scores):
                c["ce_score"] = float(s)

            cands.sort(key=lambda x: (x.get("ce_score", 0.0), x["similarity"]), reverse=True)
            best = cands[0]

            q_dist = distinctive_tokens(query_text)
            p_dist = distinctive_tokens(best["prompt_norm"])
            overlap = len(q_dist & p_dist)

            embed_ok   = best["similarity"] >= threshold
            ce_score   = float(best.get("ce_score", 0.0))
            ce_ok      = ce_score >= CE_ACCEPT
            strong_ce  = ce_score >= (CE_ACCEPT + 0.07)
            high_embed = best["similarity"] >= max(0.94, threshold + 0.08)

            if embed_ok and ((ce_ok and overlap >= 1) or strong_ce or high_embed):
                return best
            return None

    best = max(cands, key=lambda c: c["similarity"])
    return best if best["similarity"] >= (threshold + 0.03) else None


def store_in_vector_db(
    prompt_norm: str,
    answer_obj: Dict[str, Any],
    embedding: List[float],
) -> Optional[int]:
    """Insert a new evergreen answer and return its row id (for Redis _row_id)."""
    dim = LOCAL_EMBED_DIM
    embedding_str = "[" + ",".join(str(x) for x in embedding) + "]"

    try:
        with pg_conn() as conn, conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS evergreen_answer (
                    id BIGSERIAL PRIMARY KEY,
                    prompt_norm TEXT NOT NULL,
                    answer JSONB NOT NULL,
                    embedding VECTOR({dim}),
                    model_ver TEXT DEFAULT %s,
                    created_at TIMESTAMPTZ DEFAULT now(),
                    hit_count BIGINT DEFAULT 0,
                    last_access_at TIMESTAMPTZ DEFAULT now()
                );
                """,
                (f"model/{dim}",),
            )
            cur.execute(
                """
                INSERT INTO evergreen_answer (prompt_norm, answer, embedding, model_ver)
                VALUES (%s, %s, %s::vector, %s)
                RETURNING id
                """,
                (prompt_norm, PGJson(answer_obj), embedding_str, f"model/{dim}"),
            )
            new_id = cur.fetchone()[0]
            return int(new_id)
    except Exception:
        return None


# ───────────────────────── Usage & retention ─────────────────────────

def bump_usage(row_id: int) -> None:
    """Increment hit_count and touch last_access_at for a row we served."""
    try:
        with pg_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE evergreen_answer
                   SET hit_count = hit_count + 1,
                       last_access_at = now()
                 WHERE id = %s
                """,
                (row_id,),
            )
    except Exception:
        pass


def prune_old_cold(age_days: int = 90, min_hits: int = 3) -> int:
    """Delete rows not accessed recently and with low popularity."""
    try:
        with pg_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                DELETE FROM evergreen_answer
                 WHERE last_access_at < now() - (%s || ' days')::interval
                   AND hit_count < %s
                """,
                (age_days, min_hits),
            )
            return cur.rowcount or 0
    except Exception:
        return 0


def cap_by_popularity(keep_n: int = 200_000) -> int:
    """Keep top-N by hit_count; delete the rest."""
    try:
        with pg_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                WITH ranked AS (
                  SELECT id,
                         row_number() OVER (ORDER BY hit_count DESC, last_access_at DESC) AS rn
                  FROM evergreen_answer
                )
                DELETE FROM evergreen_answer e
                  USING ranked r
                 WHERE e.id = r.id AND r.rn > %s
                """,
                (keep_n,),
            )
            return cur.rowcount or 0
    except Exception:
        return 0


# ───────────────────────── Schema/init helpers ─────────────────────────

def init_pg_schema() -> bool:
    """Ensure table/indexes exist and add columns for retention if missing."""
    try:
        with pg_conn() as conn, conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS evergreen_answer (
                    id BIGSERIAL PRIMARY KEY,
                    prompt_norm TEXT NOT NULL,
                    answer JSONB NOT NULL,
                    embedding VECTOR({LOCAL_EMBED_DIM}),
                    model_ver TEXT DEFAULT %s,
                    created_at TIMESTAMPTZ DEFAULT now()
                );
                """,
                (f"model/{LOCAL_EMBED_DIM}",),
            )
            # Add retention/usage columns if they don't exist
            cur.execute("ALTER TABLE evergreen_answer ADD COLUMN IF NOT EXISTS hit_count BIGINT DEFAULT 0;")
            cur.execute("ALTER TABLE evergreen_answer ADD COLUMN IF NOT EXISTS last_access_at TIMESTAMPTZ DEFAULT now();")

            # Indexes
            cur.execute(
                "CREATE INDEX IF NOT EXISTS evergreen_embedding_ivfflat "
                "ON evergreen_answer USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);"
            )
            cur.execute("CREATE INDEX IF NOT EXISTS evergreen_last_access_idx ON evergreen_answer (last_access_at);")
            cur.execute("CREATE INDEX IF NOT EXISTS evergreen_hit_count_idx ON evergreen_answer (hit_count DESC);")
        return True
    except Exception:
        return False


def warm_cross_encoder():
    try:
        ce = _load_ce_model()
        if ce:
            ce.predict([("warmup", "warmup")])
    except Exception:
        pass