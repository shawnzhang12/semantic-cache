import os
import math
import time
import secrets
import psycopg
from psycopg.types.json import Jsonb

PGHOST = os.getenv("PGHOST", "localhost")
PGPORT = int(os.getenv("PGPORT", "5432"))
PGDATABASE = os.getenv("PGDATABASE", "semantic_cache")
PGUSER = os.getenv("PGUSER", "semantic")
PGPASSWORD = os.getenv("PGPASSWORD", "semantic")
EMBED_DIM = int(os.getenv("EMBED_DIM", "384"))
ROWS = int(os.getenv("ROWS", "50"))


def det_vec(text: str, d: int):
    """Simple deterministic pseudo-embedding (no external models)"""
    # Hash text into d floats in [-1,1]
    rng = int.from_bytes(secrets.token_bytes(8), "big") ^ hash(text)
    vals = []
    m = (1 << 61) - 1
    a, c = 1103515245, 12345
    x = rng & m
    for _ in range(d):
        x = (a * x + c) & m
        vals.append(((x % 2000000) / 1000000.0) - 1.0)
    return vals


def to_pg_vector(vals):
    return "[" + ",".join(f"{v:.6f}" for v in vals) + "]"


# Two specific dummy prompts for testing cache hit/miss
TEST_PROMPTS = [
    "What is the capital of France?",  # This will be our cache hit prompt
    "What is the weather like today?",  # This will be our cache miss prompt (time-sensitive)
]


def seed_test_prompts(cur):
    """Seed the two specific test prompts"""
    print("Seeding test prompts...")

    # Test prompt 1: Cache hit scenario (evergreen)
    prompt1 = TEST_PROMPTS[0]
    answer1 = {
        "answer": "The capital of France is Paris. It has been the capital since 987 CE and is known for its rich history, culture, and landmarks like the Eiffel Tower.",
        "ts": time.time(),
        "provider": "stub",
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "user_id": "test_user",
    }
    emb1 = to_pg_vector(det_vec(prompt1, EMBED_DIM))

    cur.execute(
        """
        INSERT INTO evergreen_answer (prompt_norm, answer, embedding, model_ver)
        VALUES (%s, %s, %s::vector, %s)
    """,
        (prompt1.lower(), Jsonb(answer1), emb1, "sentence-transformers/all-MiniLM-L6-v2"),
    )

    # Test prompt 2: Cache miss scenario (time-sensitive)
    prompt2 = TEST_PROMPTS[1]
    answer2 = {
        "answer": "I cannot provide current weather information as it changes frequently. Please check a weather service for the most up-to-date conditions.",
        "ts": time.time(),
        "provider": "stub",
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "user_id": "test_user",
    }
    emb2 = to_pg_vector(det_vec(prompt2, EMBED_DIM))

    cur.execute(
        """
        INSERT INTO evergreen_answer (prompt_norm, answer, embedding, model_ver)
        VALUES (%s, %s, %s::vector, %s)
    """,
        (prompt2.lower(), Jsonb(answer2), emb2, "sentence-transformers/all-MiniLM-L6-v2"),
    )

    print(f"✓ Seeded test prompts: '{prompt1}' and '{prompt2}'")


def seed_random_data(cur):
    """Seed additional random data"""
    print("Seeding random data...")

    for i in range(ROWS):
        q = f"dummy question {i}"
        prompt_fp = f"pfp_{i % 5}"
        user_seg = f"userseg_{i % 3}"
        policy = ["EVERGREEN", "TS_1D", "TS_7D"][i % 3]
        cid = f"cid_{i}"
        bm25 = q
        emb = to_pg_vector(det_vec(q, EMBED_DIM))

        cur.execute(
            """
            INSERT INTO cache_semantic (prompt_fp,user_seg,policy_class,lang,cid,bm25,embedding)
            VALUES (%s,%s,%s,'en',%s,%s,%s::vector)
        """,
            (prompt_fp, user_seg, policy, cid, bm25, emb),
        )

    print(f"✓ Seeded {ROWS} random rows")


def connect_with_retries(timeout_sec: int = 90):
    conn_str = (
        f"host={PGHOST} port={PGPORT} dbname={PGDATABASE} user={PGUSER} password={PGPASSWORD}"
    )
    start = time.time()
    attempt = 0
    while True:
        attempt += 1
        try:
            print(f"Connecting to postgres (attempt {attempt})...")
            conn = psycopg.connect(conn_str)
            print("Connected to postgres.")
            return conn
        except Exception as e:
            if time.time() - start > timeout_sec:
                print(f"❌ Could not connect to postgres within {timeout_sec}s: {e}")
                raise
            time.sleep(2)


def main():
    print("Seeding pgvector database...", flush=True)

    try:
        with connect_with_retries() as conn, conn.cursor() as cur:
            # Check existing data
            cur.execute("SELECT COUNT(*) FROM evergreen_answer")
            before_evergreen = cur.fetchone()[0]

            cur.execute("SELECT COUNT(*) FROM cache_semantic")
            before_semantic = cur.fetchone()[0]

            # Seed test prompts first
            seed_test_prompts(cur)

            # Seed random data
            seed_random_data(cur)

            conn.commit()

            # Check final counts
            cur.execute("SELECT COUNT(*) FROM evergreen_answer")
            after_evergreen = cur.fetchone()[0]

            cur.execute("SELECT COUNT(*) FROM cache_semantic")
            after_semantic = cur.fetchone()[0]

            print(
                f"✓ Inserted {after_evergreen - before_evergreen} evergreen answers"
            )
            print(
                f"✓ Inserted {after_semantic - before_semantic} semantic cache entries"
            )
            print("✓ Database seeding completed successfully!")

    except Exception as e:
        print(f"❌ Seeding failed: {e}")
        raise


if __name__ == "__main__":
    main()
