CREATE EXTENSION IF NOT EXISTS vector;

-- Main semantic cache table
DROP TABLE IF EXISTS cache_semantic;
CREATE TABLE cache_semantic (
  id BIGSERIAL PRIMARY KEY,
  prompt_fp TEXT NOT NULL,
  user_seg TEXT NOT NULL,
  policy_class TEXT NOT NULL,      -- 'EVERGREEN' | 'TS_1H' | 'TS_1D' | 'TS_7D' | 'PERSONAL'
  model_ver TEXT NOT NULL DEFAULT 'dev',
  lang TEXT NOT NULL DEFAULT 'en',
  created_ts TIMESTAMPTZ NOT NULL DEFAULT now(),
  expires_ts TIMESTAMPTZ,
  cid TEXT NOT NULL,
  sources_fp TEXT,
  bm25 TEXT NOT NULL,
  embedding vector(384) NOT NULL
);

-- Indexes
CREATE INDEX IF NOT EXISTS cache_semantic_ivf
ON cache_semantic USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

CREATE INDEX IF NOT EXISTS cache_semantic_meta
ON cache_semantic (prompt_fp, policy_class, lang);

-- Table for the API to use
CREATE TABLE IF NOT EXISTS evergreen_answer (
    id BIGSERIAL PRIMARY KEY,
    prompt_norm TEXT NOT NULL,
    answer JSONB NOT NULL,
    embedding VECTOR(384),
    model_ver TEXT DEFAULT 'sentence-transformers/all-MiniLM-L6-v2',
    created_at TIMESTAMPTZ DEFAULT now()
);

-- Create index for vector similarity search
CREATE INDEX IF NOT EXISTS evergreen_answer_embedding_idx 
ON evergreen_answer USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
