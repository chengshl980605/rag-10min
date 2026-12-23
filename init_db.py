import os
from dotenv import load_dotenv
import psycopg
from config import EMBEDDING_DIM

load_dotenv()
db_url = os.environ["DATABASE_URL"]

DDL_SQL = f"""
-- 1. 启用 pgvector 插件，让 Postgres 支持 vector 类型和余弦距离计算
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. 文档主表：记录上传的文件元信息和处理状态
CREATE TABLE IF NOT EXISTS documents (
    id BIGSERIAL PRIMARY KEY,
    title TEXT NOT NULL,
    source TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 3. 切片表：存储切分后的文本块、768维向量、以及全文检索索引
CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    content TEXT NOT NULL,
    embedding vector({EMBEDDING_DIM}),
    fts tsvector GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 4. 加速混合检索的索引（向量余弦相似度索引 + 全文关键词 GIN 索引）
CREATE UNIQUE INDEX IF NOT EXISTS uq_chunks_document_chunk
    ON chunks(document_id, chunk_index);
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_chunks_fts_gin
    ON chunks USING gin (fts);
"""

with psycopg.connect(db_url) as conn:
    with conn.cursor() as cur:
        cur.execute(DDL_SQL)
        # 验证两张表是否已成功创建
        cur.execute("""
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public'
              AND table_name IN ('documents', 'chunks')
            ORDER BY table_name;
        """)
        tables = [row[0] for row in cur.fetchall()]
    conn.commit()

print("Database initialized! Tables ready:", tables)