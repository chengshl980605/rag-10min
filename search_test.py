import os
from dotenv import load_dotenv
import psycopg
from config import EMBEDDING_MODEL, EMBEDDING_DIM
from llm_client import embed_text

load_dotenv()
db_url = os.environ["DATABASE_URL"]


def embed_query(
    text: str,
    dim: int = EMBEDDING_DIM
) -> list[float]:
    """把用户查询转成 768 维向量，维度必须与 chunks.embedding 一致。"""
    return embed_text(
        text,
        output_dimensionality=dim
    )


def vector_search(query: str, top_k: int = 3):
    """用 pgvector 余弦距离 (<=>) 找语义最接近的切片；距离越小越相似。"""
    q_vec = embed_query(query)
    sql = """
        SELECT c.id, c.document_id, c.chunk_index,
            c.embedding <=> %s::vector AS cosine_distance,
            c.content
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        WHERE d.status = 'ready'
        ORDER BY c.embedding <=> %s::vector
        LIMIT %s;
    """
    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (str(q_vec), str(q_vec), top_k))
            return cur.fetchall()


def fts_search(query: str, top_k: int = 3):
    """用 PostgreSQL 全文检索 (@@) 做关键词匹配，并用 ts_rank_cd 打分。"""
    sql = """
        SELECT c.id, c.document_id, c.chunk_index,
            ts_rank_cd(
                c.fts, plainto_tsquery('simple', %s)
            ) AS rank,
            c.content
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        WHERE d.status = 'ready'
        AND c.fts @@ plainto_tsquery('simple', %s)
        ORDER BY rank DESC
        LIMIT %s;
    """
    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (query, query, top_k))
            return cur.fetchall()


if __name__ == "__main__":
    vec_query = "牛奶加热到多少度不会烫坏"
    kw_query = "卡布奇诺牛奶"

    print("=== 1. 向量相似度检索 ===")
    print("Query:", vec_query)
    for row in vector_search(vec_query, top_k=2):
        cid, doc_id, idx, dist, content = row
        print(f"  [chunk #{idx} | dist={dist:.4f}] {content}")

    print("\n=== 2. FTS 全文关键词检索 ===")
    print("Query:", kw_query)
    rows = fts_search(kw_query, top_k=2)
    if not rows:
        print("  （没有命中）")
    for row in rows:
        cid, doc_id, idx, rank, content = row
        print(f"  [chunk #{idx} | rank={rank:.4f}] {content}")