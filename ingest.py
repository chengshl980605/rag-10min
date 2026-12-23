import os
from dotenv import load_dotenv
import psycopg
from google import genai
from google.genai import types
from config import EMBEDDING_MODEL, EMBEDDING_DIM

load_dotenv()
db_url = os.environ["DATABASE_URL"]
client = genai.Client()


def chunk_text(text: str, chunk_size: int = 120, overlap: int = 20) -> list[str]:
    """简单按字符滑窗切分，保留少量 overlap 避免句子在边界被生硬切断。"""
    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        start += step
    return chunks


def embed_texts(
    texts: list[str],
    dim: int = EMBEDDING_DIM
) -> list[list[float]]:
    """批量调用 Gemini Embedding，固定输出 dim 维向量以匹配 vector(768)。"""
    res = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(output_dimensionality=dim),
    )
    return [emb.values for emb in res.embeddings]


def ingest_document(title: str, source: str, content: str) -> int:
    chunks = chunk_text(content, chunk_size=120, overlap=20)
    vectors = embed_texts(chunks)

    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            # 1. 插入 documents 主记录并拿回生成的 id
            cur.execute(
                """
                INSERT INTO documents (title, source, status)
                VALUES (%s, %s, 'processing')
                RETURNING id;
                """,
                (title, source),
            )
            doc_id = cur.fetchone()[0]

            # 2. 逐条写入 chunks（fts 生成列会自动由 Postgres 计算）
            for idx, (piece, vec) in enumerate(zip(chunks, vectors)):
                cur.execute(
                    """
                    INSERT INTO chunks (document_id, chunk_index, content, embedding)
                    VALUES (%s, %s, %s, %s::vector);
                    """,
                    (doc_id, idx, piece, str(vec)),
                )

            # 3. 更新文档状态为 ready
            cur.execute(
                "UPDATE documents SET status = 'ready' WHERE id = %s;",
                (doc_id,),
            )
        conn.commit()

    return doc_id


if __name__ == "__main__":
    sample_note = (
        "打奶泡时牛奶冷藏温度越低越好，建议蒸汽棒尖端略微浸入液面制造细密旋涡，"
        "听到轻微嘶嘶声（进气）后转入打卷升温阶段。奶泡温度控制在55到60摄氏度之间，"
        "口感最甜润细腻，超过70度容易烫伤牛奶蛋白并产生焦味。做卡布奇诺时奶泡可以打得稍厚一点，"
        "做拿铁或拉花时奶泡要更薄、流动性更强。"
    )
    new_doc_id = ingest_document(
        title="奶泡温度与打发笔记",
        source="local_sample_1",
        content=sample_note,
    )
    print(f"入库完成！document_id={new_doc_id}")