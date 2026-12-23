import os
from dotenv import load_dotenv
import psycopg
from google import genai
from config import EMBEDDING_MODEL, EMBEDDING_DIM

# 1. ��ȡ��ǰĿ¼�µ� .env �ļ�
load_dotenv()

# 2. ��֤ Neon PostgreSQL ����
db_url = os.environ["DATABASE_URL"]
with psycopg.connect(db_url) as conn:
    with conn.cursor() as cur:
        cur.execute("SELECT version();")
        pg_version = cur.fetchone()[0]
        print("Neon ���ӳɹ�:", pg_version.split(",")[0])

# 3. ��֤ Gemini Embedding �ӿڣ����Զ���ȡ GEMINI_API_KEY��
client = genai.Client()
embed_res = client.models.embed_content(
    model=EMBEDDING_MODEL,
    contents="������ŵ���ݴ��¶Ƚ��������55��60��",
    config={"output_dimensionality": EMBEDDING_DIM},
)
vector = embed_res.embeddings[0].values
print(f"Embedding �ɹ�: ά��={len(vector)}, ǰ3��ֵ={vector[:3]}")

# 4. 验证 Gemini 对话生成接口
chat_res = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="用一句话回复：环境测试通过！",
)
print("Chat 生成成功:", chat_res.text.strip())