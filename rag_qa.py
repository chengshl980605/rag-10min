import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from hybrid_search import rrf_hybrid_search

load_dotenv()
client = genai.Client()

REFUSAL_TEXT = "参考资料中未提及"


def check_gate(
    hits: list[dict],
    max_dist: float = 0.45,
    min_fts_score: float = 0.05,
) -> tuple[bool, dict]:
    """返回 (是否放行进 LLM, 门控诊断信息)。"""
    if not hits:
        return False, {"reason": "empty_hits", "best_dist": None, "best_fts": None}

    vec_dists = [
        h["cosine_dist"] for h in hits if h.get("cosine_dist") is not None
    ]
    fts_scores = [
        h["fts_score"] for h in hits if h.get("fts_score") is not None
    ]

    best_dist = min(vec_dists) if vec_dists else None
    best_fts = max(fts_scores) if fts_scores else None

    vec_ok = best_dist is not None and best_dist <= max_dist
    fts_ok = best_fts is not None and best_fts >= min_fts_score

    if vec_ok and fts_ok:
        reason = "vec+fts"
    elif vec_ok:
        reason = "vec_only"
    elif fts_ok:
        reason = "fts_only"
    else:
        reason = "rejected"

    return (vec_ok or fts_ok), {
        "reason": reason,
        "best_dist": best_dist,
        "best_fts": best_fts,
    }


def build_context(hits: list[dict]) -> str:
    """把混合检索结果格式化成带编号和排名的参考片段。"""
    blocks = []
    for item in hits:
        dist_str = (
            f"{item['cosine_dist']:.4f}"
            if item.get("cosine_dist") is not None
            else "N/A"
        )
        blocks.append(
            f"[片段 #{item['chunk_index']} | chunk_id={item['chunk_id']} | "
            f"rrf={item['rrf_score']:.4f} | vec_rank={item['vec_rank']} | "
            f"fts_rank={item['fts_rank']} | cosine_dist={dist_str}]\n"
            f"{item['content']}"
        )
    return "\n\n".join(blocks)


def ask_rag(
    question: str,
    top_k: int = 2,
    max_dist: float = 0.45,
    min_fts_score: float = 0.05,
) -> tuple[str, list[dict], dict]:
    hits = rrf_hybrid_search(question, top_k=top_k, candidate_k=6)
    allowed, gate = check_gate(hits, max_dist=max_dist, min_fts_score=min_fts_score)

    if not allowed:
        return REFUSAL_TEXT, hits, gate

    context = build_context(hits)
    prompt = f"""你是一个严谨的知识库问答助手。请仅根据下面提供的【参考片段】回答用户问题。
如果【参考片段】中没有足够信息，请直接说明“{REFUSAL_TEXT}”，不要自行编造。
回答时请在对应结论后用 [片段 #编号] 标明出处。

【参考片段】
{context}

【用户问题】
{question}
"""

    res = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
        ),
    )
    answer = (res.text or "").strip() or REFUSAL_TEXT
    return answer, hits, gate


def run_demo(question: str, max_dist: float = 0.45) -> None:
    answer, hits, gate = ask_rag(question, top_k=2, max_dist=max_dist)
    print(f"问题: {question}")
    print(
        f"门控: allowed={gate['reason'] != 'rejected' and gate['reason'] != 'empty_hits'} "
        f"({gate['reason']}, best_dist={gate['best_dist']}, best_fts={gate['best_fts']})"
    )
    print(f"回答: {answer}\n")


if __name__ == "__main__":
    run_demo("打奶泡时温度超过70度会怎样？卡布奇诺和拿铁的奶泡有什么区别？")
    run_demo("Kubernetes Pod 驱逐策略是什么？")