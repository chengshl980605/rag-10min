from search_test import fts_search, vector_search


def rrf_hybrid_search(
    query: str,
    top_k: int = 3,
    candidate_k: int = 10,
    rrf_k: int = 60,
):
    """
    用 RRF 融合向量检索与 FTS 全文检索。
    返回统一结构列表，每项为 dict，方便后续拼上下文和看打分明细。
    """
    vec_rows = vector_search(query, top_k=candidate_k)
    fts_rows = fts_search(query, top_k=candidate_k)

    # 用 chunk id 作为统一主键聚合两路结果
    merged: dict[int, dict] = {}

    # 1. 处理向量检索结果：row = (cid, doc_id, chunk_index, dist, content)
    for rank_idx, row in enumerate(vec_rows, start=1):
        cid, doc_id, chunk_index, dist, content = row
        entry = merged.setdefault(
            cid,
            {
                "chunk_id": cid,
                "document_id": doc_id,
                "chunk_index": chunk_index,
                "content": content,
                "vec_rank": None,
                "fts_rank": None,
                "cosine_dist": dist,
                "fts_score": None,
                "rrf_score": 0.0,
            },
        )
        entry["vec_rank"] = rank_idx
        entry["cosine_dist"] = dist
        entry["rrf_score"] += 1.0 / (rrf_k + rank_idx)

    # 2. 处理 FTS 检索结果：row = (cid, doc_id, chunk_index, rank_score, content)
    for rank_idx, row in enumerate(fts_rows, start=1):
        cid, doc_id, chunk_index, fts_score, content = row
        entry = merged.setdefault(
            cid,
            {
                "chunk_id": cid,
                "document_id": doc_id,
                "chunk_index": chunk_index,
                "content": content,
                "vec_rank": None,
                "fts_rank": None,
                "cosine_dist": None,
                "fts_score": fts_score,
                "rrf_score": 0.0,
            },
        )
        entry["fts_rank"] = rank_idx
        entry["fts_score"] = fts_score
        entry["rrf_score"] += 1.0 / (rrf_k + rank_idx)

    ranked = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)
    return ranked[:top_k]


if __name__ == "__main__":
    test_query = "70度会烫伤牛奶吗？拉花时奶泡要怎样？"
    results = rrf_hybrid_search(test_query, top_k=3, candidate_k=5)
    print("Query:", test_query)
    for idx, item in enumerate(results, start=1):
        print(
            f"  #{idx} [chunk #{item['chunk_index']} | rrf={item['rrf_score']:.4f} | "
            f"vec_rank={item['vec_rank']} | fts_rank={item['fts_rank']}]\n"
            f"      {item['content']}"
        )