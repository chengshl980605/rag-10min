import time
from hybrid_search import rrf_hybrid_search
from search_test import vector_search

EVAL_CASES = [
    # 正样本
    {
        "query": "打奶泡时温度超过70度会怎样？",
        "expected_chunks": {0},
        "is_negative": False,
        "tag": "temp_limit",
    },
    {
        "query": "卡布奇诺和拿铁的奶泡有什么区别？",
        "expected_chunks": {1},
        "is_negative": False,
        "tag": "milk_texture",
    },
    {
        "query": "拉花时奶泡流动性要怎样？",
        "expected_chunks": {1},
        "is_negative": False,
        "tag": "latte_art",
    },
    {
        "query": "蒸汽棒尖端怎么制造细密旋涡？",
        "expected_chunks": {0},
        "is_negative": False,
        "tag": "steam_wand",
    },
    # 负样本（知识库里没有的内容，期望触发拒答）
    {
        "query": "意式浓缩萃取时粉碗压力应该调到多少 bar？",
        "expected_chunks": set(),
        "is_negative": True,
        "tag": "neg_pressure",
    },
    {
        "query": "手冲咖啡的滤杯水温低于 80 度会怎样？",
        "expected_chunks": set(),
        "is_negative": True,
        "tag": "neg_pour_over",
    },
    {
        "query": "Kubernetes Pod 驱逐策略是什么?",
        "expected_chunks": set(),
        "is_negative": True,
        "tag": "nonsense_for_coffee",
    },
]


def mrr_at_k(ranked_chunk_indices: list[int], expected: set[int], k: int) -> float:
    for rank, idx in enumerate(ranked_chunk_indices[:k], start=1):
        if idx in expected:
            return 1.0 / rank
    return 0.0


def retrieve_vector_with_dist(query: str, top_k: int) -> list[dict]:
    rows = vector_search(query, top_k=top_k)
    return [
        {
            "chunk_index": row[2],
            "cosine_dist": row[3],
            "fts_score": None,
        }
        for row in rows
    ]


def retrieve_hybrid_with_dist(query: str, top_k: int) -> list[dict]:
    return rrf_hybrid_search(query, top_k=top_k, candidate_k=6)


def evaluate_gate(
    items: list[dict],
    mode: str,
    max_cosine_dist: float = 0.45,
    min_fts_score: float = 0.05,
) -> tuple[bool, float | None, float | None, str]:
    """
    返回 (是否放行, best_dist, best_fts, 门控来源说明)。
    - vector 模式：只看向量余弦距离
    - hybrid 模式：向量距离够近 OR FTS 分数达到门槛，且保留 best_dist 供日志/排查
    """
    vec_dists = [
        it["cosine_dist"] for it in items if it.get("cosine_dist") is not None
    ]
    fts_scores = [
        it["fts_score"] for it in items if it.get("fts_score") is not None
    ]

    best_dist = min(vec_dists) if vec_dists else None
    best_fts = max(fts_scores) if fts_scores else None

    vec_ok = best_dist is not None and best_dist <= max_cosine_dist
    fts_ok = best_fts is not None and best_fts >= min_fts_score

    if mode == "vector":
        return vec_ok, best_dist, best_fts, "vec_only"

    if vec_ok and fts_ok:
        gate_reason = "vec+fts"
    elif vec_ok:
        gate_reason = "vec_only"
    elif fts_ok:
        gate_reason = "fts_only"
    else:
        gate_reason = "none"

    return (vec_ok or fts_ok), best_dist, best_fts, gate_reason


def evaluate_method(
    name: str,
    mode: str,
    retrieve_fn,
    top_k: int = 2,
    max_cosine_dist: float = 0.45,
    min_fts_score: float = 0.05,
):
    pos_cases = [c for c in EVAL_CASES if not c["is_negative"]]
    neg_cases = [c for c in EVAL_CASES if c["is_negative"]]

    pos_hits = 0
    mrr_sum = 0.0
    neg_refused = 0
    details = []

    t0 = time.perf_counter()
    for case in EVAL_CASES:
        items = retrieve_fn(case["query"], top_k=top_k)
        ranked_indices = [it["chunk_index"] for it in items]

        passes_gate, best_dist, best_fts, gate_reason = evaluate_gate(
            items=items,
            mode=mode,
            max_cosine_dist=max_cosine_dist,
            min_fts_score=min_fts_score,
        )

        dist_str = f"{best_dist:.4f}" if best_dist is not None else "None"
        fts_str = f"{best_fts:.4f}" if best_fts is not None else "None"
        evidence_info = f"dist={dist_str} fts={fts_str} [{gate_reason}]"

        if case["is_negative"]:
            refused = not passes_gate
            neg_refused += int(refused)
            details.append(
                (
                    case["tag"],
                    "NEG",
                    f"refused={int(refused)}",
                    evidence_info,
                    ranked_indices,
                )
            )
        else:
            expected = case["expected_chunks"]
            hit = passes_gate and any(idx in expected for idx in ranked_indices[:top_k])
            rr = mrr_at_k(ranked_indices, expected, top_k) if passes_gate else 0.0
            pos_hits += int(hit)
            mrr_sum += rr
            details.append(
                (
                    case["tag"],
                    "POS",
                    f"hit={int(hit)} rr={rr:.2f}",
                    evidence_info,
                    ranked_indices,
                )
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000
    return {
        "name": name,
        "hit_at_k": pos_hits / len(pos_cases) if pos_cases else 0.0,
        "mrr_at_k": mrr_sum / len(pos_cases) if pos_cases else 0.0,
        "refusal_acc": neg_refused / len(neg_cases) if neg_cases else 0.0,
        "false_accept_rate": (len(neg_cases) - neg_refused) / len(neg_cases) if neg_cases else 0.0,
        "latency_ms": elapsed_ms,
        "details": details,
    }


if __name__ == "__main__":
    k = 2
    max_dist = 0.45
    min_fts = 0.05

    pos_count = sum(1 for c in EVAL_CASES if not c["is_negative"])
    neg_count = sum(1 for c in EVAL_CASES if c["is_negative"])

    vec_rep = evaluate_method(
        "Vector Only",
        mode="vector",
        retrieve_fn=retrieve_vector_with_dist,
        top_k=k,
        max_cosine_dist=max_dist,
        min_fts_score=min_fts,
    )
    hyb_rep = evaluate_method(
        "RRF Hybrid",
        mode="hybrid",
        retrieve_fn=retrieve_hybrid_with_dist,
        top_k=k,
        max_cosine_dist=max_dist,
        min_fts_score=min_fts,
    )

    print(
        f"=== 离线评测 (POS={pos_count}, NEG={neg_count}, K={k}, "
        f"max_dist={max_dist}, min_fts={min_fts}) ==="
    )
    print(f"{'Method':<14} {'Hit@K':>7} {'MRR@K':>7} {'Refuse':>8} {'FAR':>7} {'ms':>8}")
    for r in (vec_rep, hyb_rep):
        print(
            f"{r['name']:<14} {r['hit_at_k']:>7.2f} {r['mrr_at_k']:>7.2f} "
            f"{r['refusal_acc']:>8.2f} {r['false_accept_rate']:>7.2f} {r['latency_ms']:>8.1f}"
        )

    print("\n=== 逐题明细 ===")
    for tag, kind, metric, ev_info, got in vec_rep["details"]:
        print(f"  [VEC][{kind}] {tag:<14} {metric:<16} {ev_info:<34} got={got}")
    for tag, kind, metric, ev_info, got in hyb_rep["details"]:
        print(f"  [HYB][{kind}] {tag:<14} {metric:<16} {ev_info:<34} got={got}")