"""Cross-encoder reranking via an exported pair file (scored on a GPU elsewhere).

File contract (data/rerank/<set_name>/):
  pairs.jsonl       one row per pair: pair_id, qid, rank (1-based in the pool), cid, query, passage
  pairs_meta.json   pool_run, query_text, top_n, split, n_pairs, pairs_sha256
  scores.jsonl      written by scripts/gpu/score_pairs.py: pair_id, score
  scores_meta.json  model, model_revision, max_length, fp16, batch_size, device, timings, pairs_sha256
"""
import numpy as np


def build_pairs(qids, ids, query_texts, chunk_texts, top_n):
    rows, pid = [], 0
    for qid, row, qt in zip(qids, ids, query_texts):
        for r, cid in enumerate(row[:top_n], start=1):
            rows.append({"pair_id": pid, "qid": qid, "rank": r, "cid": int(cid),
                         "query": qt, "passage": chunk_texts[int(cid)]})
            pid += 1
    return rows


def apply_rerank(qids, ids, scores, pair_score, top_n):
    """pair_score: {(qid, cid): score}. Output = top_n reranked (ties keep pool order),
    then pool ranks top_n+1.. unchanged. Tail scores keep the pool's own scores."""
    out_ids = ids.copy()
    out_sc = scores.astype(np.float32).copy()
    for i, qid in enumerate(qids):
        head = [int(c) for c in ids[i, :top_n]]
        s = [pair_score[(qid, c)] for c in head]
        order = sorted(range(len(head)), key=lambda j: (-s[j], j))
        out_ids[i, :top_n] = [head[j] for j in order]
        out_sc[i, :top_n] = [s[j] for j in order]
    return out_ids, out_sc
