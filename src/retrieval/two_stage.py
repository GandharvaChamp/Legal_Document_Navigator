"""A9 realistic two-stage retrieval. Stage 1 picks contracts from the TITLE TEXT ONLY;
stage 2 ranks chunks of those contracts with the question-only vector.

Stage-1 functions accept only strings (titles) or a float matrix (title vectors). They raise
TypeError for anything else, so a query record (which carries the 'gold' answer key) cannot
be passed in by mistake. tests/test_two_stage.py proves this."""
import re
from collections import defaultdict

import numpy as np

from retrieval.oracle import oracle_list

PREFIX = re.compile(r"^Consider (?P<title>.+?);\s+(?P<question>.+)$", re.S)   # = prepare_data.py


def parse_query(text: str):
    if not isinstance(text, str):
        raise TypeError("parse_query takes the query string only")
    m = PREFIX.match(text)
    if not m:
        raise ValueError(f"query does not match 'Consider <title>; <question>': {text[:80]!r}")
    return m["title"], m["question"]


def _require_texts(texts):
    if not isinstance(texts, (list, tuple)) or not all(isinstance(t, str) for t in texts):
        raise TypeError("stage 1 accepts a list of title strings only (no query records, no gold)")


def _require_matrix(X):
    if not isinstance(X, np.ndarray) or X.ndim != 2 or not np.issubdtype(X.dtype, np.floating):
        raise TypeError("stage 1 accepts a float matrix of title vectors only")


def aggregate(chunk_ids, chunk_scores, doc_of, agg="max"):
    """Chunk hits -> contracts ranked best first. agg: 'max' or 'sum3' (sum of top-3)."""
    per = defaultdict(list)
    for cid, s in zip(chunk_ids, chunk_scores):
        per[doc_of[int(cid)]].append(float(s))
    if agg == "max":
        sc = {d: max(v) for d, v in per.items()}
    elif agg == "sum3":
        sc = {d: sum(sorted(v, reverse=True)[:3]) for d, v in per.items()}
    else:
        raise ValueError(agg)
    return sorted(sc, key=lambda d: (-sc[d], d))


def stage1_bm25(titles, retriever, doc_of, k=200, agg="max"):
    """S1a: BM25 on the title over the chunk index; returns ranked contract lists."""
    _require_texts(titles)
    from retrieval.bm25 import search, tokenize_queries
    ids, sc = search(retriever, tokenize_queries(list(titles)), k=k)
    return [aggregate(i, s, doc_of, agg) for i, s in zip(ids, sc)]


def stage1_dense(title_vectors, index, doc_of, k=200, agg="max"):
    """S1b: dense search with title vectors; contract score = max cosine over top-k chunks."""
    _require_matrix(title_vectors)
    ids, sc = index.search(title_vectors, k=k)
    return [aggregate(i, s, doc_of, agg) for i, s in zip(ids, sc)]


def rrf_contracts(rankings_a, rankings_b, c=60):
    """S1c: RRF over two contract rankings per query."""
    out = []
    for ra, rb in zip(rankings_a, rankings_b):
        score, best = {}, {}
        for r_list in (ra, rb):
            for r, d in enumerate(r_list, start=1):
                score[d] = score.get(d, 0.0) + 1.0 / (c + r)
                best[d] = min(best.get(d, r), r)
        out.append(sorted(score, key=lambda d: (-score[d], best[d], d)))
    return out


def stage2(qvec, V, rows_by_doc, contracts, fill_ids, fill_scores, depth=100):
    """Dense ranking inside the chosen contracts; filled from the global A0a list when the
    contracts have fewer than `depth` chunks (a legitimate fallback here)."""
    R = np.concatenate([rows_by_doc[d] for d in contracts])
    return oracle_list(R, V[R] @ qvec, fill_ids, fill_scores, depth)


def contract_accuracy(rankings, gold_doc_sets, ks=(1, 3)):
    """Scoring only (uses gold): 1 if any gold contract is in the top k."""
    return {k: np.array([float(bool(set(r[:k]) & g)) for r, g in zip(rankings, gold_doc_sets)])
            for k in ks}


def gap_closed(boot_a9, boot_a0, boot_a7, point_a9, point_a0, point_a7):
    """(A9 - A0a) / (A7b - A0a) with the same bootstrap resamples for all three runs."""
    point = (point_a9 - point_a0) / (point_a7 - point_a0)
    b = (boot_a9 - boot_a0) / (boot_a7 - boot_a0)
    return point, np.percentile(b, 2.5, axis=0), np.percentile(b, 97.5, axis=0)
