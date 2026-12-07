"""Paired comparisons, best-config rule, error classes, Cohen's kappa."""
import numpy as np

from evaluation.aggregate import GROUPS, bootstrap, summarize
from evaluation.retrieval_metrics import overlap_chars

COMPLEXITY = {"dense": 0, "bm25": 1, "hybrid_rrf": 2, "hybrid_weighted": 2, "two_stage": 3, "rerank": 4}


def paired(XA, XB, sources, j, n_boot=1000, seed=42):
    """B - A at column j: {group: (A, B, diff, lo, hi)}."""
    S = summarize(XB - XA, sources, n_boot=n_boot, seed=seed)
    pa, _ = bootstrap(XA, sources, n_boot=1, seed=seed)
    pb, _ = bootstrap(XB, sources, n_boot=1, seed=seed)
    return {g: (float(pa[g][j]), float(pb[g][j]), float(S[g][0][j]), float(S[g][1][j]),
                float(S[g][2][j])) for g in GROUPS if g in S}


def verdict(lo, hi):
    return "B better" if lo > 0 else "B worse" if hi < 0 else "within noise"


def choose_best(cands):
    """cands: list of dicts {name, complexity, latency, macro, diff_lo_vs_top, diff_hi_vs_top}
    where diff = cand - top. Rule: top macro nDCG@10; among those within noise of the top
    (paired interval of the difference includes zero), take the simplest, then fastest."""
    top = max(cands, key=lambda c: c["macro"])
    tied = [c for c in cands if c is top or (c["diff_lo_vs_top"] <= 0 <= c["diff_hi_vs_top"])]
    lat = lambda c: c["latency"] if c["latency"] is not None else float("inf")
    return min(tied, key=lambda c: (c["complexity"], lat(c), -c["macro"])), top, tied


def fragmented(g, chunks):
    """The clause spans more than one chunk and no chunk covers half of the clause."""
    inside = any(c["start"] <= g["start"] and c["end"] >= g["end"] for c in chunks)
    half = any(overlap_chars(c["start"], c["end"], g["start"], g["end"]) >= 0.5 * (g["end"] - g["start"])
               for c in chunks)
    return not inside and not half


def classify_failure(gold, doc_chunks, hit10, doc_hit10, hit100):
    """Automatic label for a question with hit@10 = 0. Precedence: chunk fragmentation (every
    gold clause fragmented), wrong contract, ranking miss, retrieval miss."""
    if hit10:
        return None
    frag = all(fragmented(g, doc_chunks[g["doc"]]) for g in gold)
    if frag:
        return "chunk fragmentation"
    if not doc_hit10:
        return "wrong contract"
    return "ranking miss" if hit100 else "retrieval miss"


def cohen_kappa(a, b):
    a, b = list(a), list(b)
    assert len(a) == len(b) and a
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return po, (1.0 if pe == 1 else (po - pe) / (1 - pe))
