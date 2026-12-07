"""Reciprocal rank fusion (RRF) of ranked chunk lists. Uses ranks only, never scores."""
import numpy as np


def rrf_fuse(rank_lists, depth=100, c=60, weights=None):
    """rank_lists: list of (n_queries, k) int arrays of chunk rows, best first.
    A chunk's fused score = sum over lists of weight / (c + rank), rank starting at 1.
    Ties are broken by best rank in any list, then by chunk row (deterministic).
    Returns (ids, scores), each of shape (n_queries, depth)."""
    weights = weights or [1.0] * len(rank_lists)
    assert len(weights) == len(rank_lists)
    n = rank_lists[0].shape[0]
    out_ids = np.empty((n, depth), dtype=np.int32)
    out_sc = np.empty((n, depth), dtype=np.float32)
    for i in range(n):
        score, best = {}, {}
        for ids, wt in zip(rank_lists, weights):
            for r, cid in enumerate(ids[i], start=1):
                cid = int(cid)
                score[cid] = score.get(cid, 0.0) + wt / (c + r)
                best[cid] = min(best.get(cid, r), r)
        order = sorted(score, key=lambda x: (-score[x], best[x], x))[:depth]
        assert len(order) == depth, "fewer candidates than the requested depth"
        out_ids[i] = order
        out_sc[i] = [score[x] for x in order]
    return out_ids, out_sc