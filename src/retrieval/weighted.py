"""Score-based fusion (A3): per-query min-max normalization, then w*dense + (1-w)*bm25."""
import numpy as np


def minmax(s):
    s = np.asarray(s, dtype=np.float64)
    lo, hi = s.min(), s.max()
    return np.ones_like(s) if hi == lo else (s - lo) / (hi - lo)


def weighted_fuse(ids_a, sc_a, ids_b, sc_b, w, depth=100):
    """ids/sc: (n, k) arrays, best first. A chunk missing from a list gets 0 from it.
    Ties: best rank in either list, then chunk row. Returns (ids, scores) (n, depth)."""
    n = ids_a.shape[0]
    out_ids = np.empty((n, depth), dtype=np.int32)
    out_sc = np.empty((n, depth), dtype=np.float32)
    for i in range(n):
        score, best = {}, {}
        for ids, sc, wt in ((ids_a[i], sc_a[i], w), (ids_b[i], sc_b[i], 1.0 - w)):
            for r, (cid, s) in enumerate(zip(ids, minmax(sc)), start=1):
                cid = int(cid)
                score[cid] = score.get(cid, 0.0) + wt * s
                best[cid] = min(best.get(cid, r), r)
        order = sorted(score, key=lambda x: (-score[x], best[x], x))[:depth]
        assert len(order) == depth, "fewer candidates than the requested depth"
        out_ids[i] = order
        out_sc[i] = [score[x] for x in order]
    return out_ids, out_sc
