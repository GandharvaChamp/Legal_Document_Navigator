"""Oracle helpers for A7 (DIAGNOSTIC ONLY): rank chunks inside the CORRECT contract.
The correct contract comes from the answer key, so this is never a deployable method."""
import numpy as np


def rand_scores(n, seed, i):
    """Deterministic pseudo-random scores for question i (the chance-level control)."""
    return np.random.default_rng([seed, i]).random(n).astype(np.float32)


def oracle_list(cand_rows, cand_scores, fill_ids, fill_scores, depth):
    """cand_rows: chunk rows of the correct contract(s); cand_scores: their scores.
    The list starts with the candidates ordered by score. If there are fewer than
    `depth`, it is filled with the best chunks from elsewhere (fill_ids, in their own
    order, skipping candidates). Fills come from other contracts, so they can never
    count as hits. Returns (ids, scores), each of length depth."""
    cand_rows = np.asarray(cand_rows)
    cand_scores = np.asarray(cand_scores, dtype=np.float32)
    order = np.argsort(-cand_scores, kind="stable")[:depth]
    ids = [int(x) for x in cand_rows[order]]
    sc = [float(x) for x in cand_scores[order]]
    if len(ids) < depth:
        have = {int(x) for x in cand_rows}
        for cid, s in zip(fill_ids, fill_scores):
            if int(cid) in have:
                continue
            ids.append(int(cid))
            sc.append(float(s))
            if len(ids) == depth:
                break
    assert len(ids) == depth, "not enough fill candidates"
    return np.asarray(ids, dtype=np.int32), np.asarray(sc, dtype=np.float32)