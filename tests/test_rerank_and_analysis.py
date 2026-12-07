import sys

import numpy as np

sys.path.insert(0, "src")
from analysis_tools import choose_best, classify_failure, cohen_kappa
from retrieval.rerank import apply_rerank, build_pairs


def test_build_pairs_top_n_only():
    rows = build_pairs(["q1", "q2"], np.array([[5, 6, 7], [7, 8, 9]]), ["Q1", "Q2"],
                       {i: f"t{i}" for i in range(10)}, top_n=2)
    assert len(rows) == 4 and rows[0] == {"pair_id": 0, "qid": "q1", "rank": 1, "cid": 5, "query": "Q1", "passage": "t5"}
    assert [r["pair_id"] for r in rows] == [0, 1, 2, 3]


def test_apply_rerank_reorders_head_and_keeps_tail():
    ids = np.array([[10, 11, 12, 13, 14]])
    sc = np.array([[5, 4, 3, 2, 1]], dtype=np.float32)
    ps = {("q", 10): 0.1, ("q", 11): 0.9, ("q", 12): 0.9}
    out, s = apply_rerank(["q"], ids, sc, ps, top_n=3)
    assert out[0].tolist() == [11, 12, 10, 13, 14]           # tie 0.9 keeps pool order
    assert s[0, 3:].tolist() == [2, 1]
    assert ids[0].tolist() == [10, 11, 12, 13, 14]             # input untouched


def cand(name, cx, macro, lo, hi, lat=1.0):
    return {"name": name, "complexity": cx, "macro": macro, "diff_lo_vs_top": lo, "diff_hi_vs_top": hi, "latency": lat}


def test_choose_best_takes_simplest_within_noise():
    top = cand("rerank", 10, 0.30, 0, 0, 50)
    best, t, tied = choose_best([top, cand("dense", 0, 0.29, -0.02, 0.005), cand("hybrid", 2, 0.20, -0.12, -0.08)])
    assert best["name"] == "dense" and t["name"] == "rerank" and len(tied) == 2


def test_choose_best_keeps_top_when_clearly_better():
    best, _, _ = choose_best([cand("rerank", 10, 0.30, 0, 0), cand("dense", 0, 0.20, -0.12, -0.08)])
    assert best["name"] == "rerank"


def test_classify_failure():
    g = [{"doc": "A", "start": 100, "end": 200}]
    chunks = {"A": [{"doc": "A", "start": 0, "end": 512}]}
    assert classify_failure(g, chunks, 1, 1, 1) is None
    assert classify_failure(g, chunks, 0, 0, 0) == "wrong contract"
    assert classify_failure(g, chunks, 0, 1, 1) == "ranking miss"
    assert classify_failure(g, chunks, 0, 1, 0) == "retrieval miss"
    long_gold = [{"doc": "A", "start": 0, "end": 3000}]
    split = {"A": [{"doc": "A", "start": i, "end": i + 512} for i in range(0, 3000, 448)]}
    assert classify_failure(long_gold, split, 0, 1, 1) == "chunk fragmentation"


def test_cohen_kappa():
    po, k = cohen_kappa(["a", "a", "b", "b"], ["a", "a", "b", "b"])
    assert po == 1 and k == 1
    po, k = cohen_kappa(["a", "b", "a", "b"], ["a", "a", "b", "b"])
    assert po == 0.5 and abs(k) < 1e-9
