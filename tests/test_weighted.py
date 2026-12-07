import sys

import numpy as np
import pytest

sys.path.insert(0, "src")
from retrieval.fusion import rrf_fuse
from retrieval.weighted import minmax, weighted_fuse


def test_minmax_and_constant_list():
    assert minmax([3, 1, 2]).tolist() == [1.0, 0.0, 0.5]
    assert minmax([2, 2]).tolist() == [1.0, 1.0]


def lists():
    dense_ids, dense_sc = np.array([[1, 2, 3]]), np.array([[0.9, 0.8, 0.5]])
    bm_ids, bm_sc = np.array([[3, 4, 1]]), np.array([[20.0, 10.0, 0.0]])
    return dense_ids, dense_sc, bm_ids, bm_sc


def test_weight_one_is_dense_order_weight_zero_is_bm25_order():
    d, ds, b, bs = lists()
    ids1, _ = weighted_fuse(d, ds, b, bs, 1.0, depth=4)
    assert ids1[0, :3].tolist() == [1, 2, 3]
    ids0, _ = weighted_fuse(d, ds, b, bs, 0.0, depth=4)
    assert ids0[0, :2].tolist() == [3, 4]


def test_missing_chunk_gets_zero_and_scores_combine():
    d, ds, b, bs = lists()
    ids, sc = weighted_fuse(d, ds, b, bs, 0.5, depth=4)
    got = dict(zip(ids[0].tolist(), sc[0].tolist()))
    # dense norm: 1->1, 2->0.75, 3->0 ; bm25 norm: 3->1, 4->0.5, 1->0
    assert got[1] == pytest.approx(0.5) and got[2] == pytest.approx(0.375)
    assert got[3] == pytest.approx(0.5) and got[4] == pytest.approx(0.25)
    assert ids[0, :2].tolist() == [1, 3]          # tie 0.5: best rank (both rank 1) then chunk row


def test_weighted_rrf_favours_the_heavier_list():
    A, B = np.array([[1, 2]]), np.array([[2, 1]])
    ids, sc = rrf_fuse([A, B], depth=2, c=60, weights=[2, 1])
    assert ids[0].tolist() == [1, 2]
    assert sc[0, 0] == pytest.approx(2 / 61 + 1 / 62)
    equal, _ = rrf_fuse([A, B], depth=2, c=60)
    assert np.array_equal(equal, rrf_fuse([A, B], depth=2, c=60, weights=[1, 1])[0])
