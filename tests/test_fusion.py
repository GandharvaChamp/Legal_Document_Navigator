import sys

import numpy as np
import pytest

sys.path.insert(0, "src")
from retrieval.fusion import rrf_fuse


def test_rrf_formula_and_order():
    A = np.array([[10, 11, 12]])
    B = np.array([[11, 13, 10]])
    ids, sc = rrf_fuse([A, B], depth=4, c=60)
    assert ids[0].tolist() == [11, 10, 13, 12]
    expected = {11: 1 / 62 + 1 / 61, 10: 1 / 61 + 1 / 63, 13: 1 / 62, 12: 1 / 63}
    for cid, s in zip(ids[0], sc[0]):
        assert s == pytest.approx(expected[int(cid)], rel=1e-5)


def test_depth_truncates():
    A = np.array([[1, 2, 3, 4]])
    B = np.array([[5, 6, 7, 8]])
    ids, sc = rrf_fuse([A, B], depth=3)
    assert ids.shape == (1, 3) and sc.shape == (1, 3)
    assert (np.diff(sc[0]) <= 0).all()


def test_ties_are_broken_by_best_rank_then_chunk_row():
    A = np.array([[5, 6]])
    B = np.array([[9, 8]])
    ids, _ = rrf_fuse([A, B], depth=4)
    assert ids[0].tolist() == [5, 9, 6, 8]


def test_handles_many_queries_independently():
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[2, 1], [4, 3]])
    ids, _ = rrf_fuse([A, B], depth=2)
    assert ids[0].tolist() == [1, 2] and ids[1].tolist() == [3, 4]


def test_too_few_candidates_raises():
    with pytest.raises(AssertionError):
        rrf_fuse([np.array([[1, 2]]), np.array([[1, 2]])], depth=3)