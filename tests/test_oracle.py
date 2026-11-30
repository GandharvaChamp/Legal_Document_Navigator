import sys

import numpy as np
import pytest

sys.path.insert(0, "src")
from retrieval.oracle import oracle_list, rand_scores


def test_candidates_come_first_in_score_order():
    ids, sc = oracle_list([5, 6, 7, 8], [0.1, 0.9, 0.5, 0.7], [1, 2, 3], [0.9, 0.8, 0.7], depth=3)
    assert ids.tolist() == [6, 8, 7]
    assert sc.tolist() == pytest.approx([0.9, 0.7, 0.5])


def test_fill_skips_candidates_and_keeps_its_own_order():
    ids, _ = oracle_list([5, 6], [0.2, 0.9], [5, 1, 6, 2, 3], [0.9, 0.8, 0.7, 0.6, 0.5], depth=5)
    assert ids.tolist() == [6, 5, 1, 2, 3]


def test_not_enough_fill_raises():
    with pytest.raises(AssertionError):
        oracle_list([1], [0.5], [1, 2], [0.9, 0.8], depth=5)


def test_random_scores_are_deterministic_and_vary_by_question():
    a = rand_scores(20, 42, 7)
    assert np.array_equal(a, rand_scores(20, 42, 7))
    assert not np.array_equal(a, rand_scores(20, 42, 8))
    assert not np.array_equal(a, rand_scores(20, 43, 7))


def test_output_length_equals_depth_when_candidates_exceed_depth():
    ids, sc = oracle_list(list(range(10)), np.linspace(0, 1, 10), [], [], depth=4)
    assert len(ids) == 4 and ids.tolist() == [9, 8, 7, 6]