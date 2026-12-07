import inspect
import sys

import numpy as np
import pytest

sys.path.insert(0, "src")
from retrieval import two_stage
from retrieval.bm25 import build
from retrieval.dense import DenseIndex
from retrieval.two_stage import (aggregate, contract_accuracy, gap_closed, parse_query, rrf_contracts,
                                 stage1_bm25, stage1_dense, stage2)

QUERY = {"qid": "cuad-1", "source": "cuad", "query": "Consider the Acme Corp Supply Agreement; who pays?",
         "gold": [{"doc": "cuad/acme.txt", "start": 0, "end": 10, "answer": "x"}]}


def test_parse_query():
    assert parse_query(QUERY["query"]) == ("the Acme Corp Supply Agreement", "who pays?")
    assert parse_query("Consider A; B; c?") == ("A", "B; c?")       # non-greedy title, same as prepare_data
    with pytest.raises(ValueError):
        parse_query("no prefix here")


def tiny():
    texts = ["acme corp supply agreement price", "acme corp payment terms", "globex lease agreement rent",
             "globex lease termination", "initech license"]
    doc_of = ["cuad/acme.txt", "cuad/acme.txt", "cuad/globex.txt", "cuad/globex.txt", "cuad/initech.txt"]
    return texts, doc_of


def test_stage1_cannot_receive_gold_data():
    texts, doc_of = tiny()
    retriever, _ = build(texts)
    for bad in ([QUERY], [QUERY["gold"]], QUERY, [{"title": "acme"}], "acme corp", [1.0]):
        with pytest.raises(TypeError):
            stage1_bm25(bad, retriever, doc_of, k=5)
    idx = DenseIndex(np.eye(5, dtype=np.float32), "numpy")
    for bad in ([QUERY], {"gold": 1}, np.array([[1, 0, 0, 0, 0]])):     # int matrix rejected too
        with pytest.raises(TypeError):
            stage1_dense(bad, idx, doc_of, k=3)
    for fn in (stage1_bm25, stage1_dense, parse_query):
        params = set(inspect.signature(fn).parameters)
        assert not params & {"gold", "query", "queries", "qid", "answer"}, fn.__name__
    assert "gold" not in inspect.getsource(stage1_bm25) + inspect.getsource(stage1_dense)


def test_stage1_bm25_ranks_contract_by_title():
    texts, doc_of = tiny()
    retriever, _ = build(texts)
    r = stage1_bm25(["Globex lease agreement", "acme corp"], retriever, doc_of, k=5)
    assert r[0][0] == "cuad/globex.txt" and r[1][0] == "cuad/acme.txt"


def test_stage1_dense_max_cosine():
    V = np.eye(4, dtype=np.float32)
    idx = DenseIndex(V, "numpy")
    r = stage1_dense(np.array([[0, 0, 1, 0.5]], dtype=np.float32), idx, ["a", "a", "b", "c"], k=3)
    assert r[0][:2] == ["b", "c"]


def test_aggregate_max_vs_sum3():
    ids, sc = [0, 1, 2, 3, 4], [5.0, 4.0, 4.5, 1.0, 1.0]
    doc_of = ["A", "B", "B", "B", "B"]
    assert aggregate(ids, sc, doc_of, "max") == ["A", "B"]
    assert aggregate(ids, sc, doc_of, "sum3") == ["B", "A"]      # 4.5 + 4 + 1 > 5


def test_rrf_contracts():
    assert rrf_contracts([["A", "B", "C"]], [["B", "C"]])[0] == ["B", "A", "C"] or \
        rrf_contracts([["A", "B", "C"]], [["B", "C"]])[0][0] == "B"


def test_stage2_restricts_to_contracts_and_fills_from_global_list():
    V = np.eye(5, dtype=np.float32)
    rows = {"A": np.array([0, 1]), "B": np.array([2, 3, 4])}
    q = np.array([0, 1, 0, 0, 0], dtype=np.float32)
    ids, _ = stage2(q, V, rows, ["A"], fill_ids=[4, 0, 3, 2], fill_scores=[.9, .8, .7, .6], depth=4)
    assert ids.tolist() == [1, 0, 4, 3]


def test_contract_accuracy_and_gap_closed():
    acc = contract_accuracy([["A", "B"], ["C", "A"]], [{"A"}, {"A"}], ks=(1, 3))
    assert acc[1].tolist() == [1.0, 0.0] and acc[3].tolist() == [1.0, 1.0]
    p, lo, hi = gap_closed(np.array([0.3, 0.35]), np.array([0.1, 0.1]), np.array([0.5, 0.6]),
                           np.float64(0.3), np.float64(0.1), np.float64(0.5))
    assert p == pytest.approx(0.5) and lo <= hi


def test_module_never_imports_the_split_files():
    src = inspect.getsource(two_stage)
    assert "dev.jsonl" not in src and "test.jsonl" not in src
