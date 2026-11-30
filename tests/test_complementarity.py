import sys

import numpy as np

sys.path.insert(0, "src")
from evaluation.complementarity import group_means, table


def test_table_counts_and_macro():
    sources = np.array(["cuad"] * 4 + ["maud"] * 4)
    a = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    b = np.array([1, 0, 1, 0, 0, 0, 0, 0])
    T = table(a, b, sources)
    assert T["cuad"].tolist() == [0.25, 0.25, 0.25, 0.25]       # both, a only, b only, neither
    assert T["maud"].tolist() == [0.0, 0.25, 0.0, 0.75]
    assert np.allclose(T["macro"], (T["cuad"] + T["maud"]) / 2)
    assert np.isclose(T["pooled"].sum(), 1.0)


def test_group_means():
    sources = np.array(["cuad"] * 2 + ["maud"] * 2)
    m = group_means([1, 0, 0, 0], sources)
    assert m["cuad"] == 0.5 and m["maud"] == 0.0 and m["macro"] == 0.25 and m["pooled"] == 0.25