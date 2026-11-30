"""Do two retrievers find the clause for the same questions?"""
import numpy as np

from evaluation.aggregate import SOURCES

ORDER = ["pooled", "macro"] + SOURCES


def _shares(a, b):
    """Shares of questions: both, a only, b only, neither."""
    return np.array([(a & b).mean(), (a & ~b).mean(), (~a & b).mean(), (~a & ~b).mean()])


def table(hit_a, hit_b, sources):
    a = np.asarray(hit_a, dtype=bool)
    b = np.asarray(hit_b, dtype=bool)
    sources = np.asarray(sources)
    out = {}
    for s in SOURCES:
        m = sources == s
        if m.any():
            out[s] = _shares(a[m], b[m])
    out["pooled"] = _shares(a, b)
    out["macro"] = np.mean([out[s] for s in SOURCES if s in out], axis=0)
    return out


def group_means(values, sources):
    """Mean of a 0/1 (or numeric) array per group; macro = mean of the source means."""
    v = np.asarray(values, dtype=float)
    sources = np.asarray(sources)
    out = {s: v[sources == s].mean() for s in SOURCES if (sources == s).any()}
    out["pooled"] = v.mean()
    out["macro"] = float(np.mean([out[s] for s in SOURCES if s in out]))
    return out