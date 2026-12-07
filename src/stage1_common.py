"""Stage-1 contract ranking shared by run_stage1.py and run_two_stage.py (query text only)."""
import time
from pathlib import Path

import numpy as np

from config import embeddings_dir
from provenance import read_json
from retrieval.bm25 import build
from retrieval.dense import DenseIndex, load_vectors
from retrieval.two_stage import rrf_contracts, stage1_bm25, stage1_dense

ORDER = ["S1a_max", "S1a_sum3", "S1b", "S1c"]          # simplest first


def choose(macro_top1: dict):
    """Keep the better S1a aggregation, then the best of S1a/S1b/S1c (ties -> simpler)."""
    s1a = max(["S1a_max", "S1a_sum3"], key=lambda m: (macro_top1[m], -ORDER.index(m)))
    cands = [m for m in (s1a, "S1b", "S1c") if m in macro_top1]
    return max(cands, key=lambda m: (macro_top1[m], -ORDER.index(m))), s1a


class Stage1:
    def __init__(self, cfg, chunks):
        self.cfg, self.k = cfg, cfg.retrieval.stage1_k
        self.doc_of = [c["doc"] for c in chunks]
        self._texts = [c["text"] for c in chunks]
        self._bm25 = self._dense = None
        emb = embeddings_dir(cfg)
        self.tv_path, self.tid_path = emb / "title_vectors_instr.npy", emb / "title_ids.json"
        ch = Path("analysis/stage1_choice.json")
        self.s1a_kept = read_json(ch)["s1a_kept"] if ch.exists() else None

    def available(self, m):
        return m.startswith("S1a") or (self.tv_path.exists() and self.tid_path.exists())

    def bm25(self):
        if self._bm25 is None:
            r = self.cfg.retrieval
            self._bm25, _ = build(self._texts, r.bm25_k1, r.bm25_b)
        return self._bm25

    def dense(self):
        if self._dense is None:
            self._dense = DenseIndex(load_vectors(embeddings_dir(self.cfg)), "auto")
        return self._dense

    def title_vectors(self, titles):
        pos = {t: i for i, t in enumerate(read_json(self.tid_path))}
        missing = [t for t in titles if t not in pos]
        assert not missing, f"{len(missing)} titles have no vector; rerun the title embedding"
        return np.load(self.tv_path).astype(np.float32)[[pos[t] for t in titles]]

    def rank(self, method, titles):
        """Ranked contract lists, computed once per unique title."""
        uniq = sorted(set(titles))
        if method in ("S1a_max", "S1a_sum3"):
            r = stage1_bm25(uniq, self.bm25(), self.doc_of, self.k, method.split("_")[1])
        elif method == "S1b":
            r = stage1_dense(self.title_vectors(uniq), self.dense(), self.doc_of, self.k, "max")
        elif method == "S1c":
            assert self.s1a_kept, "S1c needs the kept S1a aggregation (run scripts/run_stage1.py)"
            a = self.rank(self.s1a_kept, uniq)
            b = self.rank("S1b", uniq)
            r = rrf_contracts(a, b, c=60)
        else:
            raise ValueError(method)
        by = dict(zip(uniq, r))
        return [by[t] for t in titles]

    def time_single(self, method, titles, n=100):
        ms = []
        for t in titles[:n]:
            t0 = time.perf_counter()
            self.rank(method, [t])
            ms.append((time.perf_counter() - t0) * 1000)
        return float(np.percentile(ms, 50)), float(np.percentile(ms, 95))
