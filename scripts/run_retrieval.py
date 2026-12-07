"""Dense retrieval for one config: saves the top-`depth` chunks per question.
    python scripts/run_retrieval.py --config configs/a0a_dense_instr.yaml
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import chunks_path, embeddings_dir, load, set_seeds, start_run
from guards import check_test_allowed, check_variant
from provenance import assert_chunks_match, read_json
from retrieval.dense import DenseIndex, cross_check, load_vectors, time_single
from runs import load_split, save_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--backend", default="auto", choices=["auto", "faiss", "numpy"])
ap.add_argument("--n-latency", type=int, default=200)
ap.add_argument("--allow-test", action="store_true")
args = ap.parse_args()

cfg = load(args.config)
check_test_allowed(cfg.run_name, cfg.data.split, args.allow_test)
assert cfg.retrieval.type == "dense", "this script runs dense retrieval only"
variant = cfg.embedding.query_variant
check_variant(cfg.run_name, variant)
set_seeds(cfg.seed)

emb_dir = embeddings_dir(cfg)
man = read_json(emb_dir / "manifest.json")
assert man["model"] == cfg.embedding.model, "config model differs from the embedded model"
assert_chunks_match(man, chunks_path(cfg))
assert variant in man["query_variants"], f"unknown variant {variant}"

run_dir = start_run(cfg, args.config)
qids_all = read_json(emb_dir / "query_ids.json")
pos = {q: i for i, q in enumerate(qids_all)}
qids = [q["qid"] for q in load_split(cfg.data.split)]
Q = np.load(emb_dir / f"query_vectors_{variant}.npy")[[pos[q] for q in qids]].astype(np.float32)

V = load_vectors(emb_dir)
index = DenseIndex(V, args.backend)
print(f"backend: {index.backend} | vectors: {V.shape} ({V.nbytes / 1e6:.0f} MB) | "
      f"build: {index.build_seconds:.2f}s | questions: {len(qids)} | variant: {variant}")
check = cross_check(index, Q, k=10, n=200) if index.backend == "faiss" else None
print("numpy cross-check:", check if check else "skipped (numpy backend)")

t0 = time.perf_counter()
ids, scores = index.search(Q, k=cfg.retrieval.depth)
batch_s = time.perf_counter() - t0
p50, p95 = time_single(index, Q, n=args.n_latency, k=cfg.retrieval.depth)
print(f"batch search: {batch_s:.1f}s | single-question latency p50={p50:.1f} ms p95={p95:.1f} ms")

save_run(run_dir, qids, ids, scores, {
    "split": cfg.data.split, "query_variant": variant, "backend": index.backend,
    "n_queries": len(qids), "depth": cfg.retrieval.depth,
    "index_build_seconds": round(index.build_seconds, 3), "vectors_mb": round(V.nbytes / 1e6, 1),
    "batch_search_seconds": round(batch_s, 2), "latency_p50_ms": round(p50, 2),
    "latency_p95_ms": round(p95, 2), "cross_check": check,
    "model": man["model"], "model_revision": man["model_revision"],
    "embedding_manifest": {k: man.get(k) for k in ("chunks_sha256", "chunks_sha256_normalized",
                                                    "queries_sha256", "query_instruction")},
}, chunks_path(cfg), cfg.seed)
