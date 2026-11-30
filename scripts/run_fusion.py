"""Fuse two saved retrieval runs with RRF (no new searching).
    python scripts/run_fusion.py --config configs/a2_hybrid_rrf.yaml --runs <dense run> <bm25 run>
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from config import load, set_seeds, start_run
from retrieval.fusion import rrf_fuse

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--runs", nargs=2, required=True, help="dense run folder, then BM25 run folder")
ap.add_argument("--n-latency", type=int, default=200)
ap.add_argument("--allow-test", action="store_true")
args = ap.parse_args()

cfg = load(args.config)
if cfg.data.split == "test" and not args.allow_test:
    sys.exit("split is 'test'. The test set is opened only in Phase 6 (pass --allow-test then).")
assert cfg.retrieval.type == "hybrid_rrf", "this script runs RRF only"
set_seeds(cfg.seed)

runs = [Path(p) for p in args.runs]
npz = [np.load(r / "retrieval.npz") for r in runs]
meta = [json.load(open(r / "retrieval_meta.json", encoding="utf-8")) for r in runs]

queries = [json.loads(l) for l in open(Path("data/processed") / f"{cfg.data.split}.jsonl", encoding="utf-8")]
qids = [q["qid"] for q in queries]
for r, z, m in zip(runs, npz, meta):
    assert list(z["qids"]) == qids, f"{r}: questions differ from the {cfg.data.split} split"
    assert m["split"] == cfg.data.split, f"{r}: wrong split"
assert meta[0]["chunks_sha256"] == meta[1]["chunks_sha256"], "the two runs use different chunk files"
depth = cfg.retrieval.depth
assert depth <= min(z["ids"].shape[1] for z in npz)

run_dir = start_run(cfg, args.config)
ids, scores = rrf_fuse([z["ids"] for z in npz], depth=depth, c=cfg.retrieval.rrf_c)

# fusion-only latency (batch size 1)
ms = []
for i in range(min(args.n_latency, len(qids))):
    t = time.perf_counter()
    rrf_fuse([z["ids"][i:i + 1] for z in npz], depth=depth, c=cfg.retrieval.rrf_c)
    ms.append((time.perf_counter() - t) * 1000)
f50, f95 = float(np.percentile(ms, 50)), float(np.percentile(ms, 95))

# end-to-end latency approximated as the SUM of the components (run one after the other)
p50 = sum(m["latency_p50_ms"] for m in meta) + f50
p95 = sum(m["latency_p95_ms"] for m in meta) + f95
overlap = float(np.mean([len(set(a[:10]) & set(b[:10])) for a, b in zip(npz[0]["ids"], npz[1]["ids"])]))
print(f"fused {len(qids)} questions | RRF c={cfg.retrieval.rrf_c} | depth {depth}")
print(f"fusion latency p50={f50:.2f} ms p95={f95:.2f} ms | approx. end-to-end p50={p50:.1f} ms p95={p95:.1f} ms")
print(f"average overlap of the two top-10 lists: {overlap:.2f} chunks")

np.savez_compressed(run_dir / "retrieval.npz", qids=np.array(qids), ids=ids, scores=scores)
json.dump({
    "run_id": run_dir.name, "split": cfg.data.split,
    "query_variant": f"{meta[0]['backend']}:{meta[0]['query_variant']} + {meta[1]['backend']}:{meta[1]['query_variant']}",
    "backend": "rrf", "n_queries": len(qids), "depth": depth,
    "index_build_seconds": round(sum(m["index_build_seconds"] for m in meta), 3),
    "vectors_mb": round(sum(m["vectors_mb"] for m in meta), 1),   # dense vectors + BM25 index
    "latency_p50_ms": round(p50, 2), "latency_p95_ms": round(p95, 2), "fusion_p50_ms": round(f50, 3),
    "cross_check": None, "model": "bge-base-en-v1.5 + bm25s (RRF)", "model_revision": meta[0]["model_revision"],
    "rrf_c": cfg.retrieval.rrf_c, "fused_runs": [str(r) for r in runs],
    "chunks_sha256": meta[0]["chunks_sha256"], "created": datetime.utcnow().isoformat() + "Z",
}, open(run_dir / "retrieval_meta.json", "w", encoding="utf-8"), indent=2)

print("\nrun folder:", run_dir)
print("next: python scripts/evaluate_run.py --run", run_dir)