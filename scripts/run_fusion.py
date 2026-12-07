"""Fuse two saved retrieval runs (no new searching): RRF (A2, A2w) or weighted scores (A3).
    python scripts/run_fusion.py --config configs/a2_hybrid_rrf.yaml [--runs <dense run> <bm25 run>]
Without --runs, the newest runs named in retrieval.pool_runs (same split) are used.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import chunks_path, load, set_seeds, start_run
from guards import check_test_allowed
from provenance import read_json, same_chunks
from retrieval.fusion import rrf_fuse
from retrieval.weighted import weighted_fuse
from runs import latest_run, load_split, save_run


def fuse(cfg, npz):
    r = cfg.retrieval
    if r.type == "hybrid_rrf":
        return lambda sl: rrf_fuse([z["ids"][sl] for z in npz], depth=r.depth, c=r.rrf_c,
                                   weights=r.rrf_weights)
    assert r.fusion_weight is not None, "hybrid_weighted needs retrieval.fusion_weight"
    return lambda sl: weighted_fuse(npz[0]["ids"][sl], npz[0]["scores"][sl], npz[1]["ids"][sl],
                                    npz[1]["scores"][sl], r.fusion_weight, depth=r.depth)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", nargs=2, default=None, help="dense run folder, then BM25 run folder")
    ap.add_argument("--n-latency", type=int, default=200)
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()

    cfg = load(args.config)
    check_test_allowed(cfg.run_name, cfg.data.split, args.allow_test)
    assert cfg.retrieval.type in ("hybrid_rrf", "hybrid_weighted")
    set_seeds(cfg.seed)

    runs = [Path(p) for p in args.runs] if args.runs else \
        [latest_run(n, cfg.data.split) for n in cfg.retrieval.pool_runs]
    npz = [np.load(r / "retrieval.npz") for r in runs]
    meta = [read_json(r / "retrieval_meta.json") for r in runs]
    qids = [q["qid"] for q in load_split(cfg.data.split)]
    for r, z, m in zip(runs, npz, meta):
        assert list(z["qids"]) == qids, f"{r}: questions differ from the {cfg.data.split} split"
        assert m["split"] == cfg.data.split, f"{r}: wrong split"
    assert same_chunks(meta[0], meta[1]), "the two runs use different chunk files"
    depth = cfg.retrieval.depth
    assert depth <= min(z["ids"].shape[1] for z in npz)

    run_dir = start_run(cfg, args.config)
    f = fuse(cfg, npz)
    ids, scores = f(slice(None))

    ms = []
    for i in range(min(args.n_latency, len(qids))):
        t = time.perf_counter()
        f(slice(i, i + 1))
        ms.append((time.perf_counter() - t) * 1000)
    f50, f95 = float(np.percentile(ms, 50)), float(np.percentile(ms, 95))
    # end-to-end latency approximated as the SUM of the components (run one after the other)
    p50 = sum(m["latency_p50_ms"] for m in meta) + f50
    p95 = sum(m["latency_p95_ms"] for m in meta) + f95
    print(f"fused {len(qids)} questions | {cfg.retrieval.type} | depth {depth}")
    print(f"fusion latency p50={f50:.2f} ms | approx. end-to-end p50={p50:.1f} ms p95={p95:.1f} ms")

    save_run(run_dir, qids, ids, scores, {
        "split": cfg.data.split,
        "query_variant": f"{meta[0]['backend']}:{meta[0]['query_variant']} + {meta[1]['backend']}:{meta[1]['query_variant']}",
        "backend": cfg.retrieval.type, "n_queries": len(qids), "depth": depth,
        "index_build_seconds": round(sum(m["index_build_seconds"] for m in meta), 3),
        "vectors_mb": round(sum(m["vectors_mb"] for m in meta), 1),
        "latency_p50_ms": round(p50, 2), "latency_p95_ms": round(p95, 2), "fusion_p50_ms": round(f50, 3),
        "cross_check": None, "model": f"{meta[0]['model']} + bm25s ({cfg.retrieval.type})",
        "model_revision": meta[0]["model_revision"], "rrf_c": cfg.retrieval.rrf_c,
        "rrf_weights": cfg.retrieval.rrf_weights, "fusion_weight": cfg.retrieval.fusion_weight,
        "fused_runs": [r.as_posix() for r in runs],
    }, chunks_path(cfg), cfg.seed)
