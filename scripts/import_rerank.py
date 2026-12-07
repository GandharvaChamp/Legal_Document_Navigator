"""Turn GPU cross-encoder scores into a reranking run (A4, A4q, A5, A6, A10).
    python scripts/import_rerank.py --config configs/a4_rerank_dense.yaml
Finds the smallest exported pair set with N >= top_n for the same pool/query text/split.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import chunks_path, load, set_seeds, start_run
from guards import check_test_allowed
from provenance import read_json, sha256_file
from retrieval.rerank import apply_rerank
from runs import load_jsonl, load_split, save_run
from export_rerank_pairs import pool_name


def find_set(pool, qt, split, n):
    cands = []
    for d in Path("data/rerank").glob(f"{pool}__{qt}__{split}__N*"):
        N = int(d.name.rsplit("N", 1)[1])
        if N >= n and (d / "scores.jsonl").exists():
            cands.append((N, d))
    if not cands:
        raise SystemExit(f"no scored pair set for {pool}/{qt}/{split} with N >= {n}; "
                         "export pairs and run scripts/gpu/score_pairs.py first")
    return min(cands)[1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()
    cfg = load(args.config)
    check_test_allowed(cfg.run_name, cfg.data.split, args.allow_test)
    assert cfg.retrieval.type == "rerank" and cfg.rerank.enabled
    set_seeds(cfg.seed)
    n = cfg.rerank.top_n
    d = find_set(pool_name(cfg), cfg.rerank.query_text, cfg.data.split, n)
    pm, sm = read_json(d / "pairs_meta.json"), read_json(d / "scores_meta.json")
    assert sm["pairs_sha256"] == pm["pairs_sha256"] == sha256_file(d / "pairs.jsonl"), "pairs changed after scoring"
    assert sm["model"] == cfg.rerank.model, f"scored with {sm['model']}, config says {cfg.rerank.model}"
    pairs = {r["pair_id"]: (r["qid"], r["cid"]) for r in load_jsonl(d / "pairs.jsonl")}
    pair_score = {pairs[r["pair_id"]]: float(r["score"]) for r in load_jsonl(d / "scores.jsonl")}
    assert len(pair_score) == len(pairs), "some pairs have no score"

    pool = Path(pm["pool_run"])
    z = np.load(pool / "retrieval.npz")
    pmeta = read_json(pool / "retrieval_meta.json")
    qids = [q["qid"] for q in load_split(cfg.data.split)]
    assert list(z["qids"]) == qids
    run_dir = start_run(cfg, args.config)
    ids, scores = apply_rerank(qids, z["ids"], z["scores"], pair_score, n)

    per_pair = sm["ms_per_pair"]
    q_lat = sm.get("ms_per_query_by_n", {}).get(str(n))
    p50 = pmeta["latency_p50_ms"] + (q_lat["p50"] if q_lat else per_pair * n)
    p95 = pmeta["latency_p95_ms"] + (q_lat["p95"] if q_lat else per_pair * n)
    save_run(run_dir, qids, ids, scores, {
        "split": cfg.data.split, "query_variant": f"pool:{pmeta['query_variant']}; rerank:{cfg.rerank.query_text}",
        "backend": "rerank", "n_queries": len(qids), "depth": z["ids"].shape[1], "top_n": n,
        "pool_run": pool.as_posix(), "pair_set": d.as_posix(), "pairs_scored_per_query": n,
        "index_build_seconds": pmeta["index_build_seconds"], "vectors_mb": pmeta["vectors_mb"],
        "latency_p50_ms": round(p50, 2), "latency_p95_ms": round(p95, 2),
        "rerank_ms_per_pair": per_pair, "rerank_ms_per_query": q_lat, "reranker": sm,
        "cross_check": None, "model": f"{pmeta['model']} + {sm['model']}",
        "model_revision": {"pool": pmeta["model_revision"], "reranker": sm["model_revision"]},
        "note": "ranks 1..top_n carry reranker scores; ranks > top_n keep the pool's order and scores",
    }, chunks_path(cfg), cfg.seed)
