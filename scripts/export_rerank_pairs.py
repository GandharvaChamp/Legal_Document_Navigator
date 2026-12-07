"""Export (query text, chunk text) pairs of a pool run for GPU cross-encoder scoring.
    python scripts/export_rerank_pairs.py --config configs/a4_rerank_dense.yaml [--top-n 100]
Writes data/rerank/<pool run_name>__<query_text>__<split>__N<top_n>/pairs.jsonl + pairs_meta.json.
A pair set with a larger N can serve configs with a smaller N (e.g. A6 uses one N=100 export).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import chunks_path, load
from guards import check_test_allowed
from provenance import now_iso, sha256_file, write_json
from retrieval.rerank import build_pairs
from retrieval.two_stage import parse_query
from runs import latest_run, load_chunks, load_split


def pool_name(cfg):
    p = cfg.retrieval.pool_runs[0]
    if p == "best_a9":
        from provenance import read_json
        p = read_json("analysis/a9_choice.json")["chosen"]
    return p


def set_dir(pool, query_text, split, n):
    return Path("data/rerank") / f"{pool}__{query_text}__{split}__N{n}"


def query_texts(queries, mode):
    return [q["query"] if mode == "full" else parse_query(q["query"])[1] for q in queries]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--top-n", type=int, default=None)
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()
    cfg = load(args.config)
    check_test_allowed(cfg.run_name, cfg.data.split, args.allow_test)
    n = args.top_n or cfg.rerank.top_n
    pool = pool_name(cfg)
    run = latest_run(pool, cfg.data.split)
    z = np.load(run / "retrieval.npz")
    queries = load_split(cfg.data.split)
    assert list(z["qids"]) == [q["qid"] for q in queries]
    texts = [c["text"] for c in load_chunks(chunks_path(cfg))]
    rows = build_pairs(list(z["qids"]), z["ids"], query_texts(queries, cfg.rerank.query_text), texts, n)
    out = set_dir(pool, cfg.rerank.query_text, cfg.data.split, n)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pairs.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_json(out / "pairs_meta.json", {
        "pool_run": run.as_posix(), "pool_run_name": pool, "query_text": cfg.rerank.query_text,
        "split": cfg.data.split, "top_n": n, "n_queries": len(queries), "n_pairs": len(rows),
        "pairs_sha256": sha256_file(out / "pairs.jsonl"), "created": now_iso()})
    print(f"{len(rows)} pairs -> {out}\nnext (GPU): python scripts/gpu/score_pairs.py --pairs {out}")
