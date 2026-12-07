"""A9 realistic two-stage retrieval: stage 1 (title text only) picks m contracts, stage 2 ranks
their chunks with the question-only vector; lists shorter than depth are filled from A0a.
    python scripts/run_two_stage.py --config configs/a9a_twostage_m1.yaml
retrieval.stage1 = "chosen" reads analysis/stage1_choice.json (dev decision) and records it.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import chunks_path, embeddings_dir, load, set_seeds, start_run
from guards import check_test_allowed
from provenance import assert_chunks_match, read_json
from retrieval.dense import load_vectors
from retrieval.two_stage import parse_query, stage2
from runs import latest_run, load_chunks, load_split, rows_by_doc, save_run
from stage1_common import Stage1

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--allow-test", action="store_true")
ap.add_argument("--n-latency", type=int, default=100)
args = ap.parse_args()

cfg = load(args.config)
check_test_allowed(cfg.run_name, cfg.data.split, args.allow_test)
r = cfg.retrieval
assert r.type == "two_stage" and r.m_contracts >= 1
assert cfg.embedding.query_variant == "question_instr", "stage 2 uses the question-only vector"
set_seeds(cfg.seed)
choice = read_json("analysis/stage1_choice.json")
method = choice["chosen"] if r.stage1 == "chosen" else r.stage1
print(f"stage 1 method: {method} (dev choice final: {choice['final']}) | m = {r.m_contracts}")

emb = embeddings_dir(cfg)
man = read_json(emb / "manifest.json")
cpath = chunks_path(cfg)
assert_chunks_match(man, cpath)
chunks = load_chunks(cpath)
queries = load_split(cfg.data.split)
qids = [q["qid"] for q in queries]
parsed = [parse_query(q["query"]) for q in queries]       # query text only
titles = [t for t, _ in parsed]

pos = {q: i for i, q in enumerate(read_json(emb / "query_ids.json"))}
Q = np.load(emb / "query_vectors_question_instr.npy")[[pos[q] for q in qids]].astype(np.float32)
V = load_vectors(emb)
fill_run = latest_run(r.pool_runs[0], cfg.data.split)       # global A0a list = legitimate filler
fz = np.load(fill_run / "retrieval.npz")
assert list(fz["qids"]) == qids
fill_meta = read_json(fill_run / "retrieval_meta.json")

run_dir = start_run(cfg, args.config)
s1 = Stage1(cfg, chunks)
t0 = time.perf_counter()
rankings = s1.rank(method, titles)
s1_s = time.perf_counter() - t0
by_doc = rows_by_doc(chunks)
ids = np.empty((len(qids), r.depth), dtype=np.int32)
scores = np.empty((len(qids), r.depth), dtype=np.float32)
n_filled, s2_ms = 0, []
for i in range(len(qids)):
    t = time.perf_counter()
    top = rankings[i][:r.m_contracts]
    ids[i], scores[i] = stage2(Q[i], V, by_doc, top, fz["ids"][i], fz["scores"][i], r.depth)
    s2_ms.append((time.perf_counter() - t) * 1000)
    n_filled += sum(len(by_doc[d]) for d in top) < r.depth

p1_50, p1_95 = s1.time_single(method, titles, n=args.n_latency)
s2_50, s2_95 = float(np.percentile(s2_ms, 50)), float(np.percentile(s2_ms, 95))
# end-to-end = stage 1 + stage 2 + the global dense search used as the filler
p50 = p1_50 + s2_50 + fill_meta["latency_p50_ms"]
p95 = p1_95 + s2_95 + fill_meta["latency_p95_ms"]
print(f"stage 1 {s1_s:.1f}s total | lists filled from A0a: {n_filled}/{len(qids)} | "
      f"approx. latency p50={p50:.1f} ms p95={p95:.1f} ms")

save_run(run_dir, qids, ids, scores, {
    "split": cfg.data.split, "query_variant": "title->contracts; question_instr->chunks",
    "backend": "two_stage", "n_queries": len(qids), "depth": r.depth, "stage1_method": method,
    "stage1_choice_final": choice["final"], "m_contracts": r.m_contracts, "stage1_k": r.stage1_k,
    "n_filled_from_a0a": int(n_filled), "fill_run": fill_run.as_posix(),
    "index_build_seconds": fill_meta["index_build_seconds"], "vectors_mb": fill_meta["vectors_mb"],
    "latency_p50_ms": round(p50, 2), "latency_p95_ms": round(p95, 2),
    "stage1_p50_ms": round(p1_50, 2), "stage2_p50_ms": round(s2_50, 2), "cross_check": None,
    "model": f"{man['model']} + bm25s (two-stage)", "model_revision": man["model_revision"],
    "stage1_top10": {q: rk[:10] for q, rk in zip(qids, rankings)},
}, cpath, cfg.seed)
