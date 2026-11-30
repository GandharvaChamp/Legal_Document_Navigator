"""A7 oracle runs: search only inside the CORRECT contract. Diagnostic only.
    python scripts/run_oracle.py --config configs/a7a_oracle_full.yaml
"""
import argparse
import collections
import hashlib
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from config import chunks_path, embeddings_dir, load, set_seeds, start_run
from ingestion.loader import source_of
from retrieval.dense import DenseIndex, load_vectors
from retrieval.oracle import oracle_list, rand_scores


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--allow-test", action="store_true")
args = ap.parse_args()

cfg = load(args.config)
if cfg.data.split == "test" and not args.allow_test:
    sys.exit("split is 'test'. The test set is opened only in Phase 6 (pass --allow-test then).")
assert cfg.retrieval.type in ("oracle_dense", "oracle_random")
set_seeds(cfg.seed)
depth = cfg.retrieval.depth
print("=" * 70)
print(f"ORACLE RUN ({cfg.retrieval.type}): uses the answer key. Diagnostic only, never a system result.")
print("=" * 70)

emb_dir = embeddings_dir(cfg)
man = json.load(open(emb_dir / "manifest.json", encoding="utf-8"))
cpath = chunks_path(cfg)
assert sha256(cpath) == man["chunks_sha256"], "chunk file differs from the embedded one"

qids_all = json.load(open(emb_dir / "query_ids.json", encoding="utf-8"))
pos = {q: i for i, q in enumerate(qids_all)}
queries = [json.loads(l) for l in open(Path("data/processed") / f"{cfg.data.split}.jsonl", encoding="utf-8")]
qids = [q["qid"] for q in queries]
rows = [pos[q] for q in qids]
variant = cfg.embedding.query_variant
Q_rank = np.load(emb_dir / f"query_vectors_{variant}.npy")[rows].astype(np.float32)
Q_fill = np.load(emb_dir / "query_vectors_full_instr.npy")[rows].astype(np.float32)

run_dir = start_run(cfg, args.config)

# chunk rows of every contract
rows_by_doc = collections.defaultdict(list)
with open(cpath, encoding="utf-8") as f:
    for line in f:
        c = json.loads(line)
        rows_by_doc[c["doc"]].append(c["cid"])
rows_by_doc = {d: np.asarray(r, dtype=np.int64) for d, r in rows_by_doc.items()}

V = load_vectors(emb_dir)
index = DenseIndex(V, "auto")
t0 = time.perf_counter()
fill_ids, fill_sc = index.search(Q_fill, k=depth)          # global ranking, used only as filler

ids = np.empty((len(queries), depth), dtype=np.int32)
scores = np.empty((len(queries), depth), dtype=np.float32)
n_rows = collections.defaultdict(list)
for i, q in enumerate(queries):
    gold_docs = sorted({g["doc"] for g in q["gold"]})
    R = np.concatenate([rows_by_doc[d] for d in gold_docs])
    if cfg.retrieval.type == "oracle_dense":
        cand_scores = V[R] @ Q_rank[i]
    else:
        cand_scores = rand_scores(len(R), cfg.seed, i)
    ids[i], scores[i] = oracle_list(R, cand_scores, fill_ids[i], fill_sc[i], depth)
    n_rows[q["source"]].append(len(R))
elapsed = time.perf_counter() - t0

print(f"\nchunks in the correct contract(s), per source: {'source':<12}{'median':>8}{'<10':>8}{'<100':>8}")
for s in ["privacy_qa", "contractnli", "cuad", "maud"]:
    v = n_rows.get(s)
    if v:
        a = np.asarray(v)
        print(f"{'':<47}{s:<12}{statistics.median(v):>8.0f}{(a < 10).mean():>8.2f}{(a < 100).mean():>8.2f}")
print("(<10 and <100 are the shares of questions whose contract has fewer chunks than that;")
print(" for those, a top-10 or top-100 list covers the whole contract, so hit rates are trivially high)")
print(f"\nsearched {len(queries)} questions in {elapsed:.1f}s | variant: "
      f"{variant if cfg.retrieval.type == 'oracle_dense' else 'random order'}")

np.savez_compressed(run_dir / "retrieval.npz", qids=np.array(qids), ids=ids, scores=scores)
json.dump({
    "run_id": run_dir.name, "split": cfg.data.split, "oracle": True,
    "query_variant": variant if cfg.retrieval.type == "oracle_dense" else "random",
    "backend": "oracle", "n_queries": len(qids), "depth": depth,
    "index_build_seconds": 0.0, "vectors_mb": round(V.nbytes / 1e6, 1),
    "batch_search_seconds": round(elapsed, 2), "latency_p50_ms": None, "latency_p95_ms": None,
    "cross_check": None, "model": f"{man['model']} (ORACLE: {cfg.retrieval.type})",
    "model_revision": man["model_revision"], "chunks_sha256": man["chunks_sha256"],
    "created": datetime.utcnow().isoformat() + "Z",
}, open(run_dir / "retrieval_meta.json", "w", encoding="utf-8"), indent=2)

print("\nrun folder:", run_dir)
print("next: python scripts/evaluate_run.py --run", run_dir)