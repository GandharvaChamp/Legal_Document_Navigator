"""BM25 retrieval for one config: saves the top-`depth` chunks per question.
    python scripts/run_bm25.py --config configs/a1_bm25.yaml
"""
import argparse
import sys
import time
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import chunks_path, load, set_seeds, start_run
from guards import check_test_allowed
from retrieval.bm25 import build, search, time_single, tokenize_queries
from runs import load_chunks, load_split, save_run


def index_dir_for(cfg):
    ch, r = cfg.chunking, cfg.retrieval
    extra = (f"_sw{r.bm25_stopwords}" if r.bm25_stopwords else "") + \
            (f"_st{r.bm25_stemmer}" if r.bm25_stemmer else "")
    return Path("data/indexes") / f"bm25_{ch.method}_{ch.chunk_size}_{ch.overlap}_k1{r.bm25_k1}_b{r.bm25_b}{extra}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-latency", type=int, default=200)
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()

    cfg = load(args.config)
    check_test_allowed(cfg.run_name, cfg.data.split, args.allow_test)
    assert cfg.retrieval.type == "bm25", "this script runs BM25 only"
    set_seeds(cfg.seed)
    r = cfg.retrieval

    cpath = chunks_path(cfg)
    texts = [c["text"] for c in load_chunks(cpath)]
    run_dir = start_run(cfg, args.config)

    retriever, build_s = build(texts, r.bm25_k1, r.bm25_b, r.bm25_stopwords, r.bm25_stemmer)
    index_dir = index_dir_for(cfg)
    index_dir.parent.mkdir(parents=True, exist_ok=True)
    retriever.save(str(index_dir))
    index_mb = sum(p.stat().st_size for p in index_dir.rglob("*") if p.is_file()) / 1e6
    print(f"chunks: {len(texts)} | index build: {build_s:.1f}s | index on disk: {index_mb:.0f} MB")

    queries = load_split(cfg.data.split)
    qids = [q["qid"] for q in queries]
    qtok = tokenize_queries([q["query"] for q in queries], r.bm25_stopwords, r.bm25_stemmer)
    print("questions:", len(qids), "| mean query tokens:", round(sum(map(len, qtok)) / len(qtok), 1))

    t0 = time.perf_counter()
    ids, scores = search(retriever, qtok, k=r.depth)
    batch_s = time.perf_counter() - t0
    p50, p95 = time_single(retriever, qtok, n=args.n_latency, k=r.depth)
    print(f"batch search: {batch_s:.1f}s | single-question latency p50={p50:.1f} ms p95={p95:.1f} ms")
    print("zero-score results in the top 100 (share):", round(float((scores <= 0).mean()), 4))

    save_run(run_dir, qids, ids, scores, {
        "split": cfg.data.split, "query_variant": "full_text", "backend": "bm25s",
        "n_queries": len(qids), "depth": r.depth, "index_build_seconds": round(build_s, 3),
        "vectors_mb": round(index_mb, 1),            # for BM25 this is the index size on disk
        "batch_search_seconds": round(batch_s, 2), "latency_p50_ms": round(p50, 2),
        "latency_p95_ms": round(p95, 2), "cross_check": None,
        "model": "bm25s-lucene", "model_revision": version("bm25s"),
        "k1": r.bm25_k1, "b": r.bm25_b, "stopwords": r.bm25_stopwords, "stemmer": r.bm25_stemmer,
    }, cpath, cfg.seed)
