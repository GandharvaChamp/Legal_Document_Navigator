"""Score a saved retrieval run with the hit rule, bootstrap intervals and logging.
    python scripts/evaluate_run.py --run experiments/runs/<run_id> [--rule any_overlap]
Dev runs append one row to experiments/experiment_table.csv; test runs (step 8) append to
experiments/test_runs.csv instead. --rule any_overlap is the robustness re-score: it writes
per_query_metrics_any_overlap.csv and summary_any_overlap.json and logs no table row.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from config import ORACLE_TYPES, chunks_path, load
from evaluation.aggregate import (METRICS, SOURCES, col, column_names, compute_per_query,
                                  print_summary, save_per_query, summarize)
from guards import TEST_RUNS, check_test_allowed, check_variant
from provenance import now_iso, read_json, sha256_file, write_json
from runs import load_jsonl, load_split

TABLE = Path("experiments/experiment_table.csv")


def table_row(run_dir, rc, meta, summary, n, boot):
    row = {
        "run_id": run_dir.name, "run_name": rc["run_name"], "split": rc["data"]["split"],
        "n_queries": n, "retrieval": rc["retrieval"]["type"],
        "rerank": rc["rerank"]["enabled"], "query_variant": meta["query_variant"],
        "model": meta["model"],
        "chunking": f'{rc["chunking"]["method"]}_{rc["chunking"]["chunk_size"]}_{rc["chunking"]["overlap"]}',
        "depth": meta["depth"], "seed": rc["seed"], "boot": boot,
        "latency_p50_ms": meta["latency_p50_ms"], "latency_p95_ms": meta["latency_p95_ms"],
        "index_build_seconds": meta["index_build_seconds"], "vectors_mb": meta["vectors_mb"],
        "macro_recall@100": round(float(summary["macro"][0][col("recall", 100)]), 4),
    }
    for m in METRICS:
        j = col(m, 10)
        p, lo, hi = summary["macro"]
        row[f"macro_{m}@10"], row[f"macro_{m}@10_lo"], row[f"macro_{m}@10_hi"] = (
            round(float(p[j]), 4), round(float(lo[j]), 4), round(float(hi[j]), 4))
        row[f"pooled_{m}@10"] = round(float(summary["pooled"][0][j]), 4)
    for s in SOURCES:
        row[f"{s}_recall@10"] = round(float(summary[s][0][col("recall", 10)]), 4)
    row["macro_hit@100"] = round(float(summary["macro"][0][col("hit", 100)]), 4)
    row["oracle"] = rc["retrieval"]["type"] in ORACLE_TYPES
    row["chunks_sha256_normalized"] = meta.get("chunks_sha256_normalized", "")
    return row


def append_row(path, row):
    """Append; if the file has an older header, rewrite it with the new columns (blank-filled)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, fields = [], list(row)
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            old = rd.fieldnames or []
            rows = list(rd)
        fields = old + [k for k in row if k not in old]
    rows.append({k: row.get(k, "") for k in fields})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--rule", default="half_shorter", choices=["half_shorter", "any_overlap"])
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.run)
    rc = read_json(run_dir / "config_resolved.json")
    meta = read_json(run_dir / "retrieval_meta.json")
    split = rc["data"]["split"]
    check_test_allowed(rc["run_name"], split, args.allow_test, stage="eval")
    if rc["retrieval"]["type"] in ("dense", "oracle_dense"):
        check_variant(rc["run_name"], meta["query_variant"])

    queries = load_split(split)
    npz = np.load(run_dir / "retrieval.npz")
    assert list(npz["qids"]) == [q["qid"] for q in queries], "saved results do not match the split file"
    cfg = load(run_dir / "config.yaml")
    chunk_meta = [{"doc": c["doc"], "start": c["start"], "end": c["end"]}
                  for c in load_jsonl(chunks_path(cfg))]
    print("chunks loaded:", len(chunk_meta), "| questions:", len(queries), "| rule:", args.rule)

    X = compute_per_query(queries, npz["ids"], chunk_meta, rule=args.rule)
    sources = [q["source"] for q in queries]
    sfx = "" if args.rule == "half_shorter" else f"_{args.rule}"
    save_per_query(run_dir / f"per_query_metrics{sfx}.csv", [q["qid"] for q in queries], sources, X)
    summary = summarize(X, sources, n_boot=args.boot, seed=rc["seed"])
    print_summary(summary, k=10)
    names = column_names()
    write_json(run_dir / f"summary{sfx}.json",
               {g: {n: [float(summary[g][0][j]), float(summary[g][1][j]), float(summary[g][2][j])]
                    for j, n in enumerate(names)} for g in summary})

    if args.rule != "half_shorter":
        print("robustness re-score saved (no table row)")
    elif split == "test":
        row = table_row(run_dir, rc, meta, summary, len(queries), args.boot)
        row["evaluated"] = now_iso()
        row["plan_sha256"] = read_json("experiments/TEST_LOCK")["plan_sha256"]
        row["per_query_sha256"] = sha256_file(run_dir / "per_query_metrics.csv")
        append_row(TEST_RUNS, row)
        print("\nlogged to", TEST_RUNS)
    else:
        append_row(TABLE, table_row(run_dir, rc, meta, summary, len(queries), args.boot))
        print("\nlogged to", TABLE)
