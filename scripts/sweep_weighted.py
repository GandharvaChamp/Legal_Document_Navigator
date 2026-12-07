"""A3 step 2: sweep the dense weight w in {0.0, ..., 1.0} on DEV, report the whole curve,
pick w by macro nDCG@10 (ties -> larger w, i.e. closer to plain dense), and write
configs/a3_hybrid_weighted.yaml with the chosen w.
    python scripts/sweep_weighted.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analysis_tools import paired
from config import load
from evaluation.aggregate import GROUPS, col, compute_per_query, summarize
from provenance import now_iso, write_json
from retrieval.weighted import weighted_fuse
from runs import latest_run, load_jsonl, load_split
from config import chunks_path

if __name__ == "__main__":
    base = load("configs/a2_hybrid_rrf.yaml")
    dense_run, bm25_run = latest_run("a0a_dense_instr", "dev"), latest_run("a1_bm25", "dev")
    d, b = np.load(dense_run / "retrieval.npz"), np.load(bm25_run / "retrieval.npz")
    queries = load_split("dev")
    assert list(d["qids"]) == list(b["qids"]) == [q["qid"] for q in queries]
    sources = np.array([q["source"] for q in queries])
    chunk_meta = [{"doc": c["doc"], "start": c["start"], "end": c["end"]}
                  for c in load_jsonl(chunks_path(base))]
    X0 = compute_per_query(queries, d["ids"], chunk_meta)
    j = col("ndcg", 10)

    rows = []
    for w in [round(x / 10, 1) for x in range(11)]:
        ids, _ = weighted_fuse(d["ids"], d["scores"], b["ids"], b["scores"], w, depth=100)
        X = compute_per_query(queries, ids, chunk_meta)
        S = summarize(X, sources, seed=base.seed)
        pc = paired(X0, X, sources, j, seed=base.seed)["macro"]
        row = {"w": w, "macro_ndcg@10": S["macro"][0][j], "lo": S["macro"][1][j], "hi": S["macro"][2][j],
               "macro_hit@10": S["macro"][0][col("hit", 10)],
               "diff_vs_a0a": pc[2], "diff_lo": pc[3], "diff_hi": pc[4]}
        row.update({f"{s}_ndcg@10": S[s][0][j] for s in GROUPS if s not in ("macro",)})
        rows.append({k: (round(float(v), 4) if k != "w" else v) for k, v in row.items()})
        print(f"w={w:.1f}  macro nDCG@10={row['macro_ndcg@10']:.4f}  vs A0a {pc[2]:+.4f} [{pc[3]:+.4f}, {pc[4]:+.4f}]")

    out = Path("analysis/a3_weight_curve.csv")
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    best = max(rows, key=lambda r: (r["macro_ndcg@10"], r["w"]))
    write_json("analysis/a3_choice.json", {"chosen_w": best["w"], "rule": "max dev macro nDCG@10, ties -> larger w",
                                           "dense_run": dense_run.as_posix(), "bm25_run": bm25_run.as_posix(),
                                           "curve": out.as_posix(), "created": now_iso()})
    raw = yaml.safe_load(open("configs/a2_hybrid_rrf.yaml", encoding="utf-8"))
    raw["run_name"] = "a3_hybrid_weighted"
    raw["retrieval"] = {"type": "hybrid_weighted", "top_k": 10, "depth": 100,
                        "fusion_weight": best["w"], "pool_runs": ["a0a_dense_instr", "a1_bm25"]}
    with open("configs/a3_hybrid_weighted.yaml", "w", encoding="utf-8") as f:
        f.write("# written by scripts/sweep_weighted.py from the DEV curve (analysis/a3_weight_curve.csv)\n")
        yaml.safe_dump(raw, f, sort_keys=False)
    print(f"\nchosen w = {best['w']} -> configs/a3_hybrid_weighted.yaml, curve -> {out}")
