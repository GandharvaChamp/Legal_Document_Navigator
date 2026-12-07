"""A9 stage 1 on DEV: contract accuracy (top-1, top-3) per source and macro for
S1a_max, S1a_sum3 (BM25 on the title), S1b (dense title vectors, if present) and S1c (RRF of
S1a and S1b). Writes analysis/stage1_accuracy.csv and analysis/stage1_choice.json.
    python scripts/run_stage1.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import chunks_path, load
from evaluation.aggregate import summarize
from provenance import now_iso, write_json
from retrieval.two_stage import contract_accuracy, parse_query
from runs import load_chunks, load_split
from stage1_common import ORDER, Stage1, choose

if __name__ == "__main__":
    cfg = load("configs/a9a_twostage_m1.yaml")
    assert cfg.data.split == "dev"
    chunks = load_chunks(chunks_path(cfg))
    queries = load_split("dev")
    titles = [parse_query(q["query"])[0] for q in queries]      # query text only
    s1 = Stage1(cfg, chunks)
    missing = [m for m in ORDER if not s1.available(m)]
    if missing:
        print("not available (need title vectors from scripts/gpu/embed.py --what titles):", missing)

    gold = [{g["doc"] for g in q["gold"]} for q in queries]      # scoring only, after ranking
    sources = [q["source"] for q in queries]
    rows, macro = [], {}
    for m in [m for m in ORDER if m not in missing]:
        if m == "S1c":
            s1.s1a_kept = choose({k: v for k, v in macro.items() if k.startswith("S1a")})[1]
        r = s1.rank(m, titles)
        acc = contract_accuracy(r, gold, ks=(1, 3))
        X = np.stack([acc[1], acc[3]], axis=1)
        S = summarize(X, sources, seed=cfg.seed)
        for g in ("macro", "pooled", "privacy_qa", "contractnli", "cuad", "maud"):
            rows.append({"method": m, "group": g,
                         "top1": round(float(S[g][0][0]), 4), "top1_lo": round(float(S[g][1][0]), 4),
                         "top1_hi": round(float(S[g][2][0]), 4), "top3": round(float(S[g][0][1]), 4),
                         "top3_lo": round(float(S[g][1][1]), 4), "top3_hi": round(float(S[g][2][1]), 4)})
        macro[m] = float(S["macro"][0][0])
        print(f"{m:<9} macro top-1 {S['macro'][0][0]:.3f}  top-3 {S['macro'][0][1]:.3f}  | " +
              "  ".join(f"{s} {S[s][0][0]:.3f}" for s in ("privacy_qa", "contractnli", "cuad", "maud")))

    Path("analysis").mkdir(exist_ok=True)
    with open("analysis/stage1_accuracy.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    chosen, s1a = choose(macro)
    write_json("analysis/stage1_choice.json", {
        "chosen": chosen, "s1a_kept": s1a, "macro_top1": macro, "missing_methods": missing,
        "rule": "S1a: keep max or sum3 by macro top-1; then best macro top-1 among S1a/S1b/S1c; ties -> simpler",
        "final": not missing, "created": now_iso()})
    print(f"\nchosen stage-1 method: {chosen}" + ("" if not missing else "  (PROVISIONAL: S1b/S1c missing)"))
