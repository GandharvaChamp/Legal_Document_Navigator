"""A9 reporting: "gap closed" = (A9 - A0a) / (A7b - A0a) per source and macro with a bootstrap
interval (same resamples for all three runs), plus the dev choice of m.
    python scripts/gap_closed.py --a9 a9a_twostage_m1 a9b_twostage_m3 --choose
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluation.aggregate import GROUPS, bootstrap, load_per_query
from provenance import now_iso, write_json
from retrieval.two_stage import gap_closed
from runs import latest_run

ap = argparse.ArgumentParser()
ap.add_argument("--a9", nargs="+", required=True)
ap.add_argument("--a0", default="a0a_dense_instr")
ap.add_argument("--a7", default="a7b_oracle_question")
ap.add_argument("--choose", action="store_true", help="write analysis/a9_choice.json (dev only)")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

load = lambda n: load_per_query(latest_run(n, "dev") / "per_query_metrics.csv")
q0, s0, X0, names = load(args.a0)
q7, _, X7, _ = load(args.a7)
assert q0 == q7
p0, b0 = bootstrap(X0, s0, seed=args.seed)
p7, b7 = bootstrap(X7, s0, seed=args.seed)
rows, macro_ndcg = [], {}
for name in args.a9:
    q9, _, X9, _ = load(name)
    assert q9 == q0
    p9, b9 = bootstrap(X9, s0, seed=args.seed)
    for metric in ("hit@10", "ndcg@10"):
        j = names.index(metric)
        for g in GROUPS:
            pt, lo, hi = gap_closed(b9[g][:, j], b0[g][:, j], b7[g][:, j], p9[g][j], p0[g][j], p7[g][j])
            rows.append({"run": name, "metric": metric, "group": g, "a0a": round(float(p0[g][j]), 4),
                         "a9": round(float(p9[g][j]), 4), "a7b": round(float(p7[g][j]), 4),
                         "gap_closed": round(float(pt), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)})
    macro_ndcg[name] = float(p9["macro"][names.index("ndcg@10")])
for r in rows:
    if r["group"] == "macro":
        print(f"{r['run']:<22}{r['metric']:<9} A0a {r['a0a']:.3f}  A9 {r['a9']:.3f}  A7b {r['a7b']:.3f}  "
              f"gap closed {r['gap_closed']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]")
Path("analysis").mkdir(exist_ok=True)
with open("analysis/a9_gap_closed.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
if args.choose:
    best = max(args.a9, key=lambda n: (macro_ndcg[n], -args.a9.index(n)))   # ties -> first (m=1)
    write_json("analysis/a9_choice.json", {"chosen": best, "macro_ndcg@10": macro_ndcg,
                                           "rule": "max dev macro nDCG@10; ties -> smaller m",
                                           "created": now_iso()})
    print("chosen A9 variant:", best)
