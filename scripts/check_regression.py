"""Step 1 regression check: newest A0a, A1, A2 dev runs vs the ORIGINAL logged rows of
experiments/experiment_table.csv (the earliest valid row per run_name). Tolerance 0.003.
    python scripts/check_regression.py
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from guards import variant_consistent
from provenance import now_iso, read_json, write_json
from runs import latest_run

NAMES = ["a0a_dense_instr", "a1_bm25", "a2_hybrid_rrf"]
METRICS = ["recall", "hit", "precision", "mrr", "ndcg", "doc_hit"]
SRC = ["privacy_qa", "contractnli", "cuad", "maud"]
TOL = 0.003

if __name__ == "__main__":
    with open("experiments/experiment_table.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "dev"
                and (r["retrieval"] != "dense" or variant_consistent(r["run_name"], r["query_variant"]))]
    report, ok = {}, True
    for n in NAMES:
        ref = next(r for r in sorted(rows, key=lambda r: r["run_id"]) if r["run_name"] == n)
        run = latest_run(n, "dev")
        if run.name == ref["run_id"]:
            raise SystemExit(f"{n}: newest run IS the reference row; re-run it first")
        S = read_json(run / "summary.json")
        checks = {f"macro_{m}@10": (float(ref[f"macro_{m}@10"]), S["macro"][f"{m}@10"][0]) for m in METRICS}
        checks |= {f"pooled_{m}@10": (float(ref[f"pooled_{m}@10"]), S["pooled"][f"{m}@10"][0]) for m in METRICS}
        checks |= {f"{s}_recall@10": (float(ref[f"{s}_recall@10"]), S[s]["recall@10"][0]) for s in SRC}
        res = {k: {"reference": a, "new": round(b, 4), "abs_diff": round(abs(a - b), 4), "ok": abs(a - b) <= TOL}
               for k, (a, b) in checks.items()}
        passed = all(v["ok"] for v in res.values())
        ok &= passed
        report[n] = {"reference_run_id": ref["run_id"], "new_run": run.as_posix(), "passed": passed, "checks": res}
        print(f"{n:<18} {'PASS' if passed else 'FAIL'}  (max |diff| {max(v['abs_diff'] for v in res.values()):.4f})")
        for k, v in res.items():
            if not v["ok"]:
                print(f"   {k}: reference {v['reference']} new {v['new']}")
    write_json("analysis/regression_check.json", {"tolerance": TOL, "all_passed": ok, "runs": report, "created": now_iso()})
    if not ok:
        raise SystemExit("REGRESSION FAILED: investigate before building anything (brief section 2).")
