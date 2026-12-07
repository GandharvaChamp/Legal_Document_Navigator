"""Step 8 report: test tables (per source, macro, pooled, 95% intervals), paired comparisons
BEST vs A0a and A2 vs A0a, any_overlap robustness re-score of A0a and BEST.
    python scripts/test_report.py
(Run `python scripts/evaluate_run.py --run <test run> --rule any_overlap --allow-test` for A0a and
BEST first; this script refuses if those files are missing.)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compare_runs import compare
from provenance import read_json, write_json
from runs import latest_run

GROUPS = ["privacy_qa", "contractnli", "cuad", "maud", "macro", "pooled"]
METRICS = ["recall@10", "hit@10", "mrr@10", "ndcg@10", "doc_hit@10", "hit@100"]

if __name__ == "__main__":
    lock = read_json("experiments/TEST_LOCK")
    best = read_json("analysis/best_config.json")["best"]
    runs = {n: latest_run(n, "test") for n in lock["runs"]}
    L = ["# Test results (single pre-registered run)", "", f"Plan hash: `{lock['plan_sha256']}`", ""]
    out = {"runs": {n: d.as_posix() for n, d in runs.items()}, "tables": {}, "paired": {}}
    for n, d in runs.items():
        S = read_json(d / "summary.json")
        out["tables"][n] = {g: {m: S[g][m] for m in METRICS} for g in GROUPS}
        L += [f"## {n}  (`{d.as_posix()}`)", "", "| group | " + " | ".join(METRICS) + " |",
              "|---|" + "---|" * len(METRICS)]
        for g in GROUPS:
            L.append(f"| {g} | " + " | ".join(f"{S[g][m][0]:.3f} [{S[g][m][1]:.3f}, {S[g][m][2]:.3f}]"
                                            for m in METRICS) + " |")
        L.append("")
    pairs = [("a0a_dense_instr", best, ""), ("a0a_dense_instr", "a2_hybrid_rrf", ""),
             ("a0a_dense_instr", best, "_any_overlap")]
    L += ["## Paired comparisons (B - A, 95% paired bootstrap, k=10)", "",
          "| A | B | rule | metric | group | diff | interval | verdict |", "|---|---|---|---|---|---|---|---|"]
    for a, b, sfx in pairs:
        if a == b:
            continue
        for x in (a, b):
            if sfx and not (runs[x] / f"per_query_metrics{sfx}.csv").exists():
                raise SystemExit(f"missing any_overlap re-score for {x}")
        res = compare(runs[a], runs[b], 10, ("hit", "ndcg", "recall", "mrr"), rule_suffix=sfx)
        out["paired"][f"{b}_vs_{a}{sfx}"] = res
        for m, gs in res["metrics"].items():
            for g in ("macro", "pooled", "privacy_qa", "contractnli", "cuad", "maud"):
                v = gs[g]
                L.append(f"| {a} | {b} | {sfx.strip('_') or 'half_shorter'} | {m} | {g} | {v['diff']:+.3f} | "
                         f"[{v['lo']:+.3f}, {v['hi']:+.3f}] | {v['verdict']} |")
    for n in ("a0a_dense_instr", best):
        p = runs[n] / "summary_any_overlap.json"
        if p.exists():
            S = read_json(p)
            out["tables"][f"{n}_any_overlap"] = {g: {m: S[g][m] for m in METRICS} for g in GROUPS}
    write_json("analysis/test_results.json", out)
    Path("analysis/test_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
