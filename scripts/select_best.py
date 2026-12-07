"""Step 5: choose BEST on dev with the pre-written rule; save analysis/best_config.md + .json.
    python scripts/select_best.py
Rule (fixed before looking at the table): highest macro nDCG@10; if several candidates are
within noise of the top one (paired 95% interval of the difference includes zero), take the
simplest, then the fastest. Complexity: dense < BM25 < hybrid < two-stage, + reranker.
Oracle runs are never candidates.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analysis_tools import COMPLEXITY, choose_best, paired
from config import ORACLE_TYPES
from evaluation.aggregate import load_per_query
from provenance import now_iso, read_json, write_json
from runs import latest_run

RULE = __doc__.split("Rule (fixed before looking at the table): ")[1].split("\n\"\"\"")[0].strip()


def candidates():
    names = ["a0a_dense_instr", "a2_hybrid_rrf", "a3_hybrid_weighted"]
    ch = Path("analysis/a9_choice.json")
    names.append(read_json(ch)["chosen"] if ch.exists() else "a9a_twostage_m1")
    return names + ["a4_rerank_dense", "a4q_rerank_dense_qonly", "a5_rerank_hybrid",
                    "a10_rerank_twostage_qonly"]


def complexity(rc, meta):
    t = rc["retrieval"]["type"]
    if t != "rerank":
        return COMPLEXITY[t]
    pool = read_json(Path(meta["pool_run"]) / "config_resolved.json")
    return 10 + COMPLEXITY[pool["retrieval"]["type"]]


if __name__ == "__main__":
    found, missing = {}, []
    for n in candidates():
        try:
            found[n] = latest_run(n, "dev")
        except FileNotFoundError:
            missing.append(n)
    assert found, "no candidate runs on dev yet"
    data = {}
    for n, d in found.items():
        rc, meta = read_json(d / "config_resolved.json"), read_json(d / "retrieval_meta.json")
        assert rc["retrieval"]["type"] not in ORACLE_TYPES
        q, s, X, names = load_per_query(d / "per_query_metrics.csv")
        data[n] = dict(run=d, rc=rc, meta=meta, q=q, s=s, X=X, names=names)
    j = data[next(iter(data))]["names"].index("ndcg@10")
    macro = {n: paired(v["X"], v["X"], v["s"], j)["macro"][1] for n, v in data.items()}
    top = max(macro, key=macro.get)
    cands = []
    for n, v in data.items():
        assert v["q"] == data[top]["q"]
        a, b, diff, lo, hi = paired(data[top]["X"], v["X"], v["s"], j)["macro"]
        cands.append({"name": n, "complexity": complexity(v["rc"], v["meta"]),
                      "latency": v["meta"].get("latency_p50_ms"), "macro": b,
                      "diff_vs_top": diff, "diff_lo_vs_top": lo, "diff_hi_vs_top": hi,
                      "run": v["run"].as_posix(), "config": f"configs/{n}.yaml"})
    best, top_c, tied = choose_best(cands)
    runner_up = top_c["name"] if top_c["name"] != best["name"] else None
    final = not missing
    write_json("analysis/best_config.json", {"best": best["name"], "runner_up": runner_up,
                                             "final": final, "missing_candidates": missing,
                                             "candidates": cands, "rule": RULE, "created": now_iso()})
    lines = ["# Best configuration on dev (step 5)", "", "## Rule (written before the table)", "", RULE, "",
             f"Status: {'FINAL' if final else 'PROVISIONAL, missing candidate runs: ' + ', '.join(missing)}", "",
             "## Candidates (dev, macro nDCG@10; difference vs the top candidate, 95% paired bootstrap)", "",
             "| candidate | complexity | p50 latency ms | macro nDCG@10 | diff vs top | 95% interval | within noise of top | run |",
             "|---|---|---|---|---|---|---|---|"]
    for c in sorted(cands, key=lambda c: -c["macro"]):
        noise = "top" if c["name"] == top_c["name"] else ("yes" if c in tied else "no")
        lat = f"{c['latency']:.1f}" if c["latency"] is not None else "n/a"
        lines.append(f"| {c['name']} | {c['complexity']} | {lat} | {c['macro']:.4f} | {c['diff_vs_top']:+.4f} | "
                     f"[{c['diff_lo_vs_top']:+.4f}, {c['diff_hi_vs_top']:+.4f}] | {noise} | `{c['run']}` |")
    lines += ["", "## Decision", "", f"BEST = **{best['name']}** (`{best['run']}`)",
              f"Runner-up for the test plan: {runner_up or 'none (BEST is also the top scorer)'}", ""]
    Path("analysis/best_config.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
