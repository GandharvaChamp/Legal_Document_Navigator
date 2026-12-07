"""Step 8: write the pre-registered test plan, derive test configs, and create the lock.
    python scripts/make_test_plan.py            # writes analysis/test_plan.md + configs/test/
    python scripts/make_test_plan.py --lock     # after reviewing: creates experiments/TEST_LOCK
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from guards import LOCK, PLAN
from provenance import now_iso, read_json, sha256_file, write_json

SCRIPT = {"dense": "run_retrieval.py", "bm25": "run_bm25.py", "hybrid_rrf": "run_fusion.py",
          "hybrid_weighted": "run_fusion.py", "two_stage": "run_two_stage.py", "rerank": "import_rerank.py"}


def deps(name):
    """Runs a config is built on (pool/fill runs), resolved recursively, in run order."""
    c = yaml.safe_load(open(f"configs/{name}.yaml", encoding="utf-8"))
    out = []
    for p in c["retrieval"].get("pool_runs") or []:
        if p == "best_a9":
            p = read_json("analysis/a9_choice.json")["chosen"]
        out += [d for d in deps(p) if d not in out] + ([p] if p not in out else [])
    return out


def commands(name):
    c = yaml.safe_load(open(f"configs/test/{name}.yaml", encoding="utf-8"))
    t = c["retrieval"]["type"]
    cmd = []
    if t == "rerank":
        cmd += [f"python scripts/export_rerank_pairs.py --config configs/test/{name}.yaml --allow-test",
                "python scripts/gpu/score_pairs.py --pairs <printed pair folder>   # GPU"]
    cmd += [f"python scripts/{SCRIPT[t]} --config configs/test/{name}.yaml --allow-test",
            f"python scripts/evaluate_run.py --run <new run folder> --allow-test"]
    return cmd


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", action="store_true")
    args = ap.parse_args()
    if args.lock:
        assert PLAN.exists(), "write the plan first"
        assert not LOCK.exists(), "TEST_LOCK already exists; the test plan runs once"
        runs = [l.split("`")[1] for l in PLAN.read_text(encoding="utf-8").splitlines() if l.startswith("- run: `")]
        write_json(LOCK, {"plan_sha256": sha256_file(PLAN), "runs": runs, "created": now_iso()})
        print("locked:", runs)
        sys.exit()

    best = read_json("analysis/best_config.json")
    assert best["final"], "best_config is provisional (missing candidates); finish step 5 first"
    reported = ["a0a_dense_instr", "a1_bm25", "a2_hybrid_rrf", best["best"]] + \
               ([best["runner_up"]] if best["runner_up"] else [])
    order = []
    for n in reported:
        for d in deps(n) + [n]:
            if d not in order:
                order.append(d)
    Path("configs/test").mkdir(parents=True, exist_ok=True)
    for n in order:
        c = yaml.safe_load(open(f"configs/{n}.yaml", encoding="utf-8"))
        c["data"]["split"] = "test"
        with open(f"configs/test/{n}.yaml", "w", encoding="utf-8") as f:
            f.write(f"# derived from configs/{n}.yaml by make_test_plan.py; only data.split changed\n")
            yaml.safe_dump(c, f, sort_keys=False)
    L = ["# Pre-registered test plan (step 8)", "", f"Written: {now_iso()}", "",
         "Reported configurations: " + ", ".join(f"`{n}`" for n in reported),
         "Prerequisite runs (components of the reported ones, run in this order) are included below.",
         f"BEST = `{best['best']}` (analysis/best_config.md); runner-up = `{best['runner_up']}`.", "",
         "Analyses fixed in advance: per-source, macro and pooled tables with 95% stratified bootstrap "
         "intervals; paired comparisons BEST vs A0a and A2 vs A0a; any_overlap re-score of A0a and BEST. "
         "No design change after seeing test results. Each run executes once (TEST_LOCK + test_runs.csv).", "",
         "## Runs in execution order", ""]
    for n in order:
        L.append(f"- run: `{n}` (config sha256 {sha256_file(f'configs/test/{n}.yaml')[:16]})")
        L += [f"    - `{c}`" for c in commands(n)]
    L += ["", "## Afterwards", "", "- `python scripts/test_report.py`"]
    PLAN.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("\nreview the plan, then: python scripts/make_test_plan.py --lock")
