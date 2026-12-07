"""Paired bootstrap comparison of two runs on the same split: difference = B - A.
    python scripts/compare_runs.py <run A> <run B> --k 10 [--out analysis/comparisons/x.json]
Run arguments may be folders or run names (newest dev run with that name, or --split).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analysis_tools import paired, verdict
from evaluation.aggregate import load_per_query
from provenance import now_iso, write_json
from runs import latest_run


def resolve(x, split):
    p = Path(x)
    return p if p.is_dir() else latest_run(x, split)


def compare(run_a, run_b, k=10, metrics=("recall", "hit", "mrr", "ndcg", "precision", "doc_hit"),
            boot=1000, seed=42, rule_suffix=""):
    qa, sa, XA, na = load_per_query(Path(run_a) / f"per_query_metrics{rule_suffix}.csv")
    qb, sb, XB, nb = load_per_query(Path(run_b) / f"per_query_metrics{rule_suffix}.csv")
    assert qa == qb and na == nb and (sa == sb).all(), "runs are not on the same questions"
    out = {"A": Path(run_a).as_posix(), "B": Path(run_b).as_posix(), "k": k, "boot": boot,
           "seed": seed, "created": now_iso(), "metrics": {}}
    for m in metrics:
        res = paired(XA, XB, sa, na.index(f"{m}@{k}"), n_boot=boot, seed=seed)
        out["metrics"][m] = {g: dict(zip(["A", "B", "diff", "lo", "hi"], v)) | {"verdict": verdict(v[3], v[4])}
                             for g, v in res.items()}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--metrics", default="recall,hit,mrr,ndcg,precision,doc_hit")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--rule", default="half_shorter", choices=["half_shorter", "any_overlap"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    a, b = resolve(args.run_a, args.split), resolve(args.run_b, args.split)
    sfx = "" if args.rule == "half_shorter" else f"_{args.rule}"
    res = compare(a, b, args.k, args.metrics.split(","), args.boot, args.seed, sfx)
    print(f"A = {a}\nB = {b}\ndifference = B - A, 95% paired bootstrap, k={args.k}, rule={args.rule}")
    for m, groups in res["metrics"].items():
        print(f"\n--- {m}@{args.k} ---")
        print(f"{'group':<13}{'A':>8}{'B':>8}{'diff':>9}   {'95% interval':<20}verdict")
        for g, v in groups.items():
            print(f"{g:<13}{v['A']:>8.3f}{v['B']:>8.3f}{v['diff']:>+9.3f}   "
                  f"[{v['lo']:+.3f}, {v['hi']:+.3f}]".ljust(56) + v["verdict"])
    if args.out:
        res["rule"] = args.rule
        write_json(args.out, res)
        print("\nsaved", args.out)
