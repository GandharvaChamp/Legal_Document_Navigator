"""Do two retrievers find the clause for the SAME questions?
    python scripts/complementarity.py <run A> <run B> --fused <run F> --ks 10 100 --names dense bm25
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, "src")
from evaluation.aggregate import load_per_query
from evaluation.complementarity import ORDER, group_means, table

ap = argparse.ArgumentParser()
ap.add_argument("run_a")
ap.add_argument("run_b")
ap.add_argument("--fused", default=None)
ap.add_argument("--ks", nargs="+", type=int, default=[10, 100])
ap.add_argument("--names", nargs=2, default=["A", "B"])
args = ap.parse_args()

qa, sa, XA, na = load_per_query(Path(args.run_a) / "per_query_metrics.csv")
qb, sb, XB, nb = load_per_query(Path(args.run_b) / "per_query_metrics.csv")
assert qa == qb and (sa == sb).all(), "runs are not on the same questions"
XF = None
if args.fused:
    qf, sf, XF, nf = load_per_query(Path(args.fused) / "per_query_metrics.csv")
    assert qf == qa, "fused run is not on the same questions"

A, B = args.names
for k in args.ks:
    j = na.index(f"hit@{k}")
    a, b = XA[:, j] > 0.5, XB[:, j] > 0.5
    T = table(a, b, sa)
    F = group_means(XF[:, nf.index(f"hit@{k}")], sa) if XF is not None else None
    print(f"\n=== share of questions whose clause is in the top {k} (hit@{k}) ===")
    head = f"{'group':<13}{'both':>8}{A + ' only':>10}{B + ' only':>10}{'neither':>9}{'either':>9}"
    print(head + (f"{'fused':>8}{'fused/either':>14}" if F else ""))
    for g in [g for g in ORDER if g in T]:
        both, a_only, b_only, neither = T[g]
        either = 1 - neither
        line = f"{g:<13}{both:>8.3f}{a_only:>10.3f}{b_only:>10.3f}{neither:>9.3f}{either:>9.3f}"
        if F:
            line += f"{F[g]:>8.3f}{(F[g] / either if either > 0 else float('nan')):>14.2f}"
        print(line)