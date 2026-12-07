"""Step 9: analysis/hypotheses_vs_results.md from the frozen xlsx (read-only), the paired
comparisons named in analysis/hypothesis_map.yaml, and the verdicts recorded there.
    python scripts/hypotheses_table.py
The xlsx is never written. Measured numbers come from per_query_metrics.csv via the paired bootstrap.
"""
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compare_runs import compare
from runs import latest_run

XLSX = Path("analysis/answers_of_hypothesis.xlsx")
MAP = Path("analysis/hypothesis_map.yaml")


def read_predictions():
    from openpyxl import load_workbook
    wb = load_workbook(XLSX, read_only=True, data_only=True)
    out = {}
    for ws in wb.worksheets:
        for row in ws.iter_rows(values_only=True):
            cells = [str(c).strip() for c in row if c is not None and str(c).strip()]
            if cells and re.fullmatch(r"A\d+[a-z]?", cells[0]):
                out.setdefault(cells[0], " | ".join(cells[1:]))
    return out


if __name__ == "__main__":
    if not XLSX.exists():
        raise SystemExit(f"{XLSX} is missing: the owner must add the frozen hypotheses file.")
    preds = read_predictions()
    hmap = yaml.safe_load(open(MAP, encoding="utf-8"))
    L = ["# Frozen hypotheses vs results (dev unless stated)", "",
         "Predictions are copied verbatim from analysis/answers_of_hypothesis.xlsx (not edited).", "",
         "| id | prediction (as written) | comparison (B - A) | measured, macro (95% paired interval) | verdict |",
         "|---|---|---|---|---|"]
    for hid in sorted(set(preds) | set(hmap), key=lambda x: int(re.sub(r"\D", "", x) or 0)):
        h = hmap.get(hid, {})
        measured = []
        for comp in h.get("comparisons", []):
            try:
                a, b = latest_run(comp["a"], comp.get("split", "dev")), latest_run(comp["b"], comp.get("split", "dev"))
            except FileNotFoundError as e:
                measured.append(f"not run yet ({e})")
                continue
            for m in comp.get("metrics", ["hit", "ndcg"]):
                v = compare(a, b, 10, (m,))["metrics"][m]["macro"]
                measured.append(f"{comp['b']} - {comp['a']} {m}@10: {v['B']:.3f} vs {v['A']:.3f}, "
                                f"{v['diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] ({v['verdict']}) "
                                f"`{b.as_posix()}` vs `{a.as_posix()}`")
        comps = "; ".join(f"{c['b']} vs {c['a']}" for c in h.get("comparisons", [])) or "n/a"
        pred = preds.get(hid, "(not found in xlsx)").replace("|", "/").replace("\n", " ")
        L.append(f"| {hid} | {pred} | {comps} | {'<br>'.join(measured) or 'n/a'} | {h.get('verdict', 'pending')} |")
    Path("analysis/hypotheses_vs_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
