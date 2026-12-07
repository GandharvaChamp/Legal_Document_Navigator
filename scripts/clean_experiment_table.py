"""Step 1: back up experiments/experiment_table.csv and drop rows whose run name disagrees
with the logged query variant (e.g. a0b_dense_plain logged with full_instr).
    python scripts/clean_experiment_table.py
"""
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from guards import variant_consistent
from provenance import now_iso

TABLE = Path("experiments/experiment_table.csv")


def invalid(row):
    if row["retrieval"] not in ("dense", "oracle_dense"):
        return None
    if not variant_consistent(row["run_name"], row["query_variant"]):
        return f"run_name '{row['run_name']}' vs query_variant '{row['query_variant']}'"
    return None


if __name__ == "__main__":
    with open(TABLE, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        fields, rows = rd.fieldnames, list(rd)
    bad = [(r, invalid(r)) for r in rows if invalid(r)]
    if not bad:
        print("no invalid rows")
        sys.exit(0)
    stamp = now_iso()[:19].replace(":", "").replace("-", "")
    backup = TABLE.with_name(f"experiment_table.backup_{stamp}.csv")
    shutil.copy(TABLE, backup)
    with open(TABLE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(r for r in rows if not invalid(r))
    log = Path("experiments/removed_rows.csv")
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["removed_at", "run_id", "reason", "backup"])
        for r, why in bad:
            w.writerow([stamp, r["run_id"], why, backup.name])
    for r, why in bad:
        print("removed", r["run_id"], "-", why)
    print("backup:", backup)
