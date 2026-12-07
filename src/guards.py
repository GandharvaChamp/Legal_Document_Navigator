"""Consistency guards: run name vs query variant, and the one-shot test lock."""
import csv
from pathlib import Path

from provenance import read_json, sha256_file

LOCK = Path("experiments/TEST_LOCK")
PLAN = Path("analysis/test_plan.md")
TEST_RUNS = Path("experiments/test_runs.csv")


def variant_consistent(run_name: str, variant: str) -> bool:
    """Tokens in the run name (plain, instr, question, full) must agree with the variant."""
    tokens = set(run_name.lower().split("_"))
    v = (variant or "").lower()
    if "plain" in tokens and not v.endswith("_plain"):
        return False
    if "instr" in tokens and not v.endswith("_instr"):
        return False
    if "question" in tokens and not v.startswith("question"):
        return False
    if "full" in tokens and not v.startswith("full"):
        return False
    return True


def check_variant(run_name: str, variant: str) -> None:
    if not variant_consistent(run_name, variant):
        raise ValueError(f"run name '{run_name}' disagrees with query variant '{variant}'")


def completed_test_runs(path=TEST_RUNS) -> set:
    if not Path(path).exists():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {r["run_name"] for r in csv.DictReader(f)}


def check_test_allowed(run_name: str, split: str, allow_test: bool,
                       lock=LOCK, plan=PLAN, test_runs=TEST_RUNS, stage="retrieval") -> None:
    """Refuse test unless --allow-test, the lock exists, the plan is unchanged, the run is
    pre-registered, and (for stage 'retrieval') it has not been run on test before."""
    if split != "test":
        return
    if not allow_test:
        raise SystemExit("split is 'test': pass --allow-test (only in step 8).")
    if not Path(lock).exists():
        raise SystemExit("experiments/TEST_LOCK missing: run scripts/make_test_plan.py --lock first.")
    lk = read_json(lock)
    if sha256_file(plan) != lk["plan_sha256"]:
        raise SystemExit("analysis/test_plan.md changed after the lock was created.")
    if run_name not in lk["runs"]:
        raise SystemExit(f"'{run_name}' is not in the pre-registered test plan {lk['runs']}.")
    if stage == "retrieval" and run_name in completed_test_runs(test_runs):
        raise SystemExit(f"'{run_name}' was already run on test (experiments/test_runs.csv).")
