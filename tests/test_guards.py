import csv
import json
import sys

import pytest

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from guards import check_test_allowed, check_variant, variant_consistent
from provenance import sha256_file


@pytest.mark.parametrize("name,variant,ok", [
    ("a0a_dense_instr", "full_instr", True),
    ("a0b_dense_plain", "full_plain", True),
    ("a0b_dense_plain", "full_instr", False),          # the invalid row in experiment_table.csv
    ("a0a_dense_instr", "full_plain", False),
    ("a7b_oracle_question", "question_instr", True),
    ("a7a_oracle_full", "question_instr", False),
    ("a0e_dense_e5_full", "full_e5", True),
    ("a1_bm25", "full_text", True),
])
def test_variant_consistency(name, variant, ok):
    assert variant_consistent(name, variant) is ok


def test_check_variant_raises():
    with pytest.raises(ValueError):
        check_variant("a0b_dense_plain", "full_instr")


def test_clean_table_flags_the_mislabeled_row():
    from clean_experiment_table import invalid
    with open("experiments/experiment_table.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    bad = [r["run_id"] for r in rows if invalid(r)]
    assert all("a0b_dense_plain" in b for b in bad)


def make_lock(tmp_path, runs):
    plan = tmp_path / "plan.md"
    plan.write_text("plan", encoding="utf-8")
    lock = tmp_path / "LOCK"
    lock.write_text(json.dumps({"plan_sha256": sha256_file(plan), "runs": runs}), encoding="utf-8")
    return dict(lock=lock, plan=plan, test_runs=tmp_path / "test_runs.csv")


def test_dev_is_always_allowed(tmp_path):
    check_test_allowed("x", "dev", False, lock=tmp_path / "none", plan=tmp_path / "none")


def test_test_needs_flag_lock_and_plan_membership(tmp_path):
    p = make_lock(tmp_path, ["a0a_dense_instr"])
    with pytest.raises(SystemExit):
        check_test_allowed("a0a_dense_instr", "test", False, **p)
    with pytest.raises(SystemExit):
        check_test_allowed("a0a_dense_instr", "test", True, lock=tmp_path / "missing", plan=p["plan"])
    with pytest.raises(SystemExit):
        check_test_allowed("a4_rerank_dense", "test", True, **p)
    check_test_allowed("a0a_dense_instr", "test", True, **p)


def test_changed_plan_and_second_run_are_refused(tmp_path):
    p = make_lock(tmp_path, ["a0a_dense_instr"])
    with open(p["test_runs"], "w", newline="", encoding="utf-8") as f:
        f.write("run_name\na0a_dense_instr\n")
    with pytest.raises(SystemExit):
        check_test_allowed("a0a_dense_instr", "test", True, **p)
    check_test_allowed("a0a_dense_instr", "test", True, stage="eval", **p)
    p["plan"].write_text("edited", encoding="utf-8")
    with pytest.raises(SystemExit):
        check_test_allowed("a0a_dense_instr", "test", True, stage="eval", **p)
