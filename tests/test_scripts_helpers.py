import csv
import sys

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from evaluate_run import append_row
from stage1_common import choose


def test_append_row_migrates_old_header(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("run_id,a\nr1,1\n", encoding="utf-8")
    append_row(p, {"run_id": "r2", "a": 2, "b": 3})
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows == [{"run_id": "r1", "a": "1", "b": ""}, {"run_id": "r2", "a": "2", "b": "3"}]


def test_stage1_choice_rule():
    assert choose({"S1a_max": 0.5, "S1a_sum3": 0.6}) == ("S1a_sum3", "S1a_sum3")
    assert choose({"S1a_max": 0.6, "S1a_sum3": 0.6, "S1b": 0.6, "S1c": 0.6}) == ("S1a_max", "S1a_max")
    assert choose({"S1a_max": 0.5, "S1a_sum3": 0.4, "S1b": 0.7, "S1c": 0.65})[0] == "S1b"
