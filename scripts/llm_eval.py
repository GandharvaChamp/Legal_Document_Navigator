"""Step 6: judge calibration and paired LLM comparisons.
    python scripts/llm_eval.py calibration --round 1     # writes analysis/judge_calibration.csv
    python scripts/llm_eval.py agreement --round 1       # after the owner fills human_label
    python scripts/llm_eval.py compare --sample llm_test_sample   # R2 vs R1 vs R0 paired
"""
import argparse
import csv
import os
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analysis_tools import cohen_kappa, verdict
from evaluation.aggregate import summarize
from provenance import now_iso, read_json, write_json
from runs import load_jsonl

LABELS = ("correct", "partial", "incorrect", "abstained")
OUT = Path("experiments/llm_runs_FAKE" if os.environ.get("RAG_FAKE_LLM") == "1" else "experiments/llm_runs")


def calib_path(rnd):
    return Path("analysis/judge_calibration.csv" if rnd == 1 else f"analysis/judge_calibration_round{rnd}.csv")


def calibration(rnd, n=30):
    used = set()
    for k in range(1, rnd):
        with open(calib_path(k), newline="", encoding="utf-8") as f:
            used |= {(r["run"], r["qid"]) for r in csv.DictReader(f)}
    gold = {q["qid"]: "\n---\n".join(g["answer"] for g in q["gold"])
            for q in load_jsonl("data/processed/llm_dev_sample.jsonl")}
    pool = [(name, a) for name in ("R1", "R2") for a in load_jsonl(OUT / f"{name}__llm_dev_sample" / "answers.jsonl")
            if (name, a["qid"]) not in used]
    if len(pool) < n:
        print(f"WARNING: only {len(pool)} unused dev-sample answers available (wanted {n})")
    picked = random.Random(42 + rnd).sample(pool, min(n, len(pool)))
    with open(calib_path(rnd), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "run", "qid", "question", "gold_clause", "retrieved_context", "answer",
                    "human_label", "human_notes"])
        for i, (name, a) in enumerate(picked, 1):
            w.writerow([i, name, a["qid"], a["question"], gold[a["qid"]], a["context"], a["answer"], "", ""])
    print(f"wrote {calib_path(rnd)} ({len(picked)} items, judge labels NOT included). human_label must be one of {LABELS}")


def agreement(rnd):
    with open(calib_path(rnd), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    empty = [r["item_id"] for r in rows if r["human_label"].strip().lower() not in LABELS]
    if empty:
        raise SystemExit(f"human_label missing/invalid for items {empty}; labels: {LABELS}")
    judge = {}
    for name in ("R1", "R2"):
        for j in load_jsonl(OUT / f"{name}__llm_dev_sample" / "judgments.jsonl"):
            judge[(name, j["qid"])] = (j["parsed"] or {}).get("correctness", "unparsed")
    h = [r["human_label"].strip().lower() for r in rows]
    m = [judge[(r["run"], r["qid"])] for r in rows]
    po, kappa = cohen_kappa(h, m)
    res = {"round": rnd, "n": len(rows), "agreement": po, "cohen_kappa": kappa,
           "passes_0.6": kappa >= 0.6, "confusion": {f"{a}|{b}": sum(1 for x, y in zip(h, m) if (x, y) == (a, b))
                                                    for a in LABELS for b in set(m)},
           "created": now_iso()}
    write_json(f"analysis/judge_agreement_round{rnd}.json", res)
    print(res)
    if kappa < 0.6:
        print("kappa < 0.6: revise the rubric on dev data only, rerun the judge on dev, then calibration --round",
              rnd + 1, "(at most two rounds)")


def compare(sample):
    S = {n: read_json(OUT / f"{n}__{sample}" / "summary.json") for n in ("R0", "R1", "R2")
         if (OUT / f"{n}__{sample}" / "summary.json").exists()}
    res = {}
    for a, b in (("R1", "R2"), ("R0", "R1"), ("R0", "R2")):
        if a not in S or b not in S:
            continue
        qa, qb = S[a]["per_question"], S[b]["per_question"]
        qs = sorted(set(qa) & set(qb))
        src = [q.split("-")[0] for q in qs]
        for m in ("correctness", "relevance"):
            D = np.array([[qb[q][m] - qa[q][m]] for q in qs])
            T = summarize(D, src)
            res[f"{b}-{a}:{m}"] = {g: {"diff": float(T[g][0][0]), "lo": float(T[g][1][0]), "hi": float(T[g][2][0]),
                                       "verdict": verdict(T[g][1][0], T[g][2][0])} for g in T}
            print(f"{b} - {a} {m:<12} macro {T['macro'][0][0]:+.3f} [{T['macro'][1][0]:+.3f}, {T['macro'][2][0]:+.3f}]")
    write_json(f"analysis/llm_paired_{sample}.json", res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibration", "agreement", "compare"])
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--sample", default="llm_test_sample")
    a = ap.parse_args()
    {"calibration": lambda: calibration(a.round), "agreement": lambda: agreement(a.round),
     "compare": lambda: compare(a.sample)}[a.cmd]()
