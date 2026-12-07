"""Step 7: error-analysis packet for BEST on dev.
    python scripts/error_analysis.py export      # automatic classes + analysis/error_analysis.csv (50 rows)
    python scripts/error_analysis.py aggregate   # after the owner fills human_label -> taxonomy table
"""
import argparse
import collections
import csv
import random
import sys
import textwrap
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analysis_tools import classify_failure
from config import chunks_path, load
from evaluation.aggregate import load_per_query
from evaluation.retrieval_metrics import is_hit
from provenance import now_iso, read_json, write_json
from runs import latest_run, load_chunks, load_jsonl, load_split

TAXONOMY = ["retrieval miss", "ranking miss", "chunking/context fragmentation",
            "context overflow or lost in the middle", "generation hallucination", "wrong refusal",
            "wrong answer despite correct context", "ambiguous or bad question", "bad gold label"]
QUOTA = {"cuad": 15, "maud": 15, "contractnli": 10, "privacy_qa": 10}
CSV = Path("analysis/error_analysis.csv")
short = lambda s, w=700: textwrap.shorten(" ".join(s.split()), width=w, placeholder=" ...")


def export():
    best = read_json("analysis/best_config.json")["best"]
    run = latest_run(best, "dev")
    cfg = load(run / "config.yaml")
    chunks = load_chunks(chunks_path(cfg))
    by_doc = collections.defaultdict(list)
    for c in chunks:
        by_doc[c["doc"]].append(c)
    queries = load_split("dev")
    z = np.load(run / "retrieval.npz")
    qids, sources, X, names = load_per_query(run / "per_query_metrics.csv")
    assert qids == [q["qid"] for q in queries]
    H, D, H100 = names.index("hit@10"), names.index("doc_hit@10"), names.index("hit@100")
    labels = {}
    for i, q in enumerate(queries):
        lab = classify_failure(q["gold"], by_doc, X[i, H], X[i, D], X[i, H100])
        if lab:
            labels[q["qid"]] = lab
    counts = collections.Counter((q["source"], labels[q["qid"]]) for q in queries if q["qid"] in labels)
    total = collections.Counter(q["source"] for q in queries)
    write_json("analysis/error_classes_auto.json", {
        "run": run.as_posix(), "n_failed": len(labels), "n_questions": len(queries),
        "by_source": {s: {k[1]: v for k, v in counts.items() if k[0] == s} | {"n_questions": total[s]} for s in total},
        "precedence": "chunk fragmentation > wrong contract > ranking miss > retrieval miss", "created": now_iso()})
    gen = {}
    p = Path("experiments/llm_runs/R2__llm_dev_sample/answers.jsonl")
    if p.exists():
        gen = {a["qid"]: a["answer"] for a in load_jsonl(p)}
    r = random.Random(42)
    rows = []
    for src, n in QUOTA.items():
        pool = sorted((q for q in queries if q["source"] == src and q["qid"] in labels), key=lambda q: q["qid"])
        for q in r.sample(pool, min(n, len(pool))):
            i = qids.index(q["qid"])
            top = [chunks[int(c)] for c in z["ids"][i][:3]]
            row = {"qid": q["qid"], "source": src, "auto_label": labels[q["qid"]], "question": q["query"],
                   "gold_doc": q["gold"][0]["doc"], "gold_clause": short(" | ".join(g["answer"] for g in q["gold"]), 1500)}
            for k, c in enumerate(top, 1):
                flag = "HIT" if any(is_hit(c, g) for g in q["gold"]) else (
                    "same contract" if c["doc"] in {g["doc"] for g in q["gold"]} else "other contract")
                row[f"top{k}"] = f"[{flag}] {c['doc']} [{c['start']}:{c['end']}] {short(c['text'])}"
            row["generation_R2"] = gen.get(q["qid"], "")
            row["human_label"], row["notes"] = "", ""
            rows.append(row)
    with open(CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(labels)} failed questions classified; {len(rows)} rows -> {CSV}")
    print("human_label must be one of:", "; ".join(TAXONOMY))


def aggregate():
    with open(CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    bad = [r["qid"] for r in rows if r["human_label"].strip().lower() not in TAXONOMY]
    if bad:
        raise SystemExit(f"human_label missing/invalid for {len(bad)} rows (e.g. {bad[:5]})")
    c = collections.Counter((r["source"], r["human_label"].strip().lower()) for r in rows)
    agree = sum(r["auto_label"].replace("chunk fragmentation", "chunking/context fragmentation") ==
                r["human_label"].strip().lower() for r in rows)
    srcs = list(QUOTA)
    L = ["# Error taxonomy (human labels, 50 dev failures of BEST)", "",
         "| label | " + " | ".join(srcs) + " | total |", "|---|" + "---|" * (len(srcs) + 1)]
    for t in TAXONOMY:
        L.append(f"| {t} | " + " | ".join(str(c[(s, t)]) for s in srcs) + f" | {sum(c[(s, t)] for s in srcs)} |")
    L += ["", f"Automatic label equals human label for {agree} of {len(rows)} rows.", ""]
    Path("analysis/error_taxonomy.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "aggregate"])
    {"export": export, "aggregate": aggregate}[ap.parse_args().cmd]()
