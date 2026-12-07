"""Step 6: generation + LLM judge for R0 (no retrieval), R1 (A0a top-5), R2 (BEST top-5).
    python scripts/run_llm.py --name R2 --sample llm_dev_sample
    python scripts/run_llm.py --name R1 --sample llm_test_sample      # after TEST_LOCK + freeze
    python scripts/run_llm.py --name P --sample llm_dev_sample --probes 40   # P2 unanswerable probes
Resumable: answers/judgments already written are skipped; every call is cached by
sha256(model + prompt). Exit code 3 = daily token cap reached (rerun later to continue).
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import chunks_path, load
from evaluation.aggregate import summarize
from generation.context import build_context, context_recall_precision
from generation.llm_client import DailyCapReached, GroqRunner, fake_post
from generation.prompts import CORRECTNESS, LEVEL, NOT_FOUND, gen_messages, judge_messages, parse_judge, prompt_version
from provenance import now_iso, read_json, write_json
from runs import latest_run, load_chunks, load_jsonl

OUT = Path("experiments/llm_runs")


def retrieval_run(name, split):
    if name == "R1":
        return latest_run("a0a_dense_instr", split)
    if name in ("R2",):
        return latest_run(read_json("analysis/best_config.json")["best"], split)
    if name == "P":
        return latest_run("a0a_dense_instr", split)
    return None


def append(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def done(path):
    return {r["qid"] for r in load_jsonl(path)} if Path(path).exists() else set()


def probe_items(n, seed=42):
    """Dev questions (outside llm_dev_sample) paired with A0a top-5 chunks of a question about a
    DIFFERENT contract: the correct behaviour is to abstain."""
    dev = load_jsonl("data/processed/dev.jsonl")
    sample = {q["qid"] for q in load_jsonl("data/processed/llm_dev_sample.jsonl")}
    pool = [q for q in dev if q["qid"] not in sample]
    r = random.Random(seed)
    picked = r.sample(pool, n)
    out = []
    for q in picked:
        docs = {g["doc"] for g in q["gold"]}
        other = r.choice([x for x in pool if not ({g["doc"] for g in x["gold"]} & docs)])
        out.append((q, other["qid"]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, choices=["R0", "R1", "R2", "P"])
    ap.add_argument("--sample", required=True, choices=["llm_dev_sample", "llm_test_sample"])
    ap.add_argument("--probes", type=int, default=0)
    ap.add_argument("--stage", default="both", choices=["generate", "judge", "both"])
    args = ap.parse_args()
    llm = yaml.safe_load(open("configs/llm.yaml", encoding="utf-8"))
    split = "test" if args.sample == "llm_test_sample" else "dev"
    if split == "test":
        assert Path("experiments/TEST_LOCK").exists(), "test sample needs the step-8 TEST_LOCK"
        assert llm.get("frozen") and llm["prompt_version"] == prompt_version(), "freeze prompt + judge first"
    assert args.name != "P" or (args.probes and split == "dev"), "probes: --probes N on llm_dev_sample"

    out = OUT / f"{args.name}__{args.sample}"
    out.mkdir(parents=True, exist_ok=True)
    cfg = load("configs/a0a_dense_instr.yaml")
    chunks = load_chunks(chunks_path(cfg))
    run = retrieval_run(args.name, split)
    top = {}
    if run:
        z = np.load(run / "retrieval.npz")
        top = {q: [int(c) for c in row[:llm["context_top_k"]]] for q, row in zip(z["qids"], z["ids"])}
    if args.name == "P":
        items = [(q, top[o]) for q, o in probe_items(args.probes)]
    else:
        items = [(q, top.get(q["qid"])) for q in load_jsonl(f"data/processed/{args.sample}.jsonl")]

    fake = os.environ.get("RAG_FAKE_LLM") == "1"
    if fake:
        print("RAG_FAKE_LLM=1: OFFLINE SMOKE TEST WITH CANNED REPLIES (not a result)")
        out = Path("experiments/llm_runs_FAKE") / out.name
        out.mkdir(parents=True, exist_ok=True)
    kw = dict(post=fake_post, cache_dir="data/cache/llm_FAKE", log_path="data/cache/llm_FAKE/calls.jsonl") if fake else {}
    G = GroqRunner(llm["generator"]["id"], daily_token_cap=llm["daily_token_cap"]["generator"],
                   temperature=llm["temperature"], max_tokens=llm["max_output_tokens"], **kw)
    J = GroqRunner(llm["judge"]["id"], daily_token_cap=llm["daily_token_cap"]["judge"],
                   temperature=0, max_tokens=llm["judge_max_output_tokens"], **kw)
    ans_p, jud_p = out / "answers.jsonl", out / "judgments.jsonl"
    try:
        if args.stage in ("generate", "both"):
            have = done(ans_p)
            for q, cids in items:
                if q["qid"] in have:
                    continue
                ctx_chunks = [chunks[c] for c in cids] if cids is not None else None
                ctx_text, blocks = build_context(ctx_chunks, llm["context_max_tokens"]) if ctx_chunks else (None, [])
                r = G.chat(gen_messages(q["query"], ctx_text))
                row = {"qid": q["qid"], "source": q["source"], "question": q["query"], "context_cids": cids,
                       "context": ctx_text, "n_blocks": len(blocks), "answer": r["text"],
                       "abstained": NOT_FOUND in r["text"].upper(), "usage": r["usage"],
                       "latency_ms": r["latency_ms"], "cached": r["cached"], "model": G.model}
                if ctx_chunks and args.name != "P":
                    row["context_recall@5"], row["context_precision@5"] = context_recall_precision(ctx_chunks, q["gold"])
                append(ans_p, row)
        if args.stage in ("judge", "both"):
            have = done(jud_p)
            gold = {q["qid"]: "\n---\n".join(g["answer"] for g in q["gold"]) for q, _ in items}
            for a in load_jsonl(ans_p):
                if a["qid"] in have:
                    continue
                r = J.chat(judge_messages(a["question"], gold[a["qid"]], a["context"], a["answer"]))
                append(jud_p, {"qid": a["qid"], "source": a["source"], "parsed": parse_judge(r["text"]),
                               "raw": r["text"], "usage": r["usage"], "latency_ms": r["latency_ms"],
                               "cached": r["cached"], "model": J.model})
    except DailyCapReached as e:
        print("STOPPED:", e)
        sys.exit(3)

    A = {a["qid"]: a for a in load_jsonl(ans_p)}
    Jd = {j["qid"]: j for j in load_jsonl(jud_p)} if jud_p.exists() else {}
    qs = [q["qid"] for q, _ in items if q["qid"] in A and q["qid"] in Jd]
    bad = [q for q in qs if Jd[q]["parsed"] is None]
    cols = ["correctness", "faithfulness", "relevance", "abstained"]
    X = np.array([[CORRECTNESS[Jd[q]["parsed"]["correctness"]] if Jd[q]["parsed"] else 0.0,
                   LEVEL.get((Jd[q]["parsed"] or {}).get("faithfulness"), np.nan),
                   LEVEL.get((Jd[q]["parsed"] or {}).get("relevance"), 0.0),
                   float(A[q]["abstained"])] for q in qs])
    src = [A[q]["source"] for q in qs]
    summ = {}
    for i, c in enumerate(cols):
        if c == "faithfulness" and args.name == "R0":
            continue
        S = summarize(np.nan_to_num(X[:, [i]]), src)
        summ[c] = {g: [float(S[g][0][0]), float(S[g][1][0]), float(S[g][2][0])] for g in S}
    tok = [(A[q]["usage"].get("total_tokens") or 0) + (Jd[q]["usage"].get("total_tokens") or 0) for q in qs]
    lat = [A[q]["latency_ms"] for q in qs if not A[q]["cached"]]
    if any("context_recall@5" in A[q] for q in qs):
        for c in ("context_recall@5", "context_precision@5"):
            S = summarize(np.array([[A[q][c]] for q in qs]), src)
            summ[c] = {g: [float(S[g][0][0]), float(S[g][1][0]), float(S[g][2][0])] for g in S}
    write_json(out / "summary.json", {
        "name": args.name, "sample": args.sample, "retrieval_run": run.as_posix() if run else None,
        "n": len(qs), "unparsed_judgments": len(bad), "generator": G.model, "judge": J.model,
        "prompt_version": prompt_version(), "metrics": summ,
        "tokens_per_question_mean": float(np.mean(tok)) if tok else None,
        "gen_latency_ms_p50": float(np.percentile(lat, 50)) if lat else None,
        "gen_latency_ms_p95": float(np.percentile(lat, 95)) if lat else None,
        "per_question": {q: {c: (None if np.isnan(X[k, i]) else float(X[k, i])) for i, c in enumerate(cols)}
                         for k, q in enumerate(qs)},
        "created": now_iso()})
    print(f"{args.name} on {args.sample}: n={len(qs)} | " +
          " | ".join(f"{c} {v['macro'][0]:.3f}" for c, v in summ.items()))
