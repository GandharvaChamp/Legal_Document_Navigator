"""End-to-end smoke test of every script on a SYNTHETIC mini corpus (no real data, no GPU,
no API). It copies the repo into a temp folder, fabricates data/ there and runs the pipeline
through steps 1-5, 7 and 8 with subprocesses. The numbers it produces are meaningless; the
test only proves that the scripts run, guard correctly and write the promised files.
"""
import hashlib
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chunking.chunker import make_chunks

WORDS = [f"w{i}" for i in range(400)]
SOURCES = {"privacy_qa": 2, "contractnli": 3, "cuad": 4, "maud": 4}
DIM = 64


def emb(text):
    v = np.zeros(DIM, dtype=np.float32)
    for t in text.lower().replace(";", " ").replace("?", " ").split():
        v[int(hashlib.md5(t.encode()).hexdigest(), 16) % DIM] += 1
    return v / (np.linalg.norm(v) or 1)


def fabricate(root: Path):
    r = random.Random(0)
    docs, titles = {}, {}
    for src, n in SOURCES.items():
        for i in range(n):
            key = f"{src}/Company{src}{i} Agreement.txt"
            docs[key] = " ".join(r.choice(WORDS) for _ in range(1800))
            titles[key] = f"the Agreement between Company{src}{i} Inc and Partner{i} LLC"
    chunks = make_chunks(docs, 512, 64)
    proc = root / "data/processed"
    proc.mkdir(parents=True)
    with open(proc / "chunks_recursive_512_64.jsonl", "w", encoding="utf-8", newline="\r\n") as f:  # Windows CRLF
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    queries = []
    for key, text in docs.items():
        src = key.split("/")[0]
        for j in range(6):
            s = r.randrange(0, len(text) - 400)
            e = s + r.randrange(80, 300)
            q = f"Consider {titles[key]}; what about {' '.join(text[s:e].split()[1:6])}?"
            queries.append({"qid": f"{src}-{len(queries)}", "source": src, "query": q,
                            "gold": [{"doc": key, "start": s, "end": e, "answer": text[s:e]}]})
    dev = [q for i, q in enumerate(queries) if i % 2 == 0]
    test = [q for i, q in enumerate(queries) if i % 2 == 1]
    for name, rows in [("dev", dev), ("test", test), ("llm_dev_sample", dev[::3]), ("llm_test_sample", test[::3])]:
        with open(proc / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for q in rows:
                f.write(json.dumps(q) + "\n")
    with open(proc / "queries_for_embedding.jsonl", "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps({"qid": q["qid"], "query": q["query"], "question": q["query"].split("; ", 1)[1]}) + "\n")
    E = root / "data/embeddings/bge-base-en-v1.5"
    E.mkdir(parents=True)
    np.save(E / "chunk_vectors.npy", np.stack([emb(c["text"]) for c in chunks]).astype(np.float16))
    np.save(E / "chunk_ids.npy", np.arange(len(chunks)))
    full = np.stack([emb(q["query"]) for q in queries])
    ques = np.stack([emb(q["query"].split("; ", 1)[1]) for q in queries])
    for name, M in [("full_instr", full), ("full_plain", full), ("question_instr", ques), ("question_plain", ques)]:
        np.save(E / f"query_vectors_{name}.npy", M.astype(np.float16))
    json.dump([q["qid"] for q in queries], open(E / "query_ids.json", "w", encoding="utf-8"))
    raw = (proc / "chunks_recursive_512_64.jsonl").read_bytes()
    json.dump({"model": "BAAI/bge-base-en-v1.5", "model_revision": "synthetic", "dim": DIM,
               "chunks_sha256": hashlib.sha256(raw).hexdigest(),       # old-style field only (CRLF)
               "queries_sha256": hashlib.sha256((proc / "queries_for_embedding.jsonl").read_bytes()).hexdigest(),
               "query_variants": ["full_instr", "full_plain", "question_instr", "question_plain"]},
              open(E / "manifest.json", "w", encoding="utf-8"))
    uniq = sorted(set(titles.values()))
    np.save(E / "title_vectors_instr.npy", np.stack([emb(t) for t in uniq]).astype(np.float16))
    json.dump(uniq, open(E / "title_ids.json", "w", encoding="utf-8"))
    # LF copy of the chunk file must still verify against the CRLF manifest
    (proc / "chunks_recursive_512_64.jsonl").write_bytes(raw.replace(b"\r\n", b"\n"))
    return chunks


def fake_scores(set_dir: Path):
    """Stand-in for scripts/gpu/score_pairs.py: token-overlap scores, same file contract."""
    pm = json.load(open(set_dir / "pairs_meta.json", encoding="utf-8"))
    with open(set_dir / "pairs.jsonl", encoding="utf-8") as f, \
            open(set_dir / "scores.jsonl", "w", encoding="utf-8") as g:
        for line in f:
            p = json.loads(line)
            s = len(set(p["query"].split()) & set(p["passage"].split()))
            g.write(json.dumps({"pair_id": p["pair_id"], "score": float(s)}) + "\n")
    json.dump({"model": "BAAI/bge-reranker-base", "model_revision": "synthetic", "pairs_sha256": pm["pairs_sha256"],
               "ms_per_pair": 0.5, "ms_per_query_by_n": {"20": {"p50": 10, "p95": 12}, "50": {"p50": 25, "p95": 30},
                                                         "100": {"p50": 50, "p95": 60}}},
              open(set_dir / "scores_meta.json", "w", encoding="utf-8"))


@pytest.fixture(scope="module")
def proj(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    for d in ("src", "scripts", "configs", "experiments"):
        shutil.copytree(ROOT / d, root / d, ignore=shutil.ignore_patterns("__pycache__", "runs", "TEST_LOCK", "test"))
    (root / "analysis").mkdir()
    shutil.copy(ROOT / "analysis/hypothesis_map.yaml", root / "analysis/hypothesis_map.yaml")
    fabricate(root)
    return root


def run(root, *args, ok=True):
    p = subprocess.run([sys.executable, *args], cwd=root, capture_output=True, text=True, timeout=600)
    if ok:
        assert p.returncode == 0, f"{args}\nSTDOUT\n{p.stdout[-3000:]}\nSTDERR\n{p.stderr[-3000:]}"
    return p


def newest(root, name):
    return sorted((root / "experiments/runs").glob(f"*_{name}"))[-1]


def ev(root, name, *extra):
    run(root, "scripts/evaluate_run.py", "--run", str(newest(root, name)), *extra)


def llm_smoke(R):
    import os
    import csv as _csv
    import yaml
    yaml.safe_dump({"generator": {"id": "fake-gen", "family": "A"}, "judge": {"id": "fake-judge", "family": "B"},
                    "temperature": 0, "max_output_tokens": 300, "judge_max_output_tokens": 200, "context_top_k": 5,
                    "context_max_tokens": 1500, "daily_token_cap": {"generator": None, "judge": None}, "frozen": False},
                   open(R / "configs/llm.yaml", "w", encoding="utf-8"))
    env = {**os.environ, "RAG_FAKE_LLM": "1"}
    sh = lambda *a: subprocess.run([sys.executable, *a], cwd=R, env=env, capture_output=True, text=True)
    for name in ("R0", "R1", "R2"):
        p = sh("scripts/run_llm.py", "--name", name, "--sample", "llm_dev_sample")
        assert p.returncode == 0, p.stderr[-2000:]
    p = sh("scripts/run_llm.py", "--name", "P", "--sample", "llm_dev_sample", "--probes", "4")
    assert p.returncode == 0, p.stderr[-2000:]
    s = json.load(open(R / "experiments/llm_runs_FAKE/R2__llm_dev_sample/summary.json", encoding="utf-8"))
    assert s["metrics"]["correctness"]["macro"][0] == 0.5 and "context_recall@5" in s["metrics"]
    p = sh("scripts/run_llm.py", "--name", "R1", "--sample", "llm_test_sample")
    assert p.returncode != 0                                    # no TEST_LOCK / not frozen
    assert sh("scripts/llm_eval.py", "calibration", "--round", "1").returncode == 0
    path = R / "analysis/judge_calibration.csv"
    rows = list(_csv.DictReader(open(path, newline="", encoding="utf-8")))
    assert len(rows) <= 30 and all(r["human_label"] == "" for r in rows)
    assert sh("scripts/llm_eval.py", "agreement", "--round", "1").returncode != 0   # refuses empty labels
    for r in rows:
        r["human_label"] = "partial"
    w = _csv.DictWriter(open(path, "w", newline="", encoding="utf-8"), fieldnames=list(rows[0]))
    w.writeheader(), w.writerows(rows)
    assert sh("scripts/llm_eval.py", "agreement", "--round", "1").returncode == 0
    assert sh("scripts/llm_eval.py", "compare", "--sample", "llm_dev_sample").returncode == 0


@pytest.mark.slow
def test_pipeline_end_to_end(proj):
    R = proj
    t = R / "experiments/experiment_table.csv"
    lines = t.read_text(encoding="utf-8").splitlines()
    bad = lines[1].replace("a0a_dense_instr", "a0b_dense_plain", 2)      # mislabeled copy, like the real one
    t.write_text("\n".join(lines + [bad]) + "\n", encoding="utf-8")
    run(R, "scripts/clean_experiment_table.py")
    assert "a0b_dense_plain" in (R / "experiments/removed_rows.csv").read_text(encoding="utf-8")
    assert list((R / "experiments").glob("experiment_table.backup_*.csv"))
    run(R, "scripts/run_retrieval.py", "--config", "configs/a0a_dense_instr.yaml", "--n-latency", "5")
    ev(R, "a0a_dense_instr")
    meta = json.load(open(newest(R, "a0a_dense_instr") / "retrieval_meta.json", encoding="utf-8"))
    assert meta["chunks_sha256_normalized"] and meta["env"]["packages"]["numpy"]
    run(R, "scripts/run_bm25.py", "--config", "configs/a1_bm25.yaml", "--n-latency", "5")
    ev(R, "a1_bm25")
    for c in ("a2_hybrid_rrf", "a2w_hybrid_rrf_w21"):
        run(R, "scripts/run_fusion.py", "--config", f"configs/{c}.yaml", "--n-latency", "5")
        ev(R, c)
    run(R, "scripts/run_oracle.py", "--config", "configs/a7b_oracle_question.yaml")
    ev(R, "a7b_oracle_question")
    run(R, "scripts/compare_runs.py", "a0a_dense_instr", "a2_hybrid_rrf", "--out", "analysis/comparisons/a2_vs_a0a.json")
    run(R, "scripts/sweep_weighted.py")
    run(R, "scripts/run_fusion.py", "--config", "configs/a3_hybrid_weighted.yaml", "--n-latency", "5")
    ev(R, "a3_hybrid_weighted")

    run(R, "scripts/run_stage1.py")
    choice = json.load(open(R / "analysis/stage1_choice.json", encoding="utf-8"))
    assert choice["final"] and set(choice["macro_top1"]) == {"S1a_max", "S1a_sum3", "S1b", "S1c"}
    for c in ("a9a_twostage_m1", "a9b_twostage_m3"):
        run(R, "scripts/run_two_stage.py", "--config", f"configs/{c}.yaml", "--n-latency", "5")
        ev(R, c)
    run(R, "scripts/gap_closed.py", "--a9", "a9a_twostage_m1", "a9b_twostage_m3", "--choose")

    for c, n in (("a4_rerank_dense", "100"), ("a4q_rerank_dense_qonly", None), ("a5_rerank_hybrid", None),
                 ("a10_rerank_twostage_qonly", None)):
        out = run(R, "scripts/export_rerank_pairs.py", "--config", f"configs/{c}.yaml", *(["--top-n", n] if n else [])).stdout
        fake_scores(R / out.split("-> ")[1].split("\n")[0].strip())
    for c in ("a4_rerank_dense", "a6_rerank_dense_n20", "a6_rerank_dense_n100", "a4q_rerank_dense_qonly",
              "a5_rerank_hybrid", "a10_rerank_twostage_qonly"):
        run(R, "scripts/import_rerank.py", "--config", f"configs/{c}.yaml")
        ev(R, c)

    run(R, "scripts/select_best.py")
    best = json.load(open(R / "analysis/best_config.json", encoding="utf-8"))
    assert best["final"] and not best["best"].startswith("a7")
    llm_smoke(R)
    run(R, "scripts/error_analysis.py", "export")
    assert (R / "analysis/error_analysis.csv").exists()
    run(R, "scripts/make_report.py")

    # step 8: refused before the lock, then exactly once
    (R / "configs/early_test.yaml").write_text(
        (R / "configs/a0a_dense_instr.yaml").read_text(encoding="utf-8").replace("split: dev", "split: test"), encoding="utf-8")
    early = run(R, "scripts/run_retrieval.py", "--config", "configs/early_test.yaml", "--allow-test", ok=False)
    assert early.returncode != 0 and "TEST_LOCK missing" in early.stdout + early.stderr
    early = run(R, "scripts/run_retrieval.py", "--config", "configs/early_test.yaml", ok=False)
    assert early.returncode != 0 and "--allow-test" in early.stdout + early.stderr
    run(R, "scripts/make_test_plan.py")
    run(R, "scripts/make_test_plan.py", "--lock")
    plan = (R / "analysis/test_plan.md").read_text(encoding="utf-8")
    order = [l.split("`")[1] for l in plan.splitlines() if l.startswith("- run: `")]
    script = {"dense": "run_retrieval.py", "bm25": "run_bm25.py", "hybrid_rrf": "run_fusion.py",
              "hybrid_weighted": "run_fusion.py", "two_stage": "run_two_stage.py", "rerank": "import_rerank.py"}
    import yaml
    for n in order:
        cfg = f"configs/test/{n}.yaml"
        t = yaml.safe_load(open(R / cfg, encoding="utf-8"))["retrieval"]["type"]
        if t == "rerank":
            out = run(R, "scripts/export_rerank_pairs.py", "--config", cfg, "--allow-test").stdout
            fake_scores(R / out.split("-> ")[1].split("\n")[0].strip())
        run(R, f"scripts/{script[t]}", "--config", cfg, "--allow-test", *(["--n-latency", "5"] if t != "rerank" else []))
        run(R, "scripts/evaluate_run.py", "--run", str(newest(R, n)), "--allow-test")
    again = run(R, "scripts/run_retrieval.py", "--config", "configs/test/a0a_dense_instr.yaml", "--allow-test", ok=False)
    assert again.returncode != 0 and "already run on test" in (again.stdout + again.stderr)
    for n in {"a0a_dense_instr", best["best"]}:
        run(R, "scripts/evaluate_run.py", "--run", str(newest(R, n)), "--rule", "any_overlap", "--allow-test")
    run(R, "scripts/test_report.py")
    run(R, "scripts/make_report.py")
    assert "Test, macro" in (R / "RESULTS.md").read_text(encoding="utf-8")
