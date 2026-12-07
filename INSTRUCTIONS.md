# INSTRUCTIONS: what to run on your laptop, in order

Everything is scripted. You run the commands; the scripts write every number into files.
Run all commands **from the project root**, in a terminal with the virtual environment active.
Windows PowerShell and Linux use the same commands (all paths inside the code use pathlib).

Your manual work is limited to four things, marked **[YOU]**:
1. GPU jobs (title embeddings, reranker scoring, e5 embeddings).
2. Setting `GROQ_API_KEY`.
3. Filling `human_label` in two CSV files (judge calibration: 30 rows, error analysis: 50 rows).
4. Writing `notes/understanding_note.md`.

If any command stops with an error, do not edit output files. Send me the full error text.

---

## 0. Setup (once)

```
python -m venv .venv
.venv\Scripts\activate            (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest -q               (expected: all tests pass, ~20 s)
```

Put these files in place (they are not in git):

| path | what |
|---|---|
| `data/raw/corpus/`, `data/raw/benchmarks/` | LegalBench-RAG download (see README) |
| `data/processed/` | your existing `chunks_recursive_512_64.jsonl`, `dev.jsonl`, `test.jsonl`, `llm_dev_sample.jsonl`, `llm_test_sample.jsonl`, `queries_for_embedding.jsonl` (do **not** regenerate the chunk file) |
| `data/embeddings/bge-base-en-v1.5/` | your existing vectors + `manifest.json` |
| `experiments/runs/` | your existing run folders (at least the A7b oracle run; if missing, re-run it, see step 3) |
| `analysis/answers_of_hypothesis.xlsx` | your frozen hypotheses (never edited by any script) |

Checks:
```
python src/ingestion/loader.py              expected: 714 documents, 6889 queries, 0 skipped, 0 offset mismatches
python scripts/verify_embeddings.py         expected: all OK (works with CRLF or LF chunk file)
```

---

## Step 1: verify and harden (P0)

The invalid table row was already removed (see PROGRESS.md). Re-run the three regression runs:
```
python scripts/run_retrieval.py --config configs/a0a_dense_instr.yaml
python scripts/evaluate_run.py --run experiments/runs/<new a0a folder>
python scripts/run_bm25.py --config configs/a1_bm25.yaml
python scripts/evaluate_run.py --run experiments/runs/<new a1 folder>
python scripts/run_fusion.py --config configs/a2_hybrid_rrf.yaml
python scripts/evaluate_run.py --run experiments/runs/<new a2 folder>
python scripts/check_regression.py
```
`check_regression.py` compares the new runs with the original rows of `experiments/experiment_table.csv`
(tolerance 0.003) and writes `analysis/regression_check.json`. **If it says FAILED, stop and send me the output.**

(Each run script prints the new run folder and the exact evaluate command; copy it.)

## Step 2: weighted fusion A3 + weighted RRF A2w (P1)

```
python scripts/sweep_weighted.py                                    (curve -> analysis/a3_weight_curve.csv, writes configs/a3_hybrid_weighted.yaml)
python scripts/run_fusion.py --config configs/a3_hybrid_weighted.yaml
python scripts/evaluate_run.py --run experiments/runs/<a3 folder>
python scripts/run_fusion.py --config configs/a2w_hybrid_rrf_w21.yaml
python scripts/evaluate_run.py --run experiments/runs/<a2w folder>
python scripts/compare_runs.py a0a_dense_instr a3_hybrid_weighted --out analysis/comparisons/a3_vs_a0a.json
python scripts/compare_runs.py a2_hybrid_rrf a3_hybrid_weighted --out analysis/comparisons/a3_vs_a2.json
python scripts/compare_runs.py a0a_dense_instr a2w_hybrid_rrf_w21 --out analysis/comparisons/a2w_vs_a0a.json
python scripts/compare_runs.py a2_hybrid_rrf a2w_hybrid_rrf_w21 --out analysis/comparisons/a2w_vs_a2.json
```
(`compare_runs.py` accepts a run name, meaning the newest dev run with that name, or a folder.)

## Step 3: two-stage retrieval A9 (P0)

**[YOU] GPU job 1, title vectors** (a few seconds on a GPU; same model revision as your chunk vectors):
```
pip install -r requirements-gpu.txt
python scripts/gpu/embed.py --what titles --model BAAI/bge-base-en-v1.5
pip freeze > requirements-gpu.lock.txt
```
It writes `data/embeddings/bge-base-en-v1.5/title_vectors_instr.npy`, `title_ids.json`, `titles_manifest.json`.
Check in `titles_manifest.json` that `instruction` is the same query instruction your Colab notebook used
(if `instruction_from_manifest` is false, the standard bge instruction was used; tell me if yours differed).

Then on CPU:
```
python scripts/run_stage1.py                                        (-> analysis/stage1_accuracy.csv, analysis/stage1_choice.json)
python scripts/run_two_stage.py --config configs/a9a_twostage_m1.yaml
python scripts/evaluate_run.py --run experiments/runs/<a9a folder>
python scripts/run_two_stage.py --config configs/a9b_twostage_m3.yaml
python scripts/evaluate_run.py --run experiments/runs/<a9b folder>
python scripts/gap_closed.py --a9 a9a_twostage_m1 a9b_twostage_m3 --choose      (-> analysis/a9_gap_closed.csv, analysis/a9_choice.json)
python scripts/compare_runs.py a0a_dense_instr a9a_twostage_m1 --out analysis/comparisons/a9a_vs_a0a.json
python scripts/compare_runs.py a0a_dense_instr a9b_twostage_m3 --out analysis/comparisons/a9b_vs_a0a.json
python scripts/compare_runs.py a7b_oracle_question a9a_twostage_m1 --out analysis/comparisons/a9a_vs_a7b.json
python scripts/compare_runs.py a7b_oracle_question a9b_twostage_m3 --out analysis/comparisons/a9b_vs_a7b.json
```
If the A7b run folder is missing: `python scripts/run_oracle.py --config configs/a7b_oracle_question.yaml`, then evaluate it.

## Step 4: reranking (P0)

Export candidate pairs (CPU):
```
python scripts/export_rerank_pairs.py --config configs/a4_rerank_dense.yaml --top-n 100     (serves A4 and the A6 depth sweep)
python scripts/export_rerank_pairs.py --config configs/a4q_rerank_dense_qonly.yaml
python scripts/export_rerank_pairs.py --config configs/a5_rerank_hybrid.yaml
python scripts/export_rerank_pairs.py --config configs/a10_rerank_twostage_qonly.yaml       (needs analysis/a9_choice.json)
```
**[YOU] GPU job 2, reranker scoring**, once per printed folder (≈ 207k + 3 × 103k pairs):
```
python scripts/gpu/score_pairs.py --pairs data/rerank/<folder>
```
It loads `BAAI/bge-reranker-base` (records the exact commit hash), fp16, max length 512, batch 128,
is resumable (re-run the same command after an interruption), and measures ms per pair and per query.
If the model does not load, **stop and tell me**; the fallback `cross-encoder/ms-marco-MiniLM-L-6-v2`
is only used if we decide it together (then `--model cross-encoder/ms-marco-MiniLM-L-6-v2` and the configs change).

Copy the scored folders back if you scored on another machine, then (CPU):
```
python scripts/import_rerank.py --config configs/a4_rerank_dense.yaml            then evaluate the new folder
python scripts/import_rerank.py --config configs/a6_rerank_dense_n20.yaml        then evaluate
python scripts/import_rerank.py --config configs/a6_rerank_dense_n100.yaml       then evaluate
python scripts/import_rerank.py --config configs/a4q_rerank_dense_qonly.yaml     then evaluate
python scripts/import_rerank.py --config configs/a5_rerank_hybrid.yaml           then evaluate
python scripts/import_rerank.py --config configs/a10_rerank_twostage_qonly.yaml  then evaluate
python scripts/compare_runs.py a0a_dense_instr a4_rerank_dense --out analysis/comparisons/a4_vs_a0a.json
python scripts/compare_runs.py a4_rerank_dense a4q_rerank_dense_qonly --out analysis/comparisons/a4q_vs_a4.json
python scripts/compare_runs.py a2_hybrid_rrf a5_rerank_hybrid --out analysis/comparisons/a5_vs_a2.json
python scripts/compare_runs.py a4_rerank_dense a5_rerank_hybrid --out analysis/comparisons/a5_vs_a4.json
python scripts/compare_runs.py a6_rerank_dense_n20 a4_rerank_dense --out analysis/comparisons/a6_n50_vs_n20.json
python scripts/compare_runs.py a4_rerank_dense a6_rerank_dense_n100 --out analysis/comparisons/a6_n100_vs_n50.json
python scripts/compare_runs.py <chosen a9 name> a10_rerank_twostage_qonly --out analysis/comparisons/a10_vs_a9.json
```

## Step 5: choose BEST on dev (P0)
```
python scripts/select_best.py          (-> analysis/best_config.md, analysis/best_config.json)
```
The rule is printed at the top of the file and was fixed in the code before any table existed.

## Step 6a: generation on the DEV sample only (P0; needs GROQ_API_KEY)

**[YOU]** set the key in the terminal (never in a file that goes to git):
`$env:GROQ_API_KEY="..."` (PowerShell) or `export GROQ_API_KEY=...` (Linux).
```
python scripts/groq_setup.py           (reads live models + rate limits, picks G and J from different families -> configs/llm.yaml)
python scripts/run_llm.py --name R2 --sample llm_dev_sample
python scripts/run_llm.py --name R1 --sample llm_dev_sample
python scripts/run_llm.py --name R0 --sample llm_dev_sample
python scripts/llm_eval.py calibration --round 1        (-> analysis/judge_calibration.csv, 30 rows, judge labels hidden)
```
If `groq_setup.py` says only one model family is available, stop and tell me.
Exit code 3 from `run_llm.py` = daily token limit; just run the same command again the next day (cache + resume).

**[YOU] label 30 rows**: open `analysis/judge_calibration.csv` in Excel, fill `human_label` with exactly one of
`correct`, `partial`, `incorrect`, `abstained` (compare the answer with `gold_clause`). Save as CSV UTF-8. Then:
```
python scripts/llm_eval.py agreement --round 1          (-> analysis/judge_agreement_round1.json)
```
If kappa < 0.6, tell me; I revise the rubric on dev data and you label 30 fresh rows (`--round 2`), at most twice.
When the prompt and judge are final: `python scripts/groq_setup.py --freeze`.

## Step 7: error analysis packet (P1)
```
python scripts/error_analysis.py export      (-> analysis/error_analysis.csv, 50 rows, analysis/error_classes_auto.json)
```
**[YOU]** fill `human_label` (one of: retrieval miss; ranking miss; chunking/context fragmentation;
context overflow or lost in the middle; generation hallucination; wrong refusal; wrong answer despite
correct context; ambiguous or bad question; bad gold label) and optional `notes`. Then:
```
python scripts/error_analysis.py aggregate   (-> analysis/error_taxonomy.md)
```

## Step 8: the single test run (P0)
```
python scripts/make_test_plan.py             (-> analysis/test_plan.md + configs/test/*.yaml; read it)
python scripts/make_test_plan.py --lock      (-> experiments/TEST_LOCK; after this the plan cannot change)
```
Then run exactly the commands listed in `analysis/test_plan.md`, in order (each with `--allow-test`).
If BEST uses a reranker, the plan includes exporting and GPU-scoring the test pairs **[YOU]**.
Then the robustness re-score and the report:
```
python scripts/evaluate_run.py --run <a0a test folder> --rule any_overlap --allow-test
python scripts/evaluate_run.py --run <BEST test folder> --rule any_overlap --allow-test
python scripts/test_report.py                (-> analysis/test_results.md/.json; test rows are in experiments/test_runs.csv)
```
A second test run of the same configuration is refused automatically.

## Step 6b: generation on the TEST sample (after the lock and the freeze)
```
python scripts/run_llm.py --name R0 --sample llm_test_sample
python scripts/run_llm.py --name R1 --sample llm_test_sample
python scripts/run_llm.py --name R2 --sample llm_test_sample
python scripts/llm_eval.py compare --sample llm_test_sample      (-> analysis/llm_paired_llm_test_sample.json)
python scripts/run_llm.py --name P --sample llm_dev_sample --probes 40     (P2, only if budget remains)
```

## Step 9: reports (P0)
```
python scripts/hypotheses_table.py           (-> analysis/hypotheses_vs_results.md; update verdicts in analysis/hypothesis_map.yaml, then re-run)
python scripts/make_report.py                (-> RESULTS.md, RESUME_NUMBERS.md, README results block, analysis/tables/runs.csv)
```
**[YOU]** write `notes/understanding_note.md` (skeleton and five questions are in the file).

## Step 10: second embedding model (P1)

**[YOU] GPU job 3** (≈ 194k chunks, similar time to your bge Colab run):
```
python scripts/gpu/embed.py --what all --model intfloat/e5-base-v2
```
Then (CPU):
```
python scripts/run_retrieval.py --config configs/a0e_dense_e5_full.yaml       then evaluate
python scripts/compare_runs.py a0a_dense_instr a0e_dense_e5_full --out analysis/comparisons/a0e_vs_a0a.json
```

## Step 11: optional (P2)
```
python scripts/run_bm25.py --config configs/a8a_bm25_stopwords.yaml          then evaluate
python scripts/run_bm25.py --config configs/a8b_bm25_stemming.yaml           then evaluate
python scripts/compare_runs.py a1_bm25 a8a_bm25_stopwords --out analysis/comparisons/a8a_vs_a1.json
python scripts/compare_runs.py a1_bm25 a8b_bm25_stemming --out analysis/comparisons/a8b_vs_a1.json
python scripts/evaluate_run.py --run <BEST dev folder> --rule any_overlap
python scripts/make_report.py
```

## What to send back to me
After each step: the console output (or just the new files under `analysis/` and `experiments/experiment_table.csv`).
I then update PROGRESS.md, the hypothesis verdicts and README text from those files.
