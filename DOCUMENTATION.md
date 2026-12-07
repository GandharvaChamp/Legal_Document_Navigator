# DOCUMENTATION: what was implemented, how to run it, how to test it

This file describes the code added in the hand-over session (2026-12-07): what each part does, the files it reads
and writes, how to run it and how to test it. For the full step-by-step run order, see
[INSTRUCTIONS.md](INSTRUCTIONS.md). For the status of each step, see [PROGRESS.md](PROGRESS.md).

> **Status:** all code is written and tested (92 tests pass). No real result exists yet, because the data,
> embeddings and GPU are on your laptop. Every number in the project is produced by a script from saved files.

---

## 1. Overview

```
data files ──► retrieval runs ──► evaluate_run.py ──► per_query_metrics.csv + summary.json
                 (dense, BM25, fusion,                       │
                  two-stage, rerank, oracle)                 ├─► compare_runs.py   (paired bootstrap)
                                                             ├─► select_best.py    (step 5 rule)
                                                             ├─► make_test_plan.py (step 8 lock)
                                                             └─► make_report.py    (RESULTS.md, README table)
GPU laptop: scripts/gpu/embed.py, scripts/gpu/score_pairs.py
Groq API:   scripts/groq_setup.py, scripts/run_llm.py, scripts/llm_eval.py
```

Every experiment = one YAML in `configs/` → one folder `experiments/runs/<timestamp>_<run_name>/` containing
`config.yaml`, `config_resolved.json`, `retrieval.npz`, `retrieval_meta.json`, `per_query_metrics.csv`,
`summary.json`. Dev runs add a row to `experiments/experiment_table.csv`; test runs to `experiments/test_runs.csv`.

---

## 2. New and changed modules (`src/`)

| file | what it does |
|---|---|
| `provenance.py` | sha256 of files; **CRLF-portable checksums**: `sha256_normalized` (CRLF→LF), `sha256_as_crlf`, `chunks_match(manifest, path)` accepts the new `chunks_sha256_normalized` field or the old `chunks_sha256` against the raw/CRLF/LF form; `env_info()` (Python, platform, package versions, git commit) |
| `guards.py` | `check_variant(run_name, variant)`: a run fails if name tokens (`plain`, `instr`, `question`, `full`) disagree with the query variant. `check_test_allowed(...)`: test split needs `--allow-test`, `experiments/TEST_LOCK`, an unchanged `analysis/test_plan.md`, a pre-registered run name, and no earlier test run of it |
| `runs.py` | shared helpers: load split / chunks, `rows_by_doc`, `latest_run(name, split)`, `save_run(...)` (writes npz + metadata with both checksums, seed, versions, timestamp) |
| `config.py` | new fields: `rrf_weights`, `fusion_weight`, `pool_runs`, `stage1`, `m_contracts`, `stage1_k`, `bm25_stopwords`, `bm25_stemmer`, `rerank.query_text`; new types `two_stage`, `rerank` |
| `retrieval/fusion.py` | RRF now takes optional `weights` (A2w = 2:1) |
| `retrieval/weighted.py` | A3: per-query min-max normalisation over each top-100, missing chunk = 0, `w*dense + (1-w)*bm25` |
| `retrieval/bm25.py` | optional stopwords / stemming (A8); defaults unchanged |
| `retrieval/two_stage.py` | A9: `parse_query` (same regex as `prepare_data.py`), `stage1_bm25` / `stage1_dense` (accept **only** title strings or a float matrix, raise `TypeError` otherwise), `aggregate` (max or sum of top-3), `rrf_contracts` (S1c), `stage2` (question vector inside the top-m contracts, fill from A0a), `contract_accuracy`, `gap_closed` |
| `stage1_common.py` | runs S1a_max / S1a_sum3 / S1b / S1c once per unique title; stage-1 choice rule |
| `retrieval/rerank.py` | pair export (`build_pairs`) and `apply_rerank` (top-N reordered by cross-encoder score, ranks N+1..100 unchanged); documents the pair file contract |
| `analysis_tools.py` | `paired` bootstrap difference, `choose_best` (step 5 rule), `classify_failure` (error classes), `cohen_kappa` |
| `generation/context.py` | top-5 chunks → same-document overlapping/adjacent chunks merged, kept in rank order, numbered, capped at ~1,500 tokens; context recall/precision@5 with the hit rule |
| `generation/prompts.py` | generator prompt (cite chunk numbers, "NOT FOUND IN CONTEXT"), judge prompt (JSON: correctness / faithfulness / relevance), parser, `prompt_version()` hash |
| `generation/llm_client.py` | `GroqRunner`: cache keyed by sha256(model + prompt) in `data/cache/llm/`, call log with tokens + latency, daily token cap, exponential backoff on 429, clean stop on a provider "per day" limit. `fake_post` is an offline test double used only when `RAG_FAKE_LLM=1` |

Unchanged on purpose: `ingestion/loader.py`, `chunking/chunker.py`, `evaluation/retrieval_metrics.py` (hit rule),
`evaluation/aggregate.py` (bootstrap), `retrieval/dense.py`, `retrieval/oracle.py`.

---

## 3. Scripts (`scripts/`)

### Step 1: verify and harden
| script | purpose | output |
|---|---|---|
| `clean_experiment_table.py` | back up the table, drop rows where name and variant disagree | `experiment_table.backup_*.csv`, `removed_rows.csv` |
| `check_regression.py` | new A0a/A1/A2 runs vs the original table rows, tolerance 0.003 | `analysis/regression_check.json` |
| `run_retrieval.py`, `run_bm25.py`, `run_fusion.py`, `run_oracle.py` | updated: guard, portable checksum, test lock, full metadata | run folder |
| `evaluate_run.py` | updated: `--rule any_overlap` (robustness, writes `*_any_overlap.*`), test runs go to `test_runs.csv` | `per_query_metrics.csv`, `summary.json` |
| `compare_runs.py` | updated: accepts run names, `--out` saves JSON, `--split`, `--rule` | console + JSON |
| `verify_embeddings.py`, `build_chunks.py` | portable checksum; `build_chunks.py` refuses to overwrite the chunk file without `--force` | |

### Steps 2–5: retrieval experiments
| script | purpose | output |
|---|---|---|
| `sweep_weighted.py` | A3 curve, w = 0.0…1.0, picks w by dev macro nDCG@10 | `analysis/a3_weight_curve.csv`, `a3_choice.json`, `configs/a3_hybrid_weighted.yaml` |
| `run_stage1.py` | stage-1 top-1/top-3 contract accuracy per source and macro, with intervals; picks the method | `analysis/stage1_accuracy.csv`, `stage1_choice.json` |
| `run_two_stage.py` | A9a (m=1) / A9b (m=3) | run folder |
| `gap_closed.py` | (A9 − A0a)/(A7b − A0a) with bootstrap interval; `--choose` picks m | `analysis/a9_gap_closed.csv`, `a9_choice.json` |
| `export_rerank_pairs.py` | writes (query, chunk) pairs for GPU scoring | `data/rerank/<set>/pairs.jsonl`, `pairs_meta.json` |
| `gpu/score_pairs.py` | **GPU**: bge-reranker-base, fp16, max length 512, resumable, ms/pair and ms/query | `scores.jsonl`, `scores_meta.json` |
| `import_rerank.py` | builds A4 / A4q / A5 / A6 / A10 runs from the scores (checks the pair hash and model) | run folder |
| `select_best.py` | step 5 rule (top macro nDCG@10; within noise → simplest, then fastest; never oracle) | `analysis/best_config.md/.json` |

### Steps 6–11
| script | purpose | output |
|---|---|---|
| `groq_setup.py` | live model list + rate-limit headers; G and J from different families; `--freeze` | `configs/llm.yaml` |
| `run_llm.py` | R0 / R1 / R2 (and `--probes` P2) on a sample; resumable; judge; bootstrap summary | `experiments/llm_runs/<name>__<sample>/` |
| `llm_eval.py` | `calibration` (30 blinded rows), `agreement` (kappa), `compare` (paired R2/R1/R0) | `analysis/judge_calibration.csv`, `judge_agreement_round*.json`, `llm_paired_*.json` |
| `error_analysis.py` | `export` (automatic classes + 50-row packet), `aggregate` (taxonomy table) | `analysis/error_analysis.csv`, `error_classes_auto.json`, `error_taxonomy.md` |
| `make_test_plan.py` | test plan + `configs/test/*.yaml`; `--lock` writes `experiments/TEST_LOCK` | `analysis/test_plan.md` |
| `test_report.py` | test tables, paired BEST vs A0a and A2 vs A0a, any_overlap re-score | `analysis/test_results.md/.json` |
| `hypotheses_table.py` | reads the xlsx (read-only) + `analysis/hypothesis_map.yaml` | `analysis/hypotheses_vs_results.md` |
| `make_report.py` | rebuilds every table from saved files | `RESULTS.md`, `RESUME_NUMBERS.md`, README block, `analysis/tables/runs.csv` |
| `gpu/embed.py` | **GPU**: `--what titles` (S1b title vectors, same model revision) or `--what all --model intfloat/e5-base-v2` | `data/embeddings/...` + manifest |

### New configs
`a2w_hybrid_rrf_w21`, `a3_hybrid_weighted` (generated), `a9a_twostage_m1`, `a9b_twostage_m3`, `a4_rerank_dense`,
`a4q_rerank_dense_qonly`, `a5_rerank_hybrid`, `a6_rerank_dense_n20`, `a6_rerank_dense_n100`,
`a10_rerank_twostage_qonly`, `a8a_bm25_stopwords`, `a8b_bm25_stemming`, `a0e_dense_e5_full`. Each changes one
setting against a named reference run (stated in the comment at the top of the file).

---

## 4. Key rules the code enforces

| rule | where |
|---|---|
| Test split untouched until step 8; each test run happens once | `guards.check_test_allowed`, `TEST_LOCK`, `test_runs.csv` |
| Stage 1 sees only the query text, never the answer key | `two_stage._require_texts/_require_matrix` + `tests/test_two_stage.py` |
| Run name must match the query variant | `guards.check_variant` |
| Chunk file verified on Windows (CRLF) and Linux (LF) | `provenance.chunks_match` |
| No hand-typed numbers | all reports are generated from `summary.json` / analysis files |
| Oracle runs never chosen as BEST | `select_best.py` asserts it |
| Test-sample LLM runs need the lock and frozen prompts | `run_llm.py` |
| Human labels are never filled by code | `llm_eval.py agreement` / `error_analysis.py aggregate` refuse empty labels |

---

## 5. How to run

**Setup**
```
python -m venv .venv
.venv\Scripts\activate          (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```
Put your data in `data/raw`, `data/processed`, `data/embeddings/bge-base-en-v1.5`, `experiments/runs`, and the
hypotheses file in `analysis/`.

**Typical run** (each run script prints the new folder and the evaluate command):
```
python scripts/run_retrieval.py --config configs/a0a_dense_instr.yaml
python scripts/evaluate_run.py --run experiments/runs/<new folder>
python scripts/compare_runs.py a0a_dense_instr a2_hybrid_rrf --out analysis/comparisons/a2_vs_a0a.json
python scripts/make_report.py
```

**GPU jobs** (on the laptop):
```
pip install -r requirements-gpu.txt
python scripts/gpu/embed.py --what titles --model BAAI/bge-base-en-v1.5
python scripts/gpu/score_pairs.py --pairs data/rerank/<folder>
python scripts/gpu/embed.py --what all --model intfloat/e5-base-v2
```

**LLM** (after setting `GROQ_API_KEY` in the terminal):
```
python scripts/groq_setup.py
python scripts/run_llm.py --name R2 --sample llm_dev_sample
```

The complete order for steps 1–11 is in **INSTRUCTIONS.md**.

---

## 6. How to test

```
python -m pytest -q                              all tests (~20 s), expected: 92 passed
python -m pytest -q -m "not slow"                unit tests only (<1 s)
python -m pytest -q tests/test_e2e_synthetic.py  end-to-end pipeline on a synthetic corpus (~15 s)
```

| test file | covers |
|---|---|
| `test_provenance.py` | CRLF vs LF hashes, old Windows manifest accepts an LF copy, CRLF split across read blocks |
| `test_guards.py` | variant guard (including the removed bad row), test lock: flag, lock, plan hash, membership, one-shot |
| `test_weighted.py` | min-max, w=0/1 limits, missing chunk = 0, ties, weighted RRF |
| `test_two_stage.py` | query parsing, **stage 1 cannot receive gold data**, BM25/dense stage 1, max vs sum3, RRF, stage-2 fill, accuracy, gap closed |
| `test_rerank_and_analysis.py` | pair export, rerank head/tail, best-config rule, failure classes, Cohen's kappa |
| `test_generation.py` | context merging/order/cap, context recall/precision, judge parsing, cache, 429 backoff, daily cap |
| `test_scripts_helpers.py` | experiment-table header migration, stage-1 choice rule |
| `test_e2e_synthetic.py` | copies the repo to a temp folder, makes a synthetic corpus (CRLF chunk file + LF copy), runs steps 1–5, 6 (fake LLM), 7 and 8 including lock refusals; its numbers mean nothing and never touch the real project |
| older tests | chunker, hit rule, metrics, bootstrap, BM25, dense, RRF, oracle, complementarity |

Run the whole suite before each step (rule 5). If a test fails, do not continue; send the output.

---

## 7. Known limits of this implementation

- No real numbers yet: data, embeddings and GPU are on your laptop.
- The Groq code is tested only against an offline fake; the real API, models and limits are read when
  `groq_setup.py` runs with your key.
- Groq does not report tokens per day in its response headers; the runner stops on the provider's daily-limit
  error and resumes from the cache. An optional hard cap can be set in `configs/llm.yaml`.
- `requirements-gpu.txt` is not pinned; run `pip freeze > requirements-gpu.lock.txt` after installing on the laptop.
- Context token counts use ~4 characters per token as an approximation; real usage comes from the API response.
