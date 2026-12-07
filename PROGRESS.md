# PROGRESS

Hand-over session: 2026-12-07. Environment: Linux, Python 3.11.18, **no GPU, no GROQ_API_KEY, and no project
data** (`data/` with raw corpus, processed files and embeddings, `experiments/runs/` and
`analysis/answers_of_hypothesis.xlsx` are not in the repository). Per the owner's instruction, the GPU jobs and all
data-dependent runs are done by the owner on their laptop following INSTRUCTIONS.md.

**Consequence: no real result was produced or reproduced in this session. No number in this file is a result.**
All code was verified with unit tests and with an end-to-end run on a synthetic mini corpus
(`tests/test_e2e_synthetic.py`; its numbers are meaningless and are never written into the project).

Test suite before hand-over: `python -m pytest -q` -> **92 passed** (including the synthetic end-to-end test).

## Findings while reading the repo (please confirm)
1. The chunker lives in `src/chunking/chunker.py` (the brief says `src/ingestion/chunker.py`). Left in place; nothing changed in it.
2. There is no Colab embedding notebook in the repo (`notebooks/test.ipynb` is a data-check notebook). Following your
   instruction, the GPU jobs are plain scripts in `scripts/gpu/` that you run on your laptop.
3. The embedding manifest field `query_instruction` may not exist in your manifest. `scripts/gpu/embed.py` then uses
   the standard bge instruction and records `instruction_from_manifest: false`; check it matches your Colab run.
4. Groq response headers expose tokens per minute and requests per day, but not tokens per day. The runner stops
   cleanly on a provider "per day" 429 and resumes from its cache; an optional hard cap can be set in configs/llm.yaml.

## Step 1 (P0): verify and harden. Code done; runs pending (owner)
Done here:
- `experiments/experiment_table.csv`: backed up to `experiments/experiment_table.backup_20261207T124541.csv`;
  removed row `20261105_100657_a0b_dense_plain` (run name says full_plain, query_variant says full_instr; all its
  metrics are identical to the A0a row, so it is a mislabelled copy). Logged in `experiments/removed_rows.csv`.
  Command: `python scripts/clean_experiment_table.py`.
- Guard: `src/guards.py::check_variant`, called by `run_retrieval.py`, `run_oracle.py` and `evaluate_run.py`; a run
  fails if the run-name tokens (plain/instr/question/full) disagree with the query variant.
- Checksum portability (rule 9): `src/provenance.py`. Checks accept the new `chunks_sha256_normalized` field
  (CRLF -> LF) or the old `chunks_sha256` against the raw file, its CRLF form or its normalized form. Every new
  run's metadata stores both fields plus library versions, git commit, seed and model revision. `build_chunks.py`
  now refuses to overwrite an existing chunk file. `verify_embeddings.py` uses the portable check.
- `scripts/make_report.py` rebuilds all tables from the runs' summary.json files (RESULTS.md, RESUME_NUMBERS.md,
  README results block, analysis/tables/runs.csv). `scripts/check_regression.py` compares new A0a/A1/A2 runs with
  the original table rows (tolerance 0.003).
- Pinned `requirements.txt` (CPU). `requirements-gpu.txt` is unpinned: the GPU packages are not installed here;
  pin them with `pip freeze > requirements-gpu.lock.txt` on the laptop.
Pending (owner): re-run A0a, A1, A2 and `check_regression.py`. Nothing else should be built until it passes.

## Step 2 (P1): A3 weighted fusion, A2w. Code done; runs pending
`src/retrieval/weighted.py`, `scripts/sweep_weighted.py` (curve w = 0.0..1.0, choice by dev macro nDCG@10, writes
`configs/a3_hybrid_weighted.yaml`), `configs/a2w_hybrid_rrf_w21.yaml` (RRF weights 2:1). Paired comparisons
via `scripts/compare_runs.py --out`.

## Step 3 (P0): A9 two-stage. Code done; GPU title embedding + runs pending
`src/retrieval/two_stage.py` (stage 1 accepts only title strings or a float matrix; `tests/test_two_stage.py`
proves query records/gold cannot be passed), `src/stage1_common.py`, `scripts/run_stage1.py` (S1a max/sum3, S1b,
S1c; accuracy table + choice), `scripts/run_two_stage.py` (m=1 A9a, m=3 A9b, fill from A0a), `scripts/gap_closed.py`
(gap closed with bootstrap interval, m choice). Risks to document after the runs: ContractNLI generic titles, MAUD
amendments vs base agreements, two duplicate contract pairs.

## Step 4 (P0): reranking. Code done; GPU scoring + runs pending
`scripts/export_rerank_pairs.py` -> `scripts/gpu/score_pairs.py` (bge-reranker-base, revision recorded, fp16,
max length 512, batch 128, resumable, ms/pair and ms/query) -> `scripts/import_rerank.py`. Configs A4, A4q, A5,
A6 (N=20/100; N=50 is A4), A10. File contract documented in `src/retrieval/rerank.py`. Pool ceiling column in RESULTS.md.

## Step 5 (P0): best configuration. Code done; pending runs
`scripts/select_best.py` (rule fixed in the code before any table; oracle runs excluded; complexity order
dense < BM25 < hybrid < two-stage, + reranker). Writes `analysis/best_config.md/.json`; marked PROVISIONAL while
any candidate run is missing.

## Step 6 (P0): generation + judge. Code done; needs GROQ_API_KEY (owner provides later)
`scripts/groq_setup.py` (live model list + rate-limit headers, G and J from different `owned_by` families, writes
`configs/llm.yaml`, `--freeze`), `src/generation/` (context merge + 1,500-token cap, prompts, cached token-aware
runner with 429 backoff and per-call log), `scripts/run_llm.py` (R0/R1/R2, resumable, context recall/precision@5,
stratified bootstrap, tokens/question, latency p50/p95, P2 probes), `scripts/llm_eval.py` (blinded 30-item
calibration CSV, agreement + Cohen's kappa, paired R2/R1/R0). Test sample refused without TEST_LOCK and freeze.
Not verified against the real Groq API (no key); only against an offline fake (`RAG_FAKE_LLM=1`, test-only).
Token estimate of 2,500-3,000 per question is unverified until the dev-sample runs log real usage.

## Step 7 (P1): error analysis. Code done; pending BEST + owner labels
`scripts/error_analysis.py export|aggregate` (automatic classes; 50-row CSV with empty human_label/notes; taxonomy table).

## Step 8 (P0): test run. Code done; pending
`scripts/make_test_plan.py` (plan with config hashes and prerequisite runs, `--lock` writes TEST_LOCK with the plan
hash), `src/guards.py::check_test_allowed` (needs --allow-test, lock, unchanged plan, pre-registered run, not yet in
`experiments/test_runs.csv`), `scripts/test_report.py` (tables, paired BEST vs A0a and A2 vs A0a, any_overlap).

## Step 9 (P0): reporting. Skeletons done; numbers pending
README.md (results block generated), RESULTS.md / RESUME_NUMBERS.md (generated by make_report.py),
`scripts/hypotheses_table.py` + `analysis/hypothesis_map.yaml` (A1 did not hold, A2 did not hold, A7 held are
recorded from the brief and must be re-checked against the regenerated measured column; others pending; the xlsx is
missing here and is only ever read), `notes/understanding_note.md` (skeleton + five questions; owner writes it).

## Step 10 (P1): e5-base-v2. Code done; GPU job pending
`scripts/gpu/embed.py --what all --model intfloat/e5-base-v2` ("query: " / "passage: " prefixes per the model card),
`configs/a0e_dense_e5_full.yaml`.

## Step 11 (P2): optional. Code done; runs pending
`configs/a8a_bm25_stopwords.yaml`, `configs/a8b_bm25_stemming.yaml`; `evaluate_run.py --rule any_overlap` on dev.

## Owner-only items (pending, not faked)
1. Data in place on the laptop (data/raw, data/processed, data/embeddings, experiments/runs, the hypotheses xlsx).
2. GPU jobs: title embeddings (step 3), reranker scoring (step 4, and test pairs if BEST reranks), e5 embeddings (step 10).
3. GROQ_API_KEY (step 6).
4. 30 judge-calibration labels (`analysis/judge_calibration.csv`).
5. 50 error-analysis labels (`analysis/error_analysis.csv`).
6. `notes/understanding_note.md`.
