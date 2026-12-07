# PRD: Project 2 Legal Document Navigator (LegalBench-RAG)
Original brief: finish the controlled RAG experiment series (steps 1-11: regression, A3 fusion, A9 two-stage,
A4/A5/A6/A10 reranking, best-config rule, Groq generation + judge, error analysis, single locked test run,
reports, e5 model, BM25 variants) without inventing results.
User choices: GPU jobs run by the owner on their laptop (give instructions); no data hand-off into this env;
GROQ_API_KEY later.
## Done 2026-12-07
- All step code, configs and tests (92 passing incl. synthetic end-to-end pipeline test).
- Step 1 real action: invalid a0b row removed from experiment_table.csv (backup + log); variant guard; CRLF-portable checksums.
- INSTRUCTIONS.md (owner run order), PROGRESS.md, README.md, notes skeleton.
## Pending (owner)
Data on laptop, regression re-runs, GPU jobs (titles, reranker, e5), GROQ_API_KEY, 30 + 50 human labels, understanding note.
## Next
Owner runs step 1 + check_regression; then steps 2-5; then key for step 6.
