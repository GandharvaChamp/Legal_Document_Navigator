# Understanding note (written by the project owner)

> This file is yours to write. Nothing below is an answer; it is a skeleton plus questions that test whether the
> results are understood. Quote numbers only from RESULTS.md / analysis/ files and name the file.

## 1. What the baseline does and where it fails
(dense A0a: contract found vs clause found; per-source picture)

## 2. Hybrid retrieval: what happened and why
## 3. Two-stage retrieval: what it fixes and what it cannot fix
## 4. Reranking: gains relative to the pool ceiling, cost and latency
## 5. Generation: does better retrieval change answer quality?
## 6. What I would do next, and what I would not claim

---

## Questions to answer in the note
1. Equal-weight RRF (A2) scored below dense alone (A0a) although it fuses dense with another retriever. Using the
   complementarity numbers (BM25 finds the clause where dense misses for only 2.8% of questions; union bound 0.288),
   explain why fusion with equal weights can hurt, and what the A3 weight curve says about the best possible fusion.
2. The oracle runs give A7a (full query inside the correct contract) and A7b (question only inside the correct
   contract). What does the A7a vs A7b gap imply about the role of the contract title in the query vector, and why
   is A7b an upper bound for A9 but not for every method?
3. doc_hit@10 of A0a is about 0.89 while hit@10 is about 0.26. Which error class from the error analysis does this
   gap correspond to, and which of the techniques tested (A3, A4, A4q, A9, A10) targets it directly?
4. A reranker cannot exceed hit@N of its candidate pool. Compare each reranking result with its pool ceiling and
   explain whether the remaining errors are ranking errors or pool (recall) errors.
5. Which of your conclusions could change if (a) the test questions were about unseen contracts, (b) a different
   embedding model or chunk size were used, or (c) the bootstrap resampled contracts instead of questions?
