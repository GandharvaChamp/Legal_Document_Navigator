"""Generator and judge prompts. Changing any text here changes PROMPT_VERSION's hash,
which configs/llm.yaml freezes before the test sample is touched."""
import json
import re

from provenance import sha256_text

NOT_FOUND = "NOT FOUND IN CONTEXT"

GEN_SYSTEM = (
    "You answer questions about legal contracts using ONLY the numbered context passages. "
    "Cite the passage numbers you used in square brackets, e.g. [1] or [2][3]. "
    f"If the context does not contain the answer, reply exactly: {NOT_FOUND}. "
    "Be concise and quote the relevant contract language where possible.")

GEN_SYSTEM_NO_CONTEXT = (
    "You answer questions about legal contracts. Answer concisely. "
    f"If you do not know the answer, reply exactly: {NOT_FOUND}.")

JUDGE_SYSTEM = (
    "You are a strict grader of answers about legal contracts. Return ONLY a JSON object.")

JUDGE_TEMPLATE = """Question:
{question}

Reference (the exact gold clause from the contract):
{gold}

Context given to the answerer:
{context}

Answer to grade:
{answer}

Grade the answer:
- "correctness": "correct" if it states the substance of the reference clause, "partial" if it is
  incomplete or only partly matches, "incorrect" if it contradicts or misses the reference,
  "abstained" if it says NOT FOUND IN CONTEXT or refuses.
- "faithfulness": "yes" if every claim is supported by the context, "partly" if some are,
  "no" if not. Use "n/a" if no context was given.
- "relevance": "yes", "partly" or "no": does the answer address the question?
Return: {{"correctness": "...", "faithfulness": "...", "relevance": "...", "reason": "<one sentence>"}}"""

CORRECTNESS = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0, "abstained": 0.0}
LEVEL = {"yes": 1.0, "partly": 0.5, "no": 0.0}


def gen_messages(question, context_text=None):
    if context_text is None:
        return [{"role": "system", "content": GEN_SYSTEM_NO_CONTEXT},
                {"role": "user", "content": question}]
    return [{"role": "system", "content": GEN_SYSTEM},
            {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {question}"}]


def judge_messages(question, gold, context_text, answer):
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": JUDGE_TEMPLATE.format(
                question=question, gold=gold, context=context_text or "(no context given)",
                answer=answer)}]


def parse_judge(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    d = {k: str(v).strip().lower() if k != "reason" else v for k, v in d.items()}
    if d.get("correctness") not in CORRECTNESS:
        return None
    return d


def prompt_version():
    return sha256_text(GEN_SYSTEM + GEN_SYSTEM_NO_CONTEXT + JUDGE_SYSTEM + JUDGE_TEMPLATE)[:16]
