"""Build the numbered context: top chunks, same-document overlapping/adjacent ones merged,
kept in rank order (a block sits at the rank of its best member), capped in tokens."""
import math

from evaluation.retrieval_metrics import is_hit

ADJACENT_GAP = 2          # chars of (whitespace) gap still treated as adjacent


def approx_tokens(text: str) -> int:
    """~4 characters per token (approximation; real counts come from the API usage field)."""
    return math.ceil(len(text) / 4)


def _join(a, b):
    """Stitch two same-document pieces a (earlier) and b using their offsets."""
    if b["end"] <= a["end"]:
        return a["text"]
    if b["start"] <= a["end"]:
        return a["text"] + b["text"][a["end"] - b["start"]:]
    return a["text"] + "\n" + b["text"]


def merge_blocks(chunks):
    """chunks: dicts doc/start/end/text in rank order -> merged blocks in rank order."""
    blocks = []
    for c in chunks:
        cur = {"doc": c["doc"], "start": c["start"], "end": c["end"], "text": c["text"],
               "cids": [c.get("cid")]}
        changed = True
        while changed:
            changed = False
            for b in blocks:
                if b is not cur and b["doc"] == cur["doc"] and cur["start"] <= b["end"] + ADJACENT_GAP \
                        and b["start"] <= cur["end"] + ADJACENT_GAP:
                    first, second = (b, cur) if b["start"] <= cur["start"] else (cur, b)
                    b["text"] = _join(first, second)
                    b["start"], b["end"] = min(b["start"], cur["start"]), max(b["end"], cur["end"])
                    b["cids"] = b["cids"] + [x for x in cur["cids"] if x not in b["cids"]]
                    if any(x is cur for x in blocks):
                        blocks[:] = [x for x in blocks if x is not cur]
                    cur, changed = b, True
                    break
        if not any(x is cur for x in blocks):
            blocks.append(cur)
    return blocks


def build_context(chunks, max_tokens=1500, count=approx_tokens):
    blocks, used = [], 0
    for b in merge_blocks(chunks):
        t = count(b["text"])
        if used + t > max_tokens:
            room = max_tokens - used
            if room > 50:
                blocks.append({**b, "text": b["text"][:room * 4], "truncated": True})
            break
        blocks.append(b)
        used += t
    text = "\n\n".join(f"[{i}] {b['text']}" for i, b in enumerate(blocks, 1))
    return text, blocks


def context_recall_precision(chunks, gold):
    """Deterministic context metrics on the (unmerged) context chunks under the hit rule."""
    found = sum(any(is_hit(c, g) for c in chunks) for g in gold) / len(gold)
    rel = sum(any(is_hit(c, g) for g in gold) for c in chunks) / max(1, len(chunks))
    return found, rel
