"""GPU: score exported (query, passage) pairs with a cross-encoder. Resumable.
    python scripts/gpu/score_pairs.py --pairs data/rerank/<set> [--model BAAI/bge-reranker-base]
Writes <set>/scores.jsonl (pair_id, score = raw logit, fp32) and <set>/scores_meta.json.
The fallback model cross-encoder/ms-marco-MiniLM-L-6-v2 is used ONLY if you pass it with
--model (it is never substituted silently); configs must then name it too.
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument("--pairs", required=True)
ap.add_argument("--model", default="BAAI/bge-reranker-base")
ap.add_argument("--revision", default=None, help="HF commit hash; default = current main, recorded")
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--max-length", type=int, default=512)
ap.add_argument("--shard", type=int, default=16384)
ap.add_argument("--latency-queries", type=int, default=50)
args = ap.parse_args()

d = Path(args.pairs)
pm = json.load(open(d / "pairs_meta.json", encoding="utf-8"))
assert sha256(d / "pairs.jsonl") == pm["pairs_sha256"], "pairs.jsonl does not match pairs_meta.json"
rows = [json.loads(l) for l in open(d / "pairs.jsonl", encoding="utf-8")]
rev = args.revision or HfApi().model_info(args.model).sha
dev = "cuda" if torch.cuda.is_available() else "cpu"
fp16 = dev == "cuda"
tok = AutoTokenizer.from_pretrained(args.model, revision=rev)
model = AutoModelForSequenceClassification.from_pretrained(args.model, revision=rev).to(dev).eval()
if fp16:
    model.half()
print(f"model {args.model}@{rev} | device {dev} | fp16 {fp16} | pairs {len(rows)}")


@torch.inference_mode()
def score(batch):
    enc = tok([r["query"] for r in batch], [r["passage"] for r in batch], padding=True,
              truncation=True, max_length=args.max_length, return_tensors="pt").to(dev)
    return model(**enc).logits[:, 0].float().cpu().numpy()


parts = d / "_parts"
parts.mkdir(exist_ok=True)
t_all, n_scored = 0.0, 0
for s in range(0, len(rows), args.shard):
    out = parts / f"part_{s // args.shard:05d}.jsonl"
    if out.exists():
        continue
    chunk = rows[s:s + args.shard]
    t0 = time.perf_counter()
    sc = np.concatenate([score(chunk[i:i + args.batch]) for i in range(0, len(chunk), args.batch)])
    if dev == "cuda":
        torch.cuda.synchronize()
    t_all += time.perf_counter() - t0
    n_scored += len(chunk)
    with open(out, "w", encoding="utf-8") as f:
        for r, v in zip(chunk, sc):
            f.write(json.dumps({"pair_id": r["pair_id"], "score": float(v)}) + "\n")
    print(f"scored {s + len(chunk)}/{len(rows)}")

# per-query latency: all N pairs of one question in one batch, for N in {20, 50, 100} <= top_n
by_q = {}
for r in rows:
    by_q.setdefault(r["qid"], []).append(r)
lat = {}
for n in [x for x in (20, 50, 100) if x <= pm["top_n"]]:
    ms = []
    for q in list(by_q)[:args.latency_queries]:
        b = by_q[q][:n]
        t0 = time.perf_counter()
        for i in range(0, len(b), args.batch):
            score(b[i:i + args.batch])
        if dev == "cuda":
            torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) * 1000)
    lat[str(n)] = {"p50": float(np.percentile(ms[3:], 50)), "p95": float(np.percentile(ms[3:], 95))}

with open(d / "scores.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for p in sorted(parts.glob("part_*.jsonl")):
        f.write(p.read_text(encoding="utf-8"))
meta = {"model": args.model, "model_revision": rev, "max_length": args.max_length, "fp16": fp16,
        "batch_size": args.batch, "device": dev,
        "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
        "platform": platform.platform(), "n_pairs": len(rows), "pairs_sha256": pm["pairs_sha256"],
        "seconds_scoring_this_session": round(t_all, 2), "pairs_scored_this_session": n_scored,
        "ms_per_pair": round(1000 * t_all / n_scored, 4) if n_scored else None,
        "ms_per_query_by_n": lat, "score": "raw logit (fp32 cast)",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
json.dump(meta, open(d / "scores_meta.json", "w", encoding="utf-8"), indent=2)
print("wrote", d / "scores.jsonl", "and scores_meta.json")
