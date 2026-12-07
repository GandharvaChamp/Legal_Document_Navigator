"""GPU embedding jobs (resumable, manifest with sha256 + model revision).
  Titles for A9 S1b (same bge model + instruction as the existing query vectors):
    python scripts/gpu/embed.py --what titles --model BAAI/bge-base-en-v1.5
  Second embedding model for step 10 (chunks + queries):
    python scripts/gpu/embed.py --what all --model intfloat/e5-base-v2
e5 prefixes ("query: " / "passage: ") follow the e5-base-v2 model card.
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi
from sentence_transformers import SentenceTransformer

CHUNKS = Path("data/processed/chunks_recursive_512_64.jsonl")
QUERIES = Path("data/processed/queries_for_embedding.jsonl")
PREFIX = re.compile(r"^Consider (?P<title>.+?);\s+(?P<question>.+)$", re.S)
BGE_INSTR = "Represent this sentence for searching relevant passages: "


def sha256(p, normalize=False):
    data = Path(p).read_bytes()
    if normalize:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def encode(model, texts, out_dir, name, batch, shard=8192):
    parts = out_dir / "_parts" / name
    parts.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(texts), shard):
        p = parts / f"{s // shard:05d}.npy"
        if p.exists():
            continue
        v = model.encode(texts[s:s + shard], batch_size=batch, normalize_embeddings=True,
                         convert_to_numpy=True, show_progress_bar=True)
        np.save(p, v.astype(np.float16))
        print(f"{name}: {min(s + shard, len(texts))}/{len(texts)}")
    V = np.concatenate([np.load(p) for p in sorted(parts.glob("*.npy"))])
    assert len(V) == len(texts)
    return V


ap = argparse.ArgumentParser()
ap.add_argument("--what", choices=["titles", "all"], required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--revision", default=None)
ap.add_argument("--batch", type=int, default=128)
args = ap.parse_args()

out = Path("data/embeddings") / args.model.split("/")[-1]
out.mkdir(parents=True, exist_ok=True)
rev = args.revision
existing = out / "manifest.json"
if args.what == "titles":
    man = json.load(open(existing, encoding="utf-8"))
    rev = rev or man["model_revision"]                     # SAME revision as the chunk vectors
    assert rev == man["model_revision"], "title vectors must use the chunk vectors' model revision"
rev = rev or HfApi().model_info(args.model).sha
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer(args.model, revision=rev, device=dev)
if dev == "cuda":
    model.half()
queries = [json.loads(l) for l in open(QUERIES, encoding="utf-8")]
t0 = time.perf_counter()

if args.what == "titles":
    instr = man.get("query_instruction") or BGE_INSTR
    titles = sorted({PREFIX.match(q["query"])["title"] for q in queries})
    V = encode(model, [instr + t for t in titles], out, "titles", args.batch)
    np.save(out / "title_vectors_instr.npy", V)
    json.dump(titles, open(out / "title_ids.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({"model": args.model, "model_revision": rev, "instruction": instr,
               "instruction_from_manifest": bool(man.get("query_instruction")), "n_titles": len(titles),
               "queries_sha256": sha256(QUERIES), "queries_sha256_normalized": sha256(QUERIES, True),
               "device": dev, "fp16": dev == "cuda", "seconds": round(time.perf_counter() - t0, 1),
               "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
              open(out / "titles_manifest.json", "w", encoding="utf-8"), indent=2)
    print(f"{len(titles)} unique titles -> {out / 'title_vectors_instr.npy'}")
else:
    assert "e5" in args.model, "--what all is written for e5 prefixes; check the model card for others"
    chunks = [json.loads(l) for l in open(CHUNKS, encoding="utf-8")]
    CV = encode(model, ["passage: " + c["text"] for c in chunks], out, "chunks", args.batch)
    np.save(out / "chunk_vectors.npy", CV)
    np.save(out / "chunk_ids.npy", np.array([c["cid"] for c in chunks]))
    variants = {"full_e5": [q["query"] for q in queries], "question_e5": [q["question"] for q in queries]}
    for name, texts in variants.items():
        np.save(out / f"query_vectors_{name}.npy", encode(model, ["query: " + t for t in texts], out, name, args.batch))
    json.dump([q["qid"] for q in queries], open(out / "query_ids.json", "w", encoding="utf-8"))
    json.dump({"model": args.model, "model_revision": rev, "dim": int(CV.shape[1]),
               "chunks_sha256": sha256(CHUNKS), "chunks_sha256_normalized": sha256(CHUNKS, True),
               "queries_sha256": sha256(QUERIES), "query_variants": list(variants),
               "prefixes": {"query": "query: ", "passage": "passage: "}, "normalized": True,
               "dtype_on_disk": "float16", "device": dev, "fp16": dev == "cuda",
               "seconds": round(time.perf_counter() - t0, 1),
               "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
              open(existing, "w", encoding="utf-8"), indent=2)
    print("e5 embeddings ->", out)
