"""Shared helpers for run scripts: split loading, chunk loading, run lookup, saving."""
import collections
import json
from pathlib import Path

import numpy as np

from provenance import chunk_hashes, env_info, now_iso, read_json, write_json

RUNS = Path("experiments/runs")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_split(split):
    return load_jsonl(Path("data/processed") / f"{split}.jsonl")


def load_chunks(path):
    chunks = load_jsonl(path)
    assert [c["cid"] for c in chunks] == list(range(len(chunks))), "chunk ids must be 0..N-1 in order"
    return chunks


def rows_by_doc(chunks):
    out = collections.defaultdict(list)
    for c in chunks:
        out[c["doc"]].append(c["cid"])
    return {d: np.asarray(r, dtype=np.int64) for d, r in out.items()}


def latest_run(run_name, split="dev", runs=RUNS):
    """Newest run folder with this run_name and split that has been evaluated."""
    cands = []
    for d in sorted(Path(runs).glob(f"*_{run_name}")):
        rc = d / "config_resolved.json"
        if rc.exists() and read_json(rc)["run_name"] == run_name \
                and read_json(rc)["data"]["split"] == split and (d / "retrieval.npz").exists():
            cands.append(d)
    if not cands:
        raise FileNotFoundError(f"no {split} run named {run_name} in {runs}")
    return cands[-1]


def save_run(run_dir, qids, ids, scores, meta: dict, chunks_file, seed):
    """Write retrieval.npz and retrieval_meta.json with provenance fields."""
    np.savez_compressed(Path(run_dir) / "retrieval.npz", qids=np.array(qids), ids=ids, scores=scores)
    meta = {"run_id": Path(run_dir).name, **meta, **chunk_hashes(chunks_file),
            "seed": seed, "env": env_info(), "created": now_iso()}
    write_json(Path(run_dir) / "retrieval_meta.json", meta)
    print("\nrun folder:", run_dir)
    print("next: python scripts/evaluate_run.py --run", run_dir)
    return meta
