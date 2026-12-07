import json
import random
import shutil
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml


RETRIEVAL_TYPES = ("dense", "bm25", "hybrid_rrf", "hybrid_weighted", "two_stage", "rerank",
                   "oracle_dense", "oracle_random")
ORACLE_TYPES = ("oracle_dense", "oracle_random")


@dataclass
class DataCfg:
    corpus_dir: str
    benchmarks_dir: str
    split: str  # "dev" or "test"


@dataclass
class ChunkingCfg:
    method: str
    chunk_size: int
    overlap: int


@dataclass
class EmbeddingCfg:
    model: str
    query_variant: str = "full_instr"   # full_instr | full_plain | question_instr | question_plain


@dataclass
class RetrievalCfg:
    type: str  # see RETRIEVAL_TYPES
    top_k: int
    depth: int = 100
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    bm25_stopwords: str | None = None     # A8: e.g. "en"
    bm25_stemmer: str | None = None       # A8: e.g. "english" (PyStemmer)
    rrf_c: int = 60
    rrf_weights: list | None = None       # A2w: e.g. [2, 1] (dense, bm25)
    fusion_weight: float | None = None    # A3: w on dense, 1-w on bm25
    pool_runs: list | None = None         # run_names fused / reranked, e.g. [a0a_dense_instr, a1_bm25]
    stage1: str | None = None             # A9: S1a_max | S1a_sum3 | S1b | S1c
    m_contracts: int | None = None        # A9: contracts kept from stage 1
    stage1_k: int = 200


@dataclass
class RerankCfg:
    enabled: bool
    model: str = ""
    top_n: int = 50
    query_text: str = "full"              # full | question


@dataclass
class GenerationCfg:
    model: str
    temperature: float


@dataclass
class Config:
    run_name: str
    seed: int
    data: DataCfg
    chunking: ChunkingCfg
    embedding: EmbeddingCfg
    retrieval: RetrievalCfg
    rerank: RerankCfg
    generation: GenerationCfg


def load(path) -> Config:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = Config(
        run_name=raw["run_name"],
        seed=raw["seed"],
        data=DataCfg(**raw["data"]),
        chunking=ChunkingCfg(**raw["chunking"]),
        embedding=EmbeddingCfg(**raw["embedding"]),
        retrieval=RetrievalCfg(**raw["retrieval"]),
        rerank=RerankCfg(**raw["rerank"]),
        generation=GenerationCfg(**raw["generation"]),
    )
    assert cfg.data.split in ("dev", "test"), "split must be dev or test"
    assert cfg.retrieval.type in RETRIEVAL_TYPES, cfg.retrieval.type
    assert cfg.rerank.query_text in ("full", "question")
    return cfg


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def start_run(cfg: Config, config_path: str) -> Path:
    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{cfg.run_name}"
    run_dir = Path("experiments/runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy(config_path, run_dir / "config.yaml")
    with open(run_dir / "config_resolved.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)
    return run_dir


def chunks_path(cfg) -> Path:
    c = cfg.chunking
    return Path("data/processed") / f"chunks_{c.method}_{c.chunk_size}_{c.overlap}.jsonl"


def embeddings_dir(cfg) -> Path:
    return Path("data/embeddings") / cfg.embedding.model.split("/")[-1]

