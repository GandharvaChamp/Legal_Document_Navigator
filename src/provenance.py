"""Checksums (CRLF-portable), environment info and timestamps recorded in every run."""
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PACKAGES = ["numpy", "faiss-cpu", "bm25s", "PyYAML", "PyStemmer", "torch", "sentence-transformers",
            "transformers", "huggingface-hub", "requests", "openpyxl"]


def _hash_stream(path, transform=None):
    h = hashlib.sha256()
    carry = b""
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            block = carry + block
            carry = b""
            if transform and block.endswith(b"\r"):     # a CRLF may straddle two blocks
                carry, block = b"\r", block[:-1]
            h.update(transform(block) if transform else block)
    if carry:
        h.update(carry)
    return h.hexdigest()


def sha256_file(path) -> str:
    return _hash_stream(path)


def sha256_normalized(path) -> str:
    """sha256 of the file with CRLF normalized to LF (same value on Windows and Linux)."""
    return _hash_stream(path, lambda b: b.replace(b"\r\n", b"\n"))


def sha256_as_crlf(path) -> str:
    """sha256 the file WOULD have with CRLF line endings (lets an LF copy match an old
    manifest written on Windows). Only valid for files whose newlines are line ends (JSONL)."""
    return _hash_stream(path, lambda b: b.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))


def chunk_hashes(path) -> dict:
    return {"chunks_sha256": sha256_file(path), "chunks_sha256_normalized": sha256_normalized(path)}


def chunks_match(manifest: dict, path) -> bool:
    """Accept the new normalized field, or the old raw field against either line ending."""
    norm = sha256_normalized(path)
    if manifest.get("chunks_sha256_normalized"):
        return manifest["chunks_sha256_normalized"] == norm
    old = manifest.get("chunks_sha256")
    return old in (sha256_file(path), sha256_as_crlf(path), norm)


def assert_chunks_match(manifest: dict, path) -> None:
    assert chunks_match(manifest, path), (
        f"chunk file {path} differs from the embedded one (raw and CRLF-normalized checks both failed)")


def same_chunks(meta_a: dict, meta_b: dict) -> bool:
    na, nb = meta_a.get("chunks_sha256_normalized"), meta_b.get("chunks_sha256_normalized")
    if na and nb:
        return na == nb
    return meta_a.get("chunks_sha256") == meta_b.get("chunks_sha256")


def _ver(p):
    try:
        return version(p)
    except PackageNotFoundError:
        return None


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def env_info() -> dict:
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "packages": {p: _ver(p) for p in PACKAGES if _ver(p)}, "git_commit": git_commit()}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
