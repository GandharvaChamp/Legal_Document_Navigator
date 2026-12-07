import sys

sys.path.insert(0, "src")
from provenance import (chunk_hashes, chunks_match, same_chunks, sha256_as_crlf, sha256_file,
                        sha256_normalized)

LINES = ['{"cid": 0, "text": "a\\nb"}', '{"cid": 1, "text": "c"}']


def write(p, eol):
    p.write_bytes((eol.join(LINES) + eol).encode("utf-8"))
    return p


def test_normalized_hash_is_equal_for_crlf_and_lf(tmp_path):
    a, b = write(tmp_path / "crlf.jsonl", "\r\n"), write(tmp_path / "lf.jsonl", "\n")
    assert sha256_file(a) != sha256_file(b)
    assert sha256_normalized(a) == sha256_normalized(b) == sha256_file(b)
    assert sha256_as_crlf(b) == sha256_file(a)


def test_old_manifest_from_windows_accepts_lf_copy(tmp_path):
    win, lin = write(tmp_path / "w.jsonl", "\r\n"), write(tmp_path / "l.jsonl", "\n")
    old_manifest = {"chunks_sha256": sha256_file(win)}
    assert chunks_match(old_manifest, win) and chunks_match(old_manifest, lin)


def test_new_manifest_uses_normalized_field_and_rejects_other_content(tmp_path):
    win = write(tmp_path / "w.jsonl", "\r\n")
    man = chunk_hashes(win)
    assert chunks_match(man, write(tmp_path / "l.jsonl", "\n"))
    other = tmp_path / "o.jsonl"
    other.write_bytes(b'{"cid": 0, "text": "different"}\n')
    assert not chunks_match(man, other) and not chunks_match({"chunks_sha256": man["chunks_sha256"]}, other)


def test_crlf_straddling_a_read_block_is_normalized(tmp_path):
    body = b"x" * ((1 << 20) - 1) + b"\r\n" + b"y\r\n"
    p = tmp_path / "big.txt"
    p.write_bytes(body)
    q = tmp_path / "big_lf.txt"
    q.write_bytes(body.replace(b"\r\n", b"\n"))
    assert sha256_normalized(p) == sha256_file(q)


def test_same_chunks_prefers_normalized_field():
    assert same_chunks({"chunks_sha256": "a", "chunks_sha256_normalized": "n"},
                       {"chunks_sha256": "b", "chunks_sha256_normalized": "n"})
    assert not same_chunks({"chunks_sha256": "a"}, {"chunks_sha256": "b"})
