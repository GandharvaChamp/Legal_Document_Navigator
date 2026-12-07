import json
import sys

import pytest

sys.path.insert(0, "src")
from generation.context import build_context, context_recall_precision, merge_blocks
from generation.llm_client import DailyCapReached, GroqRunner
from generation.prompts import gen_messages, parse_judge

DOC = "".join(chr(97 + i % 26) for i in range(2000))


def ch(cid, s, e, doc="A"):
    return {"cid": cid, "doc": doc, "start": s, "end": e, "text": DOC[s:e]}


def test_overlapping_and_adjacent_chunks_merge_in_rank_order():
    blocks = merge_blocks([ch(1, 500, 1000), ch(2, 0, 100, "B"), ch(3, 950, 1400), ch(4, 1401, 1500), ch(5, 0, 50)])
    assert [b["doc"] for b in blocks] == ["A", "B", "A"]
    assert blocks[0]["start"] == 500 and blocks[0]["end"] == 1500 and blocks[0]["cids"] == [1, 3, 4]
    assert blocks[0]["text"] == DOC[500:1400] + "\n" + DOC[1401:1500]


def test_bridge_chunk_joins_two_blocks():
    blocks = merge_blocks([ch(1, 0, 100), ch(2, 300, 400), ch(3, 90, 310)])
    assert len(blocks) == 1 and blocks[0]["text"] == DOC[0:400]


def test_token_cap_and_numbering():
    text, blocks = build_context([ch(1, 0, 400), ch(2, 0, 400, "B"), ch(3, 0, 400, "C")], max_tokens=170)
    assert text.startswith("[1] ") and "[2] " in text and "[3] " not in text
    assert blocks[1].get("truncated")


def test_context_recall_precision():
    gold = [{"doc": "A", "start": 0, "end": 100}]
    r, p = context_recall_precision([ch(1, 0, 512), ch(2, 0, 512, "B")], gold)
    assert r == 1.0 and p == 0.5


def test_parse_judge():
    assert parse_judge('Sure: {"correctness": "Correct", "faithfulness": "yes", "relevance": "yes"}')["correctness"] == "correct"
    assert parse_judge("no json") is None
    assert parse_judge('{"correctness": "maybe"}') is None


def test_prompt_contains_rules():
    m = gen_messages("Q?", "[1] text")
    assert "NOT FOUND IN CONTEXT" in m[0]["content"] and "[1] text" in m[1]["content"]


class Resp:
    def __init__(self, status, body=None, headers=None, text=""):
        self.status_code, self._b, self.headers, self.text = status, body, headers or {}, text

    def json(self):
        return self._b

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


OK = {"choices": [{"message": {"content": "answer [1]"}}], "usage": {"total_tokens": 100}, "model": "m"}


def test_backoff_then_cache(tmp_path):
    calls, sleeps = [], []
    seq = [Resp(429, headers={"retry-after": "1"}), Resp(200, OK, {"x-ratelimit-limit-tokens": "6000"})]
    r = GroqRunner("m", tmp_path / "c", tmp_path / "log.jsonl", post=lambda p: calls.append(p) or seq.pop(0),
                   sleep=sleeps.append)
    msg = [{"role": "user", "content": "hi"}]
    out = r.chat(msg)
    assert out["text"] == "answer [1]" and sleeps == [1.0] and len(calls) == 2
    assert r.last_headers["x-ratelimit-limit-tokens"] == "6000"
    assert r.chat(msg)["cached"] and len(calls) == 2           # served from cache, no new call
    log = [json.loads(l) for l in open(tmp_path / "log.jsonl", encoding="utf-8")]
    assert log[0]["total_tokens"] == 100 and log[1]["cached"]


def test_daily_cap_and_provider_daily_limit(tmp_path):
    r = GroqRunner("m", tmp_path / "c", tmp_path / "log.jsonl", daily_token_cap=100,
                   post=lambda p: Resp(200, OK), sleep=lambda s: None)
    r.chat([{"role": "user", "content": "a"}])
    with pytest.raises(DailyCapReached):
        r.chat([{"role": "user", "content": "b"}])
    r2 = GroqRunner("m2", tmp_path / "c", tmp_path / "log.jsonl",
                    post=lambda p: Resp(429, text="Rate limit reached on tokens per day (TPD)"), sleep=lambda s: None)
    with pytest.raises(DailyCapReached):
        r2.chat([{"role": "user", "content": "c"}])
