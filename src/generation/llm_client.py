"""Token-aware Groq runner: sha256 cache, resume, daily token cap, backoff on 429, call log."""
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from provenance import sha256_text

API = "https://api.groq.com/openai/v1"


class DailyCapReached(Exception):
    pass


def cache_key(model, messages, temperature, max_tokens):
    return sha256_text(model + json.dumps(messages, ensure_ascii=False, sort_keys=True)
                       + f"|t={temperature}|max={max_tokens}")


def tokens_used_today(log_path, model):
    p = Path(log_path)
    if not p.exists():
        return 0
    today = datetime.now(timezone.utc).date().isoformat()
    tot = 0
    with open(p, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["model"] == model and r["ts"][:10] == today and not r.get("cached"):
                tot += r.get("total_tokens") or 0
    return tot


class _FakeResponse:
    def __init__(self, payload):
        judge = "grader" in payload["messages"][0]["content"]
        text = ('{"correctness": "partial", "faithfulness": "yes", "relevance": "yes", "reason": "fake"}'
                if judge else "FAKE answer [1]")
        self.status_code, self.headers, self.text = 200, {"x-ratelimit-limit-tokens": "0"}, text
        self._d = {"choices": [{"message": {"content": text}}], "model": payload["model"],
                   "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}

    def json(self):
        return self._d

    def raise_for_status(self):
        pass


def fake_post(payload):
    """OFFLINE SMOKE-TEST ONLY (env RAG_FAKE_LLM=1): canned replies, never a result."""
    return _FakeResponse(payload)


class GroqRunner:
    def __init__(self, model, cache_dir="data/cache/llm", log_path="data/cache/llm/calls.jsonl",
                 daily_token_cap=None, temperature=0.0, max_tokens=300, post=None, sleep=time.sleep):
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.cache_dir, self.log_path = Path(cache_dir), Path(log_path)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cap = daily_token_cap
        self._post, self._sleep = post, sleep
        self.last_headers = {}

    def _http(self, payload):
        if self._post:
            return self._post(payload)
        import requests
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set")
        return requests.post(f"{API}/chat/completions", json=payload, timeout=120,
                             headers={"Authorization": f"Bearer {key}"})

    def _log(self, row):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def chat(self, messages, max_retries=8):
        key = cache_key(self.model, messages, self.temperature, self.max_tokens)
        cf = self.cache_dir / f"{key}.json"
        ts = datetime.now(timezone.utc).isoformat()
        if cf.exists():
            out = json.loads(cf.read_text(encoding="utf-8"))
            self._log({"ts": ts, "model": self.model, "key": key, "cached": True,
                       "total_tokens": out["usage"].get("total_tokens"), "latency_ms": 0})
            return {**out, "cached": True}
        if self.cap and tokens_used_today(self.log_path, self.model) >= self.cap:
            raise DailyCapReached(f"{self.model}: daily token cap {self.cap} reached; rerun tomorrow")
        payload = {"model": self.model, "messages": messages,
                   "temperature": self.temperature, "max_tokens": self.max_tokens}
        delay = 2.0
        for attempt in range(max_retries):
            t0 = time.perf_counter()
            r = self._http(payload)
            ms = (time.perf_counter() - t0) * 1000
            self.last_headers = {k.lower(): v for k, v in dict(r.headers).items()
                                 if k.lower().startswith("x-ratelimit") or k.lower() == "retry-after"}
            if r.status_code == 429:
                body = r.text or ""
                if re.search(r"per day|TPD|RPD", body):
                    raise DailyCapReached(f"{self.model}: provider daily limit: {body[:300]}")
                wait = float(self.last_headers.get("retry-after") or delay)
                self._sleep(wait)
                delay = min(delay * 2, 120)
                continue
            if r.status_code >= 500:
                self._sleep(delay)
                delay = min(delay * 2, 120)
                continue
            r.raise_for_status()
            d = r.json()
            out = {"text": d["choices"][0]["message"]["content"], "usage": d.get("usage", {}),
                   "latency_ms": round(ms, 1), "model": d.get("model", self.model)}
            cf.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            self._log({"ts": ts, "model": self.model, "key": key, "cached": False,
                       "prompt_tokens": out["usage"].get("prompt_tokens"),
                       "completion_tokens": out["usage"].get("completion_tokens"),
                       "total_tokens": out["usage"].get("total_tokens"), "latency_ms": out["latency_ms"],
                       "attempts": attempt + 1})
            return {**out, "cached": False}
        raise RuntimeError(f"{self.model}: gave up after {max_retries} retries")
