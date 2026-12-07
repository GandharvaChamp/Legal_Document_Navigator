"""Step 6 setup: read live Groq chat models and rate limits, choose generator G and judge J
from DIFFERENT families, write configs/llm.yaml. Needs GROQ_API_KEY in the environment.
    python scripts/groq_setup.py            # list, probe, choose, write configs/llm.yaml
    python scripts/groq_setup.py --freeze   # after prompt development on llm_dev_sample
Choice rule: text chat models only; rank by the live token-per-minute limit, then the
request-per-day limit (Groq's response headers expose these; a tokens-per-day value is not in
the headers, so the runner also stops on a provider 'per day' 429). Families = `owned_by`.
"""
import argparse
import os
import sys
from pathlib import Path

import requests
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from generation.prompts import prompt_version
from provenance import now_iso

API = "https://api.groq.com/openai/v1"
NOT_CHAT = ("whisper", "tts", "guard", "playai", "orpheus", "embed", "compound", "distil-whisper")
CFG = Path("configs/llm.yaml")


def probe(model, key):
    r = requests.post(f"{API}/chat/completions", headers={"Authorization": f"Bearer {key}"}, timeout=60,
                      json={"model": model, "messages": [{"role": "user", "content": "Say OK."}],
                            "max_tokens": 1, "temperature": 0})
    h = {k.lower(): v for k, v in r.headers.items() if k.lower().startswith("x-ratelimit")}
    return r.status_code, h


def as_int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    if args.freeze:
        c = yaml.safe_load(open(CFG, encoding="utf-8"))
        c.update({"frozen": True, "prompt_version": prompt_version(), "frozen_at": now_iso()})
        yaml.safe_dump(c, open(CFG, "w", encoding="utf-8"), sort_keys=False)
        sys.exit(f"frozen prompt_version {c['prompt_version']}")
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        sys.exit("GROQ_API_KEY is not set: the owner must provide it (step 6 stays pending).")
    models = requests.get(f"{API}/models", headers={"Authorization": f"Bearer {key}"}, timeout=60).json()["data"]
    cands = []
    for m in models:
        if not m.get("active", True) or any(x in m["id"].lower() for x in NOT_CHAT):
            continue
        status, h = probe(m["id"], key)
        if status != 200:
            print(f"skip {m['id']}: probe status {status}")
            continue
        cands.append({"id": m["id"], "family": m.get("owned_by", "unknown"),
                      "context_window": m.get("context_window"),
                      "limit_tokens_per_minute": as_int(h.get("x-ratelimit-limit-tokens")),
                      "limit_requests_per_day": as_int(h.get("x-ratelimit-limit-requests")),
                      "headers": h})
    cands.sort(key=lambda c: (-c["limit_tokens_per_minute"], -c["limit_requests_per_day"], c["id"]))
    for c in cands:
        print(f"{c['id']:<45}{c['family']:<18}TPM {c['limit_tokens_per_minute']:>8}  RPD {c['limit_requests_per_day']:>7}")
    if len({c["family"] for c in cands}) < 2:
        sys.exit("only one model family available: STOP and ask the owner how to proceed.")
    G = cands[0]
    J = next(c for c in cands if c["family"] != G["family"])
    cfg = {"provider": "groq", "read_at": now_iso(), "generator": G, "judge": J,
           "temperature": 0, "max_output_tokens": 300, "judge_max_output_tokens": 200,
           "context_top_k": 5, "context_max_tokens": 1500,
           "daily_token_cap": {"generator": None, "judge": None},
           "daily_token_cap_note": "tokens/day is not exposed in Groq headers; set it from the Groq console "
                                   "limits page if you want a hard cap; the runner also stops on a 'per day' 429",
           "frozen": False, "prompt_version": prompt_version(), "all_candidates": cands}
    yaml.safe_dump(cfg, open(CFG, "w", encoding="utf-8"), sort_keys=False)
    print(f"\nG = {G['id']} ({G['family']}) | J = {J['id']} ({J['family']}) -> {CFG}")
