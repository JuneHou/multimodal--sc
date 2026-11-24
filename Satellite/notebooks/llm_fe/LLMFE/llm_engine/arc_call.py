"""One streamed chat request to ARC for LLM-FE's API sampler (plan of 2026-11-17, departures 1, 2 and 4).

LLM-FE's own API call (llmfe/sampler.py, _draw_samples_api) posts one user message to api.openai.com with
"max_tokens": 512 and no temperature, seed, reasoning effort or time limit. This sends the same one user
message to ARC instead (Jun "2. c with gpt and deepseek", 2026-11-17), with no length field (Jun "1. a",
2026-11-17) and, as the original, no temperature, no seed, no reasoning effort and no limit on total time. It
streams, because ARC caps replies that are not streamed at 8,000 tokens. Since 2026-11-23 a wait of more than three
minutes for the connection or for the next piece of the stream raises (READ_TIMEOUT). The key is read only from the environment
variable ARC_LLM_API_KEY, which Jun exports in Jun's own terminal.

assemble_sse is copied from notebooks/llm_band_sc/lb_lib.py (assemble_sse), unchanged.
"""
import json
import os
import time

import requests

ARC_URL = "https://llm-api.arc.vt.edu/api/v1/chat/completions"
# Seconds allowed for the connection and for each wait between two pieces of the streamed reply; not a limit on the
# reply's length or total time. A wait longer than this raises, LLM-FE records the error and asks again
# (Jun "2. a three minutes", 2026-11-23).
READ_TIMEOUT = 180


def assemble_sse(lines):
    """OpenAI-style SSE chunks -> (message, finish_reason, usage, served_model, delta_keys, n_chunks).
    Every string field in every delta is concatenated, so reasoning text is reassembled whatever the
    delta calls it (reasoning, reasoning_content, ...). Usage arrives in the final chunk when the request
    sets stream_options.include_usage."""
    msg, finish, usage, model, keys, n = {}, None, {}, None, set(), 0
    for raw in lines:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "replace")
        if not raw.startswith("data:"):
            continue
        data = raw[5:].strip()
        if data == "[DONE]":
            break
        j = json.loads(data)
        n += 1
        model = model or j.get("model")
        if j.get("usage"):
            usage = j["usage"]
        for ch in j.get("choices") or []:
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            for k, v in (ch.get("delta") or {}).items():
                keys.add(k)
                if isinstance(v, str):
                    msg[k] = msg.get(k, "") + v
                elif isinstance(v, list):
                    msg.setdefault(k, []).extend(v)
                elif v is not None:
                    msg.setdefault(k, v)
    return msg, finish, usage, model, sorted(keys), n


def chat(model, prompt):
    """Send `prompt` as one user message to `model` on ARC. Returns (reply text, record of the call)."""
    key = os.environ.get("ARC_LLM_API_KEY")
    if not key:
        raise SystemExit("no ARC key: export ARC_LLM_API_KEY in your shell, then rerun")
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.time()
    # READ_TIMEOUT: Jun "2. a three minutes" (2026-11-23), after a dead connection held a search for eight hours
    r = requests.post(ARC_URL, json=body, stream=True, timeout=READ_TIMEOUT,
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    r.raise_for_status()
    msg, finish, usage, served, keys, n = assemble_sse(r.iter_lines())
    reasoning = msg.get("reasoning") if msg.get("reasoning") is not None else msg.get("reasoning_content")
    record = {"model": model, "served_model": served, "prompt": prompt, "content": msg.get("content") or "",
              "reasoning": reasoning, "usage": usage, "finish_reason": finish, "streamed": True,
              "max_tokens": None, "temperature": None, "n_chunks": n, "delta_keys": keys,
              "seconds": round(time.time() - t0, 1)}
    return record["content"], record
