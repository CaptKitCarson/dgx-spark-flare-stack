#!/usr/bin/env python3
"""Uncached, exact-token prefill/TTFT probe for transport comparisons.

Builds prompts of exact token length via the server's /tokenize endpoint, then runs
cold /v1/completions requests (each prompt is unique, so cached_tokens must be 0)
and reports TTFT and effective prefill tok/s. Usage:

  python3 bench-prefill.py LABEL [--url http://127.0.0.1:8002]
      [--model qwen4-35b-a3b] [--out-dir ./results]
"""
import argparse
import json
import pathlib
import statistics
import time
import urllib.request
import uuid

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("label", nargs="?", default="prefill", help="result label (file name stem)")
ap.add_argument("--url", default="http://127.0.0.1:8002",
                help="server base URL (default: %(default)s)")
ap.add_argument("--model", default="qwen4-35b-a3b", help="model name (default: %(default)s)")
ap.add_argument("--out-dir", default="./results", help="output directory (default: %(default)s)")
args = ap.parse_args()

BASE = args.url.rstrip("/")


def post(path, payload):
    return urllib.request.urlopen(urllib.request.Request(BASE + path,
        json.dumps(payload).encode(), {"Content-Type": "application/json"}), timeout=300)


def run(length):
    text = uuid.uuid4().hex + "\n" + ("A harbor station records wind speed, tide height, and vessel arrivals every hour.\n" * 2600)
    with post("/tokenize", {"model": args.model, "prompt": text}) as response:
        tokens = json.load(response)["tokens"][:length]
    assert len(tokens) == length
    start = time.monotonic(); first = None; usage = None
    with post("/v1/completions", {"model": args.model, "prompt": tokens, "max_tokens": 1,
        "temperature": 0, "ignore_eos": True, "stream": True,
        "stream_options": {"include_usage": True}}) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]": continue
            event = json.loads(line[6:])
            if event.get("usage"): usage = event["usage"]
            for choice in event.get("choices", []):
                if choice.get("text") or choice.get("finish_reason"):
                    first = first or time.monotonic()
    assert first and usage and usage["prompt_tokens"] == length, usage
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    assert cached == 0, usage
    return {"tokens": length, "ttft_s": first - start,
            "effective_prefill_tok_s": length / (first - start), "cached_tokens": cached}


run(2048)  # warmup
rows = []
for length in (8192, 32768):
    samples = [run(length) for _ in range(3)]
    row = {"tokens": length, "samples": samples,
           "ttft_s": statistics.median(x["ttft_s"] for x in samples),
           "effective_prefill_tok_s": statistics.median(x["effective_prefill_tok_s"] for x in samples)}
    rows.append(row)
    print(json.dumps(row), flush=True)
out_dir = pathlib.Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / f"prefill-{args.label}.json"
out_path.write_text(json.dumps({"label": args.label, "url": BASE, "model": args.model, "rows": rows}, indent=2),
                    encoding="utf-8")
print(f"wrote {out_path}", flush=True)