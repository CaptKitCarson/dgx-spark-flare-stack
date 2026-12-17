#!/usr/bin/env python3
"""Fixed-length streaming decode comparison at concurrency 1 and 4.

Streams a fixed 1024-token generation (ignore_eos) over SSE and measures TTFT and
decode tok/s at concurrency 1 and 4, three repeats each. Results are written as JSON
to --out-dir. Usage:

  python3 coding-recheck.py LABEL [--url http://127.0.0.1:8002/v1/chat/completions]
      [--model qwen4-35b-a3b] [--effort medium] [--temp 0] [--steering-scale 1.0]
      [--out-dir ./results]
"""
import argparse
import concurrent.futures
import json
import pathlib
import statistics
import time
import urllib.request

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("label", nargs="?", default="decode", help="result label (file name stem)")
ap.add_argument("--url", default="http://127.0.0.1:8002/v1/chat/completions",
                help="chat completions endpoint (default: %(default)s)")
ap.add_argument("--model", default="qwen4-35b-a3b", help="model name (default: %(default)s)")
ap.add_argument("--out-dir", default="./results", help="output directory (default: %(default)s)")
ap.add_argument("--temp", type=float, default=0.0, help="sampling temperature (default: %(default)s)")
ap.add_argument("--effort", default="medium", help="reasoning effort (default: %(default)s)")
ap.add_argument("--steering-scale", type=float, default=None,
                help="WARMIND steering_scale injected via core_parameters (default: not sent)")
args = ap.parse_args()


def request(index, limit=1024):
    body = {
        "model": args.model, "stream": True,
        "stream_options": {"include_usage": True}, "max_tokens": limit,
        "ignore_eos": True, "temperature": args.temp, "seed": 123 + index,
        "reasoning_effort": args.effort,
        "messages": [{"role": "user", "content":
            f"Write a complete Python implementation of an LRU cache, with type hints, "
            f"thread safety, expiration, statistics, and extensive unit tests. Variant {index}. "
            "Explain the design and provide the full code."}],
    }
    if args.steering_scale is not None:
        body["core_parameters"] = {"steering_scale": args.steering_scale}
    req = urllib.request.Request(args.url,
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.monotonic()
    first = last = None
    usage = None
    with urllib.request.urlopen(req, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content"):
                    last = time.monotonic()
                    first = first or last
    assert usage and first and last and usage["completion_tokens"] == limit, usage
    return {"tokens": limit, "ttft": first - start, "elapsed": time.monotonic() - start,
            "decode_seconds": last - first, "decode_tok_s": (limit - 1) / (last - first)}


request(0, 128)  # warmup
rows = []
for concurrency in (1, 4):
    for repeat in range(3):
        start = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            runs = list(pool.map(request, range(concurrency)))
        row = {"concurrency": concurrency, "repeat": repeat, "runs": runs,
               "aggregate_e2e_tok_s": sum(x["tokens"] for x in runs) / (time.monotonic() - start),
               "mean_decode_tok_s": statistics.mean(x["decode_tok_s"] for x in runs)}
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "runs"}), flush=True)
result = {"label": args.label, "model": args.model, "url": args.url, "tokens_per_request": 1024,
          "temperature": args.temp, "reasoning_effort": args.effort,
          "steering_scale": args.steering_scale, "ignore_eos": True, "rows": rows,
          "summary": {str(c): {"mean_decode_tok_s": statistics.mean(
              r["mean_decode_tok_s"] for r in rows if r["concurrency"] == c),
              "aggregate_e2e_tok_s": statistics.mean(
              r["aggregate_e2e_tok_s"] for r in rows if r["concurrency"] == c)} for c in (1, 4)}}
out_dir = pathlib.Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / f"tune-{args.label}.json"
out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result["summary"]), flush=True)
print(f"wrote {out_path}", flush=True)