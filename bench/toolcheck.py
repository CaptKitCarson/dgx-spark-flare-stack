#!/usr/bin/env python3
"""Tool-calling check: five prompts with two available functions, scored on choosing
the right function with valid JSON arguments. Usage:

  python3 toolcheck.py [--url http://127.0.0.1:8002] [--model qwen4-35b-a3b]
"""
import argparse
import json
import urllib.request

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--url", default="http://127.0.0.1:8002",
                help="server base URL (default: %(default)s)")
ap.add_argument("--model", default="qwen4-35b-a3b", help="model name (default: %(default)s)")
args = ap.parse_args()

BASE = args.url.rstrip("/")
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city",
  "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}},
 {"type": "function", "function": {"name": "run_command", "description": "Run a shell command",
  "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
asks = [("What is the weather in Key West in fahrenheit?", "get_weather"), ("List the files in /tmp.", "run_command"),
 ("Is it raining in Miami right now?", "get_weather"), ("Show disk usage of the home directory.", "run_command"),
 ("Weather in Tokyo please, celsius.", "get_weather")]
ok = 0
for q, want in asks:
    body = {"model": args.model, "messages": [{"role": "user", "content": q}], "tools": tools, "tool_choice": "auto", "max_tokens": 4096}
    r = json.load(urllib.request.urlopen(urllib.request.Request(BASE + "/v1/chat/completions",
        json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=300))
    tc = r["choices"][0]["message"].get("tool_calls") or []
    good = bool(tc) and tc[0]["function"]["name"] == want and isinstance(json.loads(tc[0]["function"]["arguments"]), dict)
    ok += good
    print("OK " if good else "BAD", q, "->", [(t["function"]["name"], t["function"]["arguments"]) for t in tc])
print(f"TOOLS {ok}/5")