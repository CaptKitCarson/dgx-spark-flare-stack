# 2x DGX Spark Flare Stack

![NemoChonk-95B v4 Unified on Two DGX Sparks](assets/nemochonk-95b-v4-dec31-bento.png)

## Production default: Mistral 5 NemoChonk-Nano-95B v4 Unified on NVIDIA Hyperflare `main` (`#1320`)

The public configuration targets Mistral 5 **NemoChonk-Nano-95B v4 Unified** (`aliasocracy/NemoChonk-Nano-95B-A7B-Preview-Flare-GB10`, `gb10-tp1+tp2-202612262213`) on NVIDIA Hyperflare `main` (`457614a` — adding `#1320` vision image-slot release fix, `#1639`, `#1641`, and `#1356` RoCE dual-ABI 15/16). A **single `57.8 GiB` unified core** (`MXFP8 draft_head`, `BF12 lm_head`, `MXFP8 GDP`, `DCP=2`, `C=32`, TP-sharded Pixtral vision) serves both two-box TP2 (`--memory-limit 94G --max-concurrency 32 --scheduler-policy throughput`) and single-Spark TP1 fallback (`--memory-limit 90G --max-concurrency 16`).

The Qwen4-35B DUO `v0.7.5b` stack remains available through the environment variables and the rollback workflow below. The production proxy also keeps the Qwen aliases so an existing deployment can roll back without changing client code.

### v1 → v2 → v3 → v4 Unified results (2× DGX Spark, `615.71.09 @ 2340 MHz`)

| Run | Verified result |
|---|---|
| **Zero-interference `v4` Unified (`Flare main` `#1320`)** | **`706.0 tok/s @ C32 / 64.1W (11.0 tok/s/W) / 487.9 @ C16 / 238.7 @ C4 / 86.5 C1 / 6,857 @ 64K / 6,767 @ 128K (79.9 dec/s) / 19.63M KV @ 94G / 20s boot / 5/5 tools / 8/8 × 2 vision`** |
| Live loaded `v4` (2× active `35–58K` workers) | `485.9 tok/s @ C32 / 416.9 @ C16 / 96.25% live proxy cache hit / 34.3 ms p50 warm TTFT` |
| Live loaded `v3` (`Flare v0.7.7`) | `523.3 tok/s @ C32 / 66.0W / 19.70M KV @ 94G / 91-98 tok/s cached @ 77-94K / ~6,300+ cold prefill` |
| `aliasocracy` unloaded `v3` card | `631.8 tok/s @ C32 / 6,841 @ 57K / 6,270 @ 488K / 25.80M KV uncapped` |
| Zero-interference `v2` sweep | `477.4 tok/s @ C16 / 62.7W / 93.3 C1 / 84.1 @ 128K / 18.56M KV` |

![NemoChonk-95B v4 Unified vs Qwen3.8-Flash-Next 125B Head-to-Head on Two DGX Sparks](assets/nemochonk-v4-vs-qwen38-dec31-bento.png)

> **Vision `#1320` + prefix-cache note:** Upgrading from `Flare v0.8.0` to `main` (`457614a` / `#1320`) fixes warm vision slot release immediately on fresh images; rotating out stale `v0.8.0` on-disk prefix-cache directories moves `visioncheck.py` cleanly to **8/8 Cold and 8/8 Warm back-to-back**.

Read the full write-up: [NemoChonk-95B v4 on two DGX Sparks](https://kitmobley.com/blog/nemochonk-95b-two-dgx-sparks/).

### v0.7.6–v0.7.10 and Claude Code operations

1. Match `flare-agent` `0.7.10` on both Sparks (`v0.7.10` also brings RoCE remote-write MR isolation, RDMA/SHM hardening, authenticated rendezvous, and TCP dead-peer detection).
2. **Pin `--max-concurrency 32` on TP2 (`16` on TP1) for `v0.7.10+`:** Flare `v0.7.10` PR `#1359` (*shed concurrency before context* on unified-memory GPUs) drops the default from `32` to `8` unless `--max-concurrency` is passed explicitly.
3. Pass `--kv-cache-limit memory` when using unified memory, and `--scheduler-policy throughput` for parallel multi-agent grinding (or `balanced` for interactive chat).
4. Do not pass `--prefix-cache-memory` on multi-host TP2. Flare `v0.7.6+` enforces a disk-only host prefix cache for that topology.
5. Pass Mistral 5 `high` effort through unchanged. Do not rewrite `high` to `xhigh`, because the Mistral 5 `chat_template.jinja` maps `xhigh` to `max`.
6. Advertise only the active canonical model on `GET /v1/models` with dynamic `1M` `max_model_len` and `flare` capabilities, while keeping legacy aliases accepted on inference routes and echoing back the caller's requested model ID.
7. Accept Claude Code's trailing `[1m]` model suffix, including case-insensitive forms, before alias lookup.
8. Recursively convert Anthropic `tool_reference` blocks in `/v1/messages` to text so `ToolSearch` does not trigger Flare's unsupported-content error.

## Architecture

```mermaid
flowchart LR
    C1["OpenAI / Anthropic clients"] --> P["flare-prod-proxy :8000"]
    P -->|"legacy steering aliases"| W["warmind-gateway :4000 (optional)"]
    P -->|"NemoChonk, Mistral 5, and Qwen4 aliases"| F["Flare main (#1320) :8002"]
    W --> F
    F --- S1["Spark 1: spark-primary (GB10)"]
    F --- S2["Spark 2: spark-secondary (GB10)"]
    S1 -.->|"TP2 over dual-rail ConnectX-7 RoCEv2"| S2

    C2["ComfyUI clients (UI / API / WS)"] --> CP["comfyui-auto-proxy :8188"]
    CP -->|"first request wakes"| SM["sparks-mode.sh tp1-fast"]
    SM -.->|"stop Flare TP2, boot Flare TP1"| S1
    CP --> CM["ComfyUI :8187 on Spark 2"]
    CM -.->|"idle 30m: can-auto-tp2 then tp2"| SM
```

### Model aliases (via `:8000`)

| Alias | Behaviour |
|---|---|
| `nemochonk-nano-95b`, `NemoChonk-Nano-95B-A7B-Preview`, `mistral-5-nano` | Mistral 5 production aliases |
| `qwen4-35b-a3b` | Qwen4 canonical name for rollback |
| `qwen4-35b-a3b-warmind` | Legacy steering alias; stripped safely on stock cores |
| `qwen4-35b-a3b-auto`, `warmind-auto` | Adaptive steering when supported, with a stock-core fallback |
| `EXTRA_MODEL_ALIASES` | Your own legacy client names, mapped to the backend model |

## Quickstart

### Prerequisites

- 2x NVIDIA DGX Spark (`GB10` / `SM121`) on the same stack image
- Passwordless SSH between the two Sparks, with host aliases `spark-primary` and `spark-secondary` in `~/.ssh/config`
- ConnectX-7 dual-rail RoCEv2 link between the two Sparks
- NVIDIA Flare `v0.7.10` ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference))
- Python 3.10+ (plus Pillow for `bench/visioncheck.py`)

### 1. Configure

```bash
cp .env.example .env
$EDITOR .env    # hosts, ports, model paths, and publisher settings
```

Set the Flare `v0.7.10` binary and the NemoChonk TP2 and TP1 package paths in `.env`. The Qwen4-35B DUO package and memory settings remain available as environment-variable overrides for rollback.

### 2. Export or provide model cores

Provide the NemoChonk TP2 and TP1 packages at identical paths on both Sparks. For the historical Qwen4 workflow, use:

```bash
scripts/export-qwen4-duo.sh    # exports the Qwen4 TP2 and TP1 cores
```

Tip: export the TP1 core with `--compile-workers 4` to keep compile time and memory sane.

### 3. Install services

```bash
mkdir -p ~/.config/systemd/user
cp systemd/*.service ~/.config/systemd/user/
systemctl --user daemon-reload
# then enable --now the units shipped in systemd/:
#   flare proxy on spark-primary, comfy proxy on spark-secondary
```

### 4. GPU modes

```bash
sparks-mode.sh status      # current mode across both Sparks
sparks-mode.sh tp2         # full tensor-parallel Flare (both GPUs)
sparks-mode.sh tp1         # single-GPU Flare, other GPU free for ComfyUI
sparks-mode.sh tp1-fast    # fast handoff: stop TP2, start ComfyUI, boot TP1 async
video-window.sh            # lease the GPU for video/LoRA jobs (blocks idle auto-return)
```

### 5. Run the bench suite

```bash
python3 bench/coding-recheck.py tp2-stock    --steering-scale 0.0
python3 bench/coding-recheck.py tp2-warmind  --steering-scale 1.0
python3 bench/bench-prefill.py tp2-cold
python3 bench/toolcheck.py    --url http://spark-primary:8000
python3 bench/visioncheck.py  --url http://spark-primary:8000 --effort xhigh
curl -s http://127.0.0.1:8000/_proxy/stats | python3 -m json.tool
```

Results land in `./results/` as JSON. The Qwen4 benchmark commands above are retained for rollback comparisons; use the NemoChonk configuration for the production default.

## Qwen4-35B DUO history: v0.7.5b benchmarks

![2x DGX Spark Flare v0.7.5b Bit-Exact GB10 + ComfyUI v0.49.0 Benchmark Card](assets/flare-v075b-duo-dec17-bento.png)

The following Qwen4-35B DUO results are preserved as a comparison and rollback history. They were measured on the upstream `v0.7.5` stack with the `ba577682` bit-exact GB10 prefill recipe, not on the NemoChonk production default.

### Verified benchmarks (Dec 17, 2026 - `ba577682` bit-exact GB10 prefill)

Zero-interference runs against `:8002` with `active=0`, GPU clock `2340 MHz`, driver `615.71.09`.

| Benchmark | TP2 (`KV = 13.34M`, `1,048,576` ctx, `74s` boot) | TP1 (`KV = 6.14M`, `32s` boot) |
|---|---|---|
| Coding `c1`, stock (steering `0.0`, no-think) | **241.5 tok/s** (`70 ms` TTFT) | 156.6 tok/s |
| Coding `c1`, WARMIND steered (`1.0`, no-think) | **238.8 tok/s** (`55 ms` TTFT) | 162.3 tok/s |
| Coding `c1`, effort `xhigh` | **150.1 tok/s** | 95.8 tok/s |
| Strict JSON (async spec grammar) | 65.4 tok/s | - |
| Cold prefill 13.8K (bit-exact `b12x`) | **8,282 tok/s** (`1.67s` TTFT) | 7,275 tok/s (`1.90s`) |
| Cold prefill 55.2K (bit-exact `b12x`) | **8,391 tok/s** (`6.58s` TTFT) | 7,492 tok/s (`7.37s`) |
| Hotel Lights x30 (`xhigh`, `c=4`, `v0.7.5`) | **23/30 (76.7%) @ 158.5 tok/s agg** | - |
| Tools | 5/5 | 5/5 |
| Vision | 8/8 (+20K stress) | 8/8 (+20K stress) |

- **Bit-exact GB10 prefill (`ba577682`):** Reverts PR `#214` (SM121 FP8 sparse attention), cutting GB10 prefill KL vs BF16 by **64.7%** (`0.439 → 0.155`, `cos = 1.000000`) with zero TP2 prefill penalty (`8,391 tok/s` @ 55.2K).
- Hotel Lights: **+32.0%** vs `v0.7.4` (`120.1 tok/s`), `0` errors.
- Live proxy telemetry: **24.7 ms** warm TTFT p50, **96.8%** prefix cache hit rate.

## Repository layout

| Path | What it is |
|---|---|
| `proxy/flare-prod-proxy.py` | Production front for Flare on `:8000`: alias mapping, capability detection, effort handling, SSE passthrough, `/_proxy/stats`, `/_proxy/drain`, `/health` |
| `proxy/comfyui-auto-proxy.py` | Auto-waking ComfyUI proxy on `:8188`: TP2 ↔ TP1 handoff via `sparks-mode.sh`, passive probes, idle auto-return |
| `bench/` | Decode, cold-prefill, tool-calling, and vision probes behind the numbers above |
| `scripts/` | `sparks-mode.sh`, `video-window.sh`, `export-qwen4-duo.sh` |
| `systemd/` | systemd user units for the two proxies |
| `assets/` | Benchmark hero images |
| `.env.example` | Annotated configuration template |
| `LICENSE` | MIT |

## Upstream credits

This stack builds on stock upstream software and the Local Inference Lab (LIL) community. Full credit to:

- NVIDIA Hyperflare team and [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference): the Flare inference engine (`v0.7.7`)
- Local Inference Lab (LIL) community: `aliasocracy`, `el8`, `JCartu` / `JMNI-Labs`, and the `hyperflare-recipes` and `flashinfer` contributors
- [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes): historical Qwen4-35B-A3B recipes (`ba577682`)
- [JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid](https://github.com/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid): the historical NVFP4 hybrid checkpoint
- [Qwen](https://github.com/QwenLM): the Qwen4-35B-A3B model family
- [jcartu](https://github.com/jcartu): historical WARMIND steering
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI): the image/video generation backend (`v0.49.0`)

## License

MIT, see [LICENSE](LICENSE). Upstream projects retain their own licenses.
