# 2x DGX Spark Flare Stack

![2x DGX Spark Flare v0.7.5b Bit-Exact GB10 + ComfyUI v0.49.0 Benchmark Card](assets/flare-v075b-duo-dec17-bento.png)

100% stock upstream NVIDIA Flare `v0.7.5` + [`hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes) (`ba577682`, PR `#214` reverted for bit-exact `b12x` 4-warp GB10 prefill) running **Qwen4-35B-A3B** (WARMIND DUO) at **241.5 tok/s** (stock) / **238.8 tok/s** (steered) across **2x NVIDIA DGX Sparks (`GB10` / `SM121`)** over dual-rail ConnectX-7 RoCEv2, with automatic **TP2 ↔ TP1** GPU handoff when Spark 2 needs the GPU for ComfyUI/video/LoRA jobs. No forked engine, no patched kernels: every number below is measured off the upstream stack, with ComfyUI `v0.49.0` sharing the second Spark on demand.

## Verified benchmarks (Dec 17, 2026 — `ba577682` bit-exact GB10 prefill)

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

## Architecture

```mermaid
flowchart LR
    C1["OpenAI / Anthropic clients"] --> P["flare-prod-proxy :8000"]
    P -->|"qwen4-35b-a3b-warmind, -auto"| W["warmind-gateway :4000 (optional)"]
    P -->|"qwen4-35b-a3b + legacy aliases"| F["Flare v0.7.5 :8002"]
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
| `qwen4-35b-a3b` | canonical name, stock upstream |
| `qwen4-35b-a3b-warmind` | steering pinned to `1.0` |
| `qwen4-35b-a3b-auto`, `warmind-auto` | adaptive steering via the optional `warmind-gateway` (`:4000`) |
| `EXTRA_MODEL_ALIASES` | your own legacy client names, mapped to the backend model |

## Why it's fast

- **3B-active MoE across 2x GB10**: Qwen4-35B-A3B activates ~3B parameters per token; NVFP4 weights with CSF quantization are split tensor-parallel (TP2) over two GB10 GPUs joined by dual-rail ConnectX-7 RoCEv2 (~546 GB/s aggregate), so decode stays bandwidth-bound and both GPUs pull their share.
- **DFLASH-2 speculative decoding**: the MTP draft head proposes 7 tokens per step (`mtp-draft-tokens 7`), verified in a single target pass, multiplying effective decode rate without extra forwards.
- **Flare `v0.7.5` tuned for SM121**: HC-MXFP8 compute path, 3-stage PDL (programmatic dependent launch), and 109 CUDA graphs per rank keep launch overhead off the critical path.
- **Inline WARMIND steering + 250 GB NVMe prefix cache**: steering is applied inline at decode speed (238.8 tok/s steered vs 241.5 stock, ~1.1% overhead), and the 250 GB NVMe prefix cache serves long contexts warm (96.8% hit rate, 24.7 ms warm TTFT p50 through the proxy).

## Quickstart

### Prerequisites

- 2x NVIDIA DGX Spark (`GB10` / `SM121`) on the same stack image
- Passwordless SSH between the two Sparks, with host aliases `spark-primary` and `spark-secondary` in `~/.ssh/config`
- ConnectX-7 dual-rail RoCEv2 link between the two Sparks
- NVIDIA Flare `v0.7.5` ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference))
- [`hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes) at `ba577682` (bit-exact `b12x` 4-warp GB10 prefill)
- Python 3.10+ (plus Pillow for `bench/visioncheck.py`)

### 1. Configure

```bash
cp .env.example .env
$EDITOR .env    # hosts, ports, model paths
```

### 2. Export model cores

```bash
scripts/export-qwen4-duo.sh    # exports the TP2 and TP1 cores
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

Results land in `./results/` as JSON.

## Repository layout

| Path | What it is |
|---|---|
| `proxy/flare-prod-proxy.py` | Production front for Flare on `:8000`: alias mapping, effort normalization, SSE passthrough, `/_proxy/stats`, `/_proxy/drain`, `/health` |
| `proxy/comfyui-auto-proxy.py` | Auto-waking ComfyUI proxy on `:8188`: TP2 ↔ TP1 handoff via `sparks-mode.sh`, passive probes, idle auto-return |
| `bench/` | Decode, cold-prefill, tool-calling, and vision probes behind the numbers above |
| `scripts/` | `sparks-mode.sh`, `video-window.sh`, `export-qwen4-duo.sh` |
| `systemd/` | systemd user units for the two proxies |
| `assets/` | Benchmark hero image |
| `.env.example` | Annotated configuration template |
| `LICENSE` | MIT |

## Upstream credits

This stack runs stock upstream software; full credit to:

- [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference): the Flare inference engine (`v0.7.5`)
- [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes): Qwen4-35B-A3B recipes (`ba577682`)
- [JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid](https://github.com/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid): the NVFP4 hybrid checkpoint
- [Qwen](https://github.com/QwenLM): the Qwen4-35B-A3B model family
- [jcartu](https://github.com/jcartu): WARMIND steering
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI): the image/video generation backend (`v0.49.0`)

## License

MIT, see [LICENSE](LICENSE). Upstream projects retain their own licenses.