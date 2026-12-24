# Tensorline

A from-scratch LLM inference and serving engine: a mini vLLM. Tensorline serves open-weight
models behind an OpenAI-compatible API, with continuous batching, a paged KV cache, CUDA-graph
decode, quantisation and multi-model serving. Every claim is backed by a reproducible benchmark.

[![ci](https://github.com/Vaibhav1067/Tensorline/actions/workflows/ci.yml/badge.svg)](https://github.com/Vaibhav1067/Tensorline/actions/workflows/ci.yml)

**[Website](https://vaibhav1067.github.io/Tensorline/)** · **[Blog post: how it was built](https://vaibhav1067.github.io/Tensorline/blog/building-tensorline.html)**

> Status: **all five planned phases complete, plus a sixth (see Roadmap).** Everything below was measured on one RTX 3050 Laptop GPU (6 GB).

![Live dashboard under load](docs/dashboard.gif)

**Highlights**
- **75–99% of vLLM 0.34's throughput** on the same GPU (same OS: both in WSL2), with lower median TTFT on long prompts; and **4.0× Ollama's throughput on long-context requests at 64 concurrency** (2,664 vs 672 tok/s; ~880-token unique prompts, 512 output tokens), faster even single-stream; 3.2× on short requests. Same model and GPU, run back to back.
- **80× over naive one-at-a-time serving** at peak (15.8 → 1,259 tok/s, back to back), through a paged KV cache, continuous batching and CUDA graphs; later optimisations reach 2,487 tok/s.
- **Serves a 3B model that does not fit in VRAM at fp16** (808 tok/s), using hand-written fused int4/int8 Triton kernels (int8: lossless perplexity).
- **int8 KV cache at +0.07% perplexity** (per-channel K smoothing), +44% throughput when KV memory is the limit; **multi-LoRA** serving inside CUDA graphs; **JSON-schema constrained decoding**.
- **Correctness by differential and property-based testing**: the paged engine is token-identical to a reference engine under chunked prefill, preemption, prefix sharing and overlapped scheduling, and Hypothesis-generated random workloads found and pinned down a scheduler livelock; 156 tests (the CPU subset runs in CI; GPU tests run locally).

## Quickstart

```bash
git clone https://github.com/Vaibhav1067/Tensorline && cd Tensorline
python -m venv .venv && .venv/Scripts/activate        # Windows; use bin/activate elsewhere
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e .[dev]
tensorline --model Qwen/Qwen2.5-0.5B-Instruct          # serves on http://127.0.0.1:8000
tensorline --engine naive                               # Phase 1 one-at-a-time baseline
tensorline --model Qwen/Qwen2.5-1.5B-Instruct --quant int4      # fused W4A16 kernels
tensorline --serve small=Qwen/Qwen2.5-0.5B-Instruct --serve big=Qwen/Qwen2.5-1.5B-Instruct:int4  # multi-model
tensorline --kv-cache-dtype int8                        # int8 KV cache: ~1.9x the tokens per GB
tensorline --lora pirate=adapters/pirate --lora french=adapters/french   # multi-LoRA: "model": "pirate"
```

Open `http://127.0.0.1:8000/` for the live dashboard. Defaults: CUDA graphs (pre-captured to
512 tokens), overlap scheduling, prefix caching and prompt-lookup speculation (`--spec-tokens 4`);
each has a flag to turn it off (`tensorline --help`).

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

Any OpenAI client works: `OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")`, including
`stop`, `max_completion_tokens` and `response_format` for JSON mode. `--api-key KEY` (or `TL_API_KEY`)
requires a bearer token on `/v1` and `/admin`; set it before exposing the server beyond localhost.

More: [features](docs/FEATURES.md) (JSON mode, multi-LoRA, multi-model, dashboard) ·
[benchmarks](docs/BENCHMARKS.md) · [design](docs/DESIGN.md) · [testing](docs/TESTING.md)

## Results

Reference hardware: one **RTX 3050 Laptop GPU (6 GB)**. Model: Qwen2.5-0.5B-Instruct, fp16, greedy.
Compared servers ran back to back on the same GPU with the same streaming client
([`bench/bench.py`](bench/bench.py)). Full tables, methodology, ablations and raw JSON are in
[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

**vs vLLM 0.34** (both inside WSL2, output tok/s)

![Tensorline vs vLLM](docs/vs_vllm.svg)

| Workload | Concurrency | vLLM | Tensorline | Tensorline / vLLM | vLLM TTFT p50 | Tensorline TTFT p50 |
|---|---:|---:|---:|---:|---:|---:|
| Short prompts | 1  | 134.7 | 133.6 | 99% | **22 ms** | 32 ms |
| Short prompts | 64 | **4,047** | 3,042 | 75% | **171 ms** | 403 ms |
| ~890-token prompts | 16 | **1,412** | 1,270 | 90% | 443 ms | **153 ms** |
| ~890-token prompts | 64 | **2,679** | 2,190 | 82% | 1,284 ms | **502 ms** |

vLLM is faster on throughput everywhere, and its lead grows with concurrency. Tensorline has the
lower median TTFT on long prompts.

**vs Ollama 0.35** (native Windows, ~880-token prompts, 512 output tokens)

![Tensorline vs Ollama, long-context requests](docs/vs_ollama_long.svg)

| Concurrency | Ollama tok/s | Tensorline tok/s | | Ollama TTFT p50 | Tensorline TTFT p50 |
|---:|---:|---:|---:|---:|---:|
| 1  | 118 | **127** | 1.07× | 115 ms | **77 ms** |
| 16 | 671 | **1,393** | 2.1× | 469 ms | **443 ms** |
| 64 | 672 | **2,664** | 4.0× | 32.8 s | **0.65 s** |

**What each piece bought**

| Change | Effect |
|---|---|
| Continuous batching + paged KV cache + CUDA graphs | 15.8 → 1,259 tok/s vs one-at-a-time serving |
| CUDA graphs alone (batch-16 decode step) | 448 launches → 1, GPU busy 31% → 97%, 22.9 → 8.3 ms |
| Overlap scheduler (batch 64, in-process) | +15.5% |
| Prefix caching (shared 1,000-token system prompt, 32 clients) | +54% throughput, p99 TTFT 4.6 → 0.9 s |
| Prompt-lookup speculation (copy-heavy text, 1 stream) | 1.9×, token-identical output |
| int8 KV cache (KV memory capped at 0.5 GB, 64 clients) | +44% throughput at +0.07% perplexity |
| int8 / int4 weights | a 3B model that does not fit at fp16 serves at 808 tok/s |

## Architecture

A walkthrough of one request through every component, with the reasoning behind each design choice: [`docs/DESIGN.md`](docs/DESIGN.md).

```
client ──HTTP/SSE──▶ FastAPI (asyncio loop) ──────submit──────▶ waiting queue
                               ▲                                          │
                               │ one wakeup per step, all tokens          ▼
                              ┌──────────── scheduler thread (owns the GPU) ─────────────┐
                              │ 1. running seqs: next token (decode) or next prompt chunk │
                              │    out of KV blocks? preempt newest seq, recompute later  │
                              │ 2. admit waiting seqs FCFS under token budget + free blocks│
                              │ 3. ONE forward pass over all scheduled tokens (flattened) │
                              │ 4. sample, stream tokens, retire finished seqs, free blocks│
                              └───────────────────────────────────────────────────────────┘
```

- [`tensorline/paged.py`](tensorline/paged.py): the paged KV cache and the forward pass. Each layer's
  K/V lives in a block pool `[num_blocks, 16, kv_heads, head_dim]`, and each sequence has a block
  table, so memory grows 16 tokens at a time and is freed when the sequence finishes. A step
  flattens every scheduled token from every sequence into one `[T, hidden]` matrix, so the
  QKV/O/MLP matmuls are shared. Only attention is per-sequence: decode tokens go through a Triton
  kernel ([`tensorline/paged_attn.py`](tensorline/paged_attn.py)) that reads K/V blocks in place,
  and prefill chunks run causal attention against their cached context. GQA is handled by folding a KV head's query group into SDPA's
  query axis, so K/V are never copied. The HF model supplies only the weights.
- [`tensorline/batch_engine.py`](tensorline/batch_engine.py): an iteration-level scheduler (Orca/vLLM
  style). Requests join and leave the batch on every step. Prompts longer than the token budget
  are **chunked** across steps, so a long prefill never stalls everyone's decode. When blocks run
  out, the newest sequence is **preempted**: its blocks are freed and it is recomputed later, and
  its stream continues seamlessly.
- [`tensorline/cuda_graphs.py`](tensorline/cuda_graphs.py): CUDA-graph capture and replay of
  pure-decode steps. Batches are padded to power-of-two buckets for batch size and block-table
  width. The common buckets are captured at startup and the rest on first use. All graphs share one memory pool and one
  logits buffer. Inputs go in with a single host-to-device copy, and padding rows write only to
  a reserved scratch KV block. Steps containing prefill run eagerly.
- **Output path** ([`tensorline/batch_engine.py`](tensorline/batch_engine.py) `astream`,
  [`tensorline/detok.py`](tensorline/detok.py)): there is no thread per request. Each step's
  tokens reach the asyncio loop in one batched wakeup and are detokenised incrementally. Tokens
  that back up are coalesced into one SSE event. A disconnected client's sequence is aborted
  and its blocks are freed.
- [`tensorline/engine.py`](tensorline/engine.py): model loading and the Phase 1 one-at-a-time loop,
  kept as `--engine naive` as the baseline.
- [`tensorline/server.py`](tensorline/server.py): `/v1/chat/completions` (streaming and
  non-streaming), `/v1/models`, `/health`, `/metrics`, the dashboard and the admin endpoints.
- **Prefix caching** ([`tensorline/paged.py`](tensorline/paged.py) `BlockAllocator`): each full
  block is addressed by a chained content hash, `hash(parent_hash, its 16 token ids)`. Equal hashes
  therefore mean equal K/V. A new request walks its prompt block by block and takes references on
  the cached blocks it matches, so prefill starts after the shared prefix. Blocks are
  ref-counted. When freed they keep their contents in an LRU free list, and they are evicted only
  when memory is needed. The same mechanism makes recompute preemption cheap: a preempted
  sequence usually finds its own blocks still cached. Shared blocks are never written, because a
  sequence writes K/V only past its fully computed prefix. A fully cached prompt recomputes its
  last block to obtain logits. Responses report `usage.prompt_tokens_details.cached_tokens`,
  matching the OpenAI API.
- **Observability** ([`tensorline/metrics.py`](tensorline/metrics.py)): `GET /metrics` serves
  Prometheus text format with no client library. Per model it reports running/waiting
  sequences, KV blocks (total/free/cached), steps, preemptions, generated and prompt tokens,
  prefix-cache hits, CUDA-graph replays, finish reasons, histograms of TTFT, request latency
  and batch size, plus model residency, memory and evictions.
- **Deployment**: a [`Dockerfile`](Dockerfile) on the CUDA runtime image
  (`docker run --gpus all -p 8000:8000 tensorline --model ... --quant int4`), and a CI workflow
  ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) that runs the CPU test suite on every
  push; GPU tests skip themselves there.

### Testing

Nothing is checked against hand-written expected strings. The paged engine must be
**token-identical** to a naive reference engine under chunked prefill, preemption, prefix sharing,
overlapped scheduling and speculation, and [Hypothesis](https://hypothesis.works) generates random
workloads and random configs on top. That approach has found real bugs, including a scheduler
livelock. The full list is in [`docs/TESTING.md`](docs/TESTING.md).

```bash
pytest -q                      # GPU tests skip themselves without CUDA; CI runs the CPU subset
```

## Roadmap

Each phase shipped finished and demoable, with benchmark numbers, before the next started.

1. **Single-model server** ✅: an OpenAI-compatible `/v1/chat/completions` with SSE streaming, a
   hand-written prefill/decode loop that matches HF `generate` token for token, and a CPU fallback.
2. **Continuous batching + KV-cache management** ✅: a paged KV cache (16-token blocks, block
   tables, ref-counted allocator), an iteration-level scheduler, chunked prefill, recompute
   preemption, automatic prefix caching, CUDA-graph decode, batched prefill attention, fused
   RMSNorm/RoPE kernels, and a thread-free streaming path.
3. **Quantisation + multi-model** ✅: W8A16/W4A16 with hand-written fused Triton kernels (my own
   instead of bitsandbytes, so they work inside CUDA graphs), a mixed-precision int4 policy chosen
   by a WikiText-2 ablation, a 3B model that does not fit at fp16 served on 6 GB, and a
   multi-model manager with VRAM budgeting, LRU eviction and verified leak-free unloading.
4. **Benchmark harness** ✅: an OpenAI-compatible streaming load generator (TTFT, p50/p99, tok/s
   vs concurrency, cache hits), back-to-back comparison scripts, perplexity evaluation, and
   comparisons against Ollama and vLLM (vLLM inside WSL2, where Tensorline runs too, same OS and GPU).
5. **Production polish** ✅: Prometheus `/metrics`, a live dashboard website, Docker, GitHub
   Actions CI, and README charts.
6. **Beyond the plan** ✅: an int8 KV cache with calibrated per-channel K smoothing, multi-LoRA
   serving inside CUDA graphs, JSON-schema constrained decoding, property-based tests, a
   profiler timeline of the decode step, a vLLM comparison, and [`docs/DESIGN.md`](docs/DESIGN.md).

**Possible next steps:** closing the gap to vLLM at high concurrency (FlashInfer-style batched
decode attention, a C++/CUDA sampler to cut per-step host work), draft-model speculative
decoding for open-ended text, and split-K (FlashDecoding-style) parallelism in the
paged-attention kernel for long contexts at small batch sizes.

## Stack: what and why

| Part | Choice | Why |
|---|---|---|
| Model execution, KV cache, scheduler | **Python + PyTorch** | Model weights, kernels, and the HF ecosystem are all in Python. The scheduler drives the GPU at every decode step, and putting it in another language would add a cross-language hop on the hottest path. vLLM and SGLang make the same choice. Python/dispatch overhead is real at this model size; batching amortises it and CUDA graphs remove most of it (448 launches per step down to 1), without changing language. |
| HTTP API | **FastAPI + uvicorn (asyncio)** | Async SSE streaming with many idle connections; it shares a process with the engine, so there is no IPC. |
| Load generator | **Python (httpx, asyncio)** | Good enough at the concurrency one 6 GB GPU can serve. |
| Custom kernels | **Triton** | Paged-attention, RMSNorm/RoPE and int8/int4 matmul kernels are written in Python syntax and compiled for the GPU, without a C++/CUDA toolchain on Windows. |
| Not Rust/Go for the engine | — | Rust (candle) and Go have no mature GPU tensor stack for transformer serving. Rewriting the model in either language would mean months on kernels instead of the systems problems: scheduling, memory management, and batching. |

## Hardware notes

6 GB of VRAM shapes the design. A 0.5B model in fp16 is about 1 GB of weights, which leaves about
4 GB for KV cache; that headroom is what makes large batches possible.
The 3B model only fits quantised. Without CUDA, everything falls back to CPU fp32.

## License

[MIT](LICENSE)
