# Tensorline

A from-scratch LLM inference and serving engine — a mini vLLM. Tensorline serves open-weight
models behind an OpenAI-compatible API, and is built up phase by phase toward continuous batching,
a paged KV cache, quantisation and multi-model serving, with every claim backed by a reproducible
benchmark.

[![ci](https://github.com/Vaibhav1067/Tensorline/actions/workflows/ci.yml/badge.svg)](https://github.com/Vaibhav1067/Tensorline/actions/workflows/ci.yml)

> Status: **all five planned phases complete, plus a sixth (see Roadmap).** Everything below was measured on one RTX 3050 Laptop GPU (6 GB).

![Live dashboard under load](docs/dashboard.gif)

**Highlights**
- **75–99% of vLLM 0.34's throughput** on the same GPU (same OS: both in WSL2), with lower median TTFT on long prompts; and **4.0× Ollama's throughput on long-context requests at 64 concurrency** (2,664 vs 672 tok/s; ~880-token unique prompts, 512 output tokens), faster even single-stream; 3.2× on short requests. Same model and GPU, run back to back.
- **80× over naive one-at-a-time serving** at peak (15.8 → 1,259 tok/s, back to back), through a paged KV cache, continuous batching and CUDA graphs; later optimisations reach 2,487 tok/s.
- **Serves a 3B model that does not fit in VRAM at fp16** (808 tok/s), using hand-written fused int4/int8 Triton kernels (int8: lossless perplexity).
- **int8 KV cache at +0.07% perplexity** (per-channel K smoothing), +44% throughput when KV memory is the limit; **multi-LoRA** serving inside CUDA graphs; **JSON-schema constrained decoding**.
- **Correctness by differential and property-based testing**: the paged engine is token-identical to a reference engine under chunked prefill, preemption, prefix sharing and overlapped scheduling, and Hypothesis-generated random workloads found and pinned down a scheduler livelock; 138 tests (the CPU subset runs in CI; GPU tests run locally).

## Quickstart

```bash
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
`response_format` for JSON mode (see [Structured output](#structured-output-json-mode)).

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
client ──HTTP/SSE──▶ FastAPI (asyncio) ──▶ request thread ──submit──▶ waiting queue
                                                ▲                         │
                                       token ids│                         ▼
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
  QKV/O/MLP matmuls are shared. Only attention is per-sequence: decode tokens go through one
  batched SDPA call over K/V gathered via block tables, and prefill chunks run causal attention
  against their cached context. GQA is handled by folding a KV head's query group into SDPA's
  query axis, so K/V are never copied. The HF model supplies only the weights.
- [`tensorline/batch_engine.py`](tensorline/batch_engine.py): an iteration-level scheduler (Orca/vLLM
  style). Requests join and leave the batch on every step. Prompts longer than the token budget
  are **chunked** across steps, so a long prefill never stalls everyone's decode. When blocks run
  out, the newest sequence is **preempted**: its blocks are freed and it is recomputed later, and
  its stream continues seamlessly.
- [`tensorline/cuda_graphs.py`](tensorline/cuda_graphs.py): CUDA-graph capture and replay of
  pure-decode steps. Batches are padded to power-of-two buckets for batch size and block-table
  width, and each bucket's graph is captured lazily. All graphs share one memory pool and one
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
  non-streaming), `/v1/models`, `/health`.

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

Correctness is checked by **differential testing** against reference implementations
([`tests/test_batching.py`](tests/test_batching.py)):
- paged forward vs Hugging Face logits over prefill + decode with deliberately non-contiguous
  blocks, for both MHA (Llama) and GQA 14:2 with QKV bias (Qwen2);
- 16 concurrent requests through the batching engine are token-identical to the naive engine
  in four regimes: plain, forced chunked prefill (4-token budget), forced preemption (12 KV
  blocks), and a 2-sequence cap. Each run also asserts that no KV blocks leak;
- a request too large for the whole KV cache fails cleanly instead of hanging the scheduler;
- CUDA-graph decode vs eager decode, run for 20 steps across a block boundary with a padded
  batch (logits and argmax match). A bystander KV block is checked to stay untouched by padding
  rows, and the engine generates identical text with graphs on and off
  ([`tests/test_cuda_graphs.py`](tests/test_cuda_graphs.py));
- prefix caching ([`tests/test_prefix_cache.py`](tests/test_prefix_cache.py)): allocator
  ref-count, LRU and eviction invariants; cache-hit generations token-identical to caching off;
  the fully cached prompt edge case; and preemption combined with sharing, with no leaked blocks;
- streaming ([`tests/test_streaming.py`](tests/test_streaming.py)): incremental detokenisation
  equals full decoding, both token by token and coalesced, on two tokenizer families with
  multi-byte text; the batch engine's async API stream matches non-stream; an abandoned stream
  is aborted with every KV block returned;
- quantisation ([`tests/test_quant.py`](tests/test_quant.py)): round-trip error bounds and
  packing layout; fused kernels vs the dequantise reference over 30 shape/M combinations; kernels
  inside CUDA graphs; quantised paged forward vs HF forward; quantised engine graphs vs eager;
- multi-model ([`tests/test_manager.py`](tests/test_manager.py)): LRU eviction order, busy models
  never evicted, a single load under concurrent requests, over-budget rejection, HTTP
  routing/admin; on GPU, load/unload cycles return VRAM to baseline and the estimate matches the
  measured footprint within 15%;
- API tests: OpenAI response shape, and streamed output identical to non-streamed output;
- **property-based** ([`tests/test_properties.py`](tests/test_properties.py), [Hypothesis](https://hypothesis.works)):
  the block allocator runs as a state machine against a reference model over random
  allocate/free/lookup/register sequences, and the engine runs random workloads under random
  configs (2–16-token blocks, 3-token step budgets, 1–8 sequence caps, prefix caching on/off,
  clients disconnecting mid-stream). Every request that is not aborted must equal the naive
  engine's output, and no block may leak. It found a real bug: a request that fits at admission
  but outgrows the *whole* KV cache while generating used to preempt itself, recompute and loop
  forever (27k steps, no progress). It now fails with an error, with a regression test;
- int8 KV ([`tests/test_kv_int8.py`](tests/test_kv_int8.py)): round-trip error bound, Triton
  in-kernel dequantisation vs the torch path, and greedy agreement with the fp16 cache on Qwen;
- LoRA ([`tests/test_lora.py`](tests/test_lora.py)) and structured output
  ([`tests/test_constrain.py`](tests/test_constrain.py)): see their sections above;
- a GPU leak test caught 8 MiB of cuBLAS workspace leaking per model load (one per CUDA-graph
  capture stream); all engines now share one process-wide capture stream.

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
   vs concurrency, cache hits), back-to-back comparison scripts, perplexity evaluation, and a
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
| Model execution, KV cache, scheduler | **Python + PyTorch** | Model weights, kernels, and the HF ecosystem are all in Python. The scheduler drives the GPU at every decode step, and putting it in another language would add a cross-language hop on the hottest path. vLLM and SGLang make the same choice. Python/dispatch overhead is real at this model size (measured below); it is amortised by batching and next attacked with CUDA graphs rather than by changing language. |
| HTTP API | **FastAPI + uvicorn (asyncio)** | Async SSE streaming with many idle connections; it shares a process with the engine, so there is no IPC. |
| Load generator | **Python (httpx, asyncio)** for now | Good enough at the concurrency one 6 GB GPU can serve. If the client becomes the bottleneck in Phase 4, it gets rewritten in **Go** (goroutines, no GIL), and that check is part of the benchmark methodology. |
| Custom kernels (stretch) | **Triton** | Paged-attention and int8 matmul kernels are written in Python syntax and compiled for the GPU, without a C++/CUDA toolchain on Windows. |
| Not Rust/Go for the engine | — | Rust (candle) and Go have no mature GPU tensor stack for transformer serving. Rewriting the model in either language would mean months on kernels instead of the systems problems: scheduling, memory management, and batching. |

## Hardware notes

6 GB of VRAM shapes the design. A 0.5B model in fp16 is about 1 GB of weights, which leaves about
4 GB for KV cache; that headroom is what makes the batching experiments in Phase 2 meaningful.
1–3B models need the Phase 3 quantisation. Without CUDA, everything falls back to CPU fp32.
