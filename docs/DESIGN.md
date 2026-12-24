# Tensorline design: the life of one request

This document follows one chat request from the HTTP socket to the GPU and back. At each step
it explains what the code does, why it does it that way, and what was tried first. The README
has the numbers; this file has the reasoning.

File references are to [`tensorline/`](https://github.com/Vaibhav1067/Tensorline/blob/main/tensorline).

---

## 0. The shape of the system

```
HTTP client
  │  POST /v1/chat/completions  (SSE)
  ▼
server.py  ── asyncio event loop (uvicorn) ────────────────────────────┐
  │  render chat template, build SamplingParams                        │ tokens come back
  │  (+ JSON constraint, + LoRA adapter)                               │ as one batched
  ▼                                                                    │ call_soon_threadsafe
batch_engine.BatchEngine._submit  →  waiting queue (deque)             │ per step
                                        │                              │
                 scheduler thread (the only thread that touches the GPU)
                    _schedule → _step / _launch / _spec_step → _accept → _flush
                                        │
paged.PagedModel  (forward over a flattened token batch, paged KV cache)
  ├─ cuda_graphs.CudaGraphDecoder  (pure-decode steps: one graph replay)
  ├─ paged_attn (Triton)           (decode attention straight from KV blocks)
  ├─ fused (Triton)                (add+RMSNorm, RoPE)
  ├─ kernels/quant (Triton)        (int8/int4 weight matmuls)
  └─ lora                          (per-token adapter deltas)
```

There are two threads with very different jobs. The asyncio loop owns the sockets. The scheduler
thread owns the GPU. They share only two queues, guarded by one condition variable: `waiting` and
`_aborted`.

## 1. Arrival: `server.py`

1. **Routing.** `resolve(model)` picks the engine. With `--serve` that is a `ModelManager`
   (several models, LRU eviction under a VRAM budget). With one model, any name maps to it,
   unless the name is a loaded LoRA adapter, in which case the request runs on that adapter.
2. **Validation happens before any bytes are sent.** The `response_format` (JSON mode) is turned
   into a constraint object *before* the `StreamingResponse` starts. An SSE stream that has
   already sent `200 OK` cannot return a `400` any more.
3. **Prompt.** The model's own chat template renders the messages into the prompt.
4. **Release in `finally`.** The model is released in a `finally` around the SSE generator, so a
   client that disconnects mid-stream still releases its model reference and aborts its
   sequence.

## 2. Submission: `BatchEngine._submit`

The engine tokenises the prompt and builds a `Sequence`: token list, sampling params, an output
sink, and an empty block list. The sequence is appended to `waiting` and the scheduler is woken
with `notify()`. Nothing touches the GPU on the request thread.

If the request names a LoRA adapter, the sequence gets that adapter's slot number. It also gets
a **hash seed**, so its prefix-cache entries live in their own namespace (see section 4).

## 3. Scheduling: `_schedule` (every iteration)

This is iteration-level scheduling (the Orca idea): the batch is rebuilt on *every* step, so a
request can join or leave without waiting for the others.

1. **Aborts first.** Aborted sequences are dropped and their blocks freed.
2. **Running sequences, oldest first.** Each gets its next token (decode), or its next prompt
   chunk if it is still prefilling, under a per-step **token budget** (`max_batched_tokens`).
   Chunked prefill means a 4,000-token prompt cannot freeze everyone else's decode for a whole
   step.
3. **Out of KV blocks?** The engine **preempts the newest** running sequence: it frees that
   sequence's blocks, puts it back at the *front* of `waiting`, and recomputes it later.
   Recompute was chosen over swapping to CPU because on a 0.5B model, recomputing a prompt is
   cheaper than PCIe transfers. Prefix caching (section 4) usually hands the preempted sequence
   its own blocks back.
4. **Admission.** Waiting sequences are admitted first-come, first-served while budget, free
   blocks and `max_num_seqs` allow. A request that cannot fit *even alone* fails with an error
   instead of waiting forever. (The property tests check exactly this condition: an error is
   allowed only when the request is genuinely larger than the cache.)

## 4. Memory: the paged KV cache (`paged.py`)

- Each layer's K and V live in one pool, `[num_blocks + 1, 16, n_kv_heads, head_dim]`. A sequence
  owns a **block table**: a list of block ids, so its KV cache does not have to be contiguous.
  Memory is claimed 16 tokens at a time and returned the moment the sequence ends. With
  contiguous per-request buffers, you have to reserve `max_len` for every request; paging
  removes that waste (the vLLM idea).
- **The scratch block.** The `+1` block is a scratch sink. Padding rows in fixed-shape CUDA-graph
  batches write their K/V there, never into a real sequence's blocks. A test fills a bystander
  block with 7.0 and asserts that it is still 7.0 after 20 padded steps.
- **Prefix caching.** `BlockAllocator` is ref-counted. A *full* block gets a content hash chained
  over everything before it, `hash(parent_hash, 16 token ids)`, so equal hashes mean equal K/V.
  - When a block is freed it keeps its contents in an LRU free list. A new request walks its
    prompt block by block and takes references on blocks that match.
  - Blocks are evicted only when `allocate` needs the memory.
  - Shared blocks are never written, because a sequence writes only past its fully computed
    prefix.
  - The first block's parent is the sequence's hash seed. For a LoRA request that seed is the
    adapter's name, because the same text produces different K/V under different adapters.
- **int8 KV cache** (`--kv-cache-dtype int8`). K/V are stored as int8 with one fp16 scale per
  (token, KV head), using absmax over `head_dim`. That is 1.03 bytes per element instead of 2,
  so the same memory holds about 1.9× the tokens. On a 6 GB card, KV capacity is what limits
  concurrency.
  - Dequantisation happens *inside* the Triton attention kernel, as it loads each tile. The torch
    fallback paths dequantise the gathered blocks instead.
  - The fresh-prefill path attends to the just-computed full-precision K/V; only *later* reads
    see the int8 values. vLLM's fp8 KV cache works the same way.
  - Per-token scales (rather than per-block scales) mean appending a token never requires
    re-quantising its neighbours.

## 5. Execution: one forward pass for everyone (`PagedModel.forward`)

Every scheduled token from every sequence is flattened into one `[T, hidden]` matrix. The
QKV, O and MLP matmuls are therefore single large GEMMs shared by the whole batch. That sharing
is where batching gets its throughput. Only attention is per-sequence, and it takes three
shapes:

| Rows | Attention | Why |
|---|---|---|
| decode (1 token, has history) | Triton `paged_decode`: reads K/V blocks in place, online softmax over 64-token tiles, one program per (sequence, KV head) covering its whole GQA group | Gathering K/V into a padded buffer used to copy gigabytes per step at batch 64 |
| fresh prompts | all of them padded into one masked SDPA call per layer | One call per prompt took 680 ms for a batch of prompts; batching it took 171 ms |
| resumed chunks (chunked prefill / recompute) | SDPA against the cached context | Rare; kept simple |

GQA (14 query heads sharing 2 KV heads in Qwen2.5) is handled without copying K/V. A KV head's
query group is folded into SDPA's query-length axis. Passing `enable_gqa` together with a mask
instead had silently dropped SDPA onto its slow math kernel.

The residual adds are fused into the next RMSNorm (`add_rmsnorm`), and RoPE is applied in place.
Each saves a few kernel launches per layer, which matters because decode at this model size is
**launch-bound, not FLOP-bound**. `docs/timeline.svg` shows this directly.

## 6. Pure decode steps: CUDA graphs (`cuda_graphs.py`)

A decode step of a 0.5B model is a few hundred tiny kernels. Launching them from Python takes
longer than running them. A CUDA graph records the whole step once and replays it with one
launch.

Graphs need fixed shapes and fixed addresses:
- **Bucketing.** Batches are padded to power-of-two batch-size buckets and power-of-two
  block-table-width buckets. Padding rows point at the scratch block.
- **Inputs.** All inputs (token ids, positions, write slots, lengths, block tables, LoRA slots)
  live in one int64 device buffer per graph. They are filled by **one** pinned host-to-device
  copy.
- **Memory.** All graphs share one memory pool and one logits buffer. Graphs replay one at a
  time on the scheduler thread, so sharing is safe.
- **Captured at startup**, largest first, so early requests do not pay 50–100 ms of lazy capture.
  Lazy capture showed up as 1.8 s p99 TTFT.
- **Bug found by measurement.** Each capture's warm-up originally created its own CUDA stream,
  and each stream got its own cuBLAS workspace: 260 MiB leaked across 42 captures. One shared
  stream fixed it.

## 7. Choosing the token: `_accept`, overlap, speculation

- **Plain greedy** requests (no temperature, no constraint) take a bare argmax, which never has
  to leave the GPU. That enables the **overlap scheduler**:
  - Step t+1 is launched from step t's on-GPU argmax *before* step t's tokens are copied back.
    The readback uses double-buffered pinned memory and an event.
  - The CPU work of step t (detokenise, stream, retire) then overlaps the GPU running step t+1.
    That was worth +15.5% in-process.
  - A sequence that finishes at step t has wasted one token of compute at t+1. That cost is
    accepted.
- **Speculative decoding (prompt lookup).**
  - If the last 3 tokens appeared earlier in the context, the tokens that followed them become a
    draft.
  - Each draft token is an extra row in the *same* CUDA-graph decode batch, at its own position.
    The longest prefix that matches the model's own argmax is accepted, plus one bonus token. The
    output is therefore token-identical to plain greedy decoding, and a test asserts that.
  - Sequences whose lookups keep missing go "cold" and stop drafting, so open-ended text loses
    nothing.
- **Constrained (JSON) and sampled** requests take the general path: logits come back to the
  host and `sample()` runs.
  - A JSON constraint walks candidate tokens in descending logit order (top-32, then 512, then
    the full vocabulary only if needed). It keeps the first one whose text a character-level
    JSON/schema pushdown automaton accepts.
  - For greedy decoding this is exactly the argmax over valid tokens.
  - End-of-sequence is legal only once the document is complete, and nothing else is legal
    after that.
  - Token text is decoded *after an anchor token*, because SentencePiece drops a word-initial
    space when a token is decoded on its own.

## 8. LoRA: many fine-tunes, one base model (`lora.py`)

Each targeted linear layer keeps its base weight W and gets a stack of every adapter's A
`[r, in]` and B `[out, r]`. Slot 0 is all zeros, meaning the base model. Each token carries a
slot number, and the layer adds `B[slot] · (A[slot] · x)`.
- **Eager steps.** Rows are grouped by adapter, and each group does two small matmuls
  (SGMV-style).
- **Graph steps.** The slot ids are part of the graph's input buffer, and each row gathers its
  own A and B with `bmm` (BGMV-style). Shapes never change, so **one captured graph serves any
  mix of adapters**.
- **Ranks.** Adapters with different ranks are zero-padded to the largest rank.
- **Correctness.** A batch mixing two adapters and the base model must match three separate
  models with each adapter *merged into the weights*, under plain, chunked-prefill and
  preemption schedules.

## 9. Back to the client: `_flush`, `astream`, `detok.py`

The scheduler collects each step's outputs in a list. It hands them to the asyncio loop with
**one** `call_soon_threadsafe` per step, not one per token. The loop then pushes each token into
its request's queue.

`IncrementalDetokenizer` decodes with prefix/read offsets, so multi-byte characters split across
tokens come out whole. Tokens that pile up while the client is slow are coalesced into one SSE
event.

When the client disconnects, the generator's `finally` aborts the sequence, and on the next
iteration the scheduler frees its blocks.

## 10. Failure handling

- **Bad request.** An error while sampling one sequence (a broken constraint, impossible sampling
  parameters) ends that sequence only; the rest of the batch carries on.
- **Scheduler crash.** Any other exception inside a scheduler iteration fails every in-flight request
  with that error, rather than leaving clients hanging. It also frees their blocks.
- **Unload.** `shutdown()` stops the thread, fails queued requests, and drops every GPU tensor.
  A GPU test checks that VRAM returns to baseline across load/unload cycles.
- **Leak checks.** Every test that runs the engine ends by asserting
  `alloc.num_free == alloc.num_blocks`, meaning no KV block leaked.

## 11. How correctness is established

Nothing here is checked against hand-written expected strings. Everything is **differential**:
the paged forward is compared with Hugging Face logits, and the batch engine with the naive
engine. Graphs are compared on vs off, overlap on vs off, speculation on vs off, LoRA unmerged
vs merged, and int8 KV vs fp16 KV (within a tolerance). On top of that sit property-based
tests (`tests/test_properties.py`, `tests/test_constrain.py`) using
[Hypothesis](https://hypothesis.works):
- The allocator runs as a **state machine** against a reference model, over hundreds of random
  allocate/free/lookup/register sequences.
- The engine runs under **random workloads and random configs**: tiny caches, 3-token budgets,
  1–8 sequence caps, prefix caching on/off, clients disconnecting mid-stream. Every request
  that is not aborted must equal the naive engine's output, and no block may leak.
- The JSON matcher must accept every document `json.dumps` can produce, in several indent
  styles, and must reject hand-picked invalid ones.

## 12. Deliberate non-goals

- **Tensor parallelism:** there is one GPU.
- **Swapping preempted KV to CPU:** at this model size, recompute plus the prefix cache is
  cheaper.
- **A C++ or Rust engine:** the hot path is GPU kernels and the launch count, not the host
  language. Section 6 is the real fix for host overhead.
