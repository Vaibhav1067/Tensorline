# Testing

Correctness is checked by **differential testing** against reference implementations
([`tests/test_batching.py`](https://github.com/Vaibhav1067/Tensorline/blob/main/tests/test_batching.py)):
- paged forward vs Hugging Face logits over prefill + decode with deliberately non-contiguous
  blocks, for both MHA (Llama) and GQA 14:2 with QKV bias (Qwen2);
- 16 concurrent requests through the batching engine are token-identical to the naive engine
  in four regimes: plain, forced chunked prefill (4-token budget), forced preemption (12 KV
  blocks), and a 2-sequence cap. Each run also asserts that no KV blocks leak;
- a request too large for the whole KV cache fails cleanly instead of hanging the scheduler;
- CUDA-graph decode vs eager decode, run for 20 steps across a block boundary with a padded
  batch (logits and argmax match). A bystander KV block is checked to stay untouched by padding
  rows, and the engine generates identical text with graphs on and off
  ([`tests/test_cuda_graphs.py`](https://github.com/Vaibhav1067/Tensorline/blob/main/tests/test_cuda_graphs.py));
- prefix caching ([`tests/test_prefix_cache.py`](https://github.com/Vaibhav1067/Tensorline/blob/main/tests/test_prefix_cache.py)): allocator
  ref-count, LRU and eviction invariants; cache-hit generations token-identical to caching off;
  the fully cached prompt edge case; and preemption combined with sharing, with no leaked blocks;
- streaming ([`tests/test_streaming.py`](https://github.com/Vaibhav1067/Tensorline/blob/main/tests/test_streaming.py)): incremental detokenisation
  equals full decoding, both token by token and coalesced, on two tokenizer families with
  multi-byte text; the batch engine's async API stream matches non-stream; an abandoned stream
  is aborted with every KV block returned;
- quantisation ([`tests/test_quant.py`](https://github.com/Vaibhav1067/Tensorline/blob/main/tests/test_quant.py)): round-trip error bounds and
  packing layout; fused kernels vs the dequantise reference over 30 shape/M combinations; kernels
  inside CUDA graphs; quantised paged forward vs HF forward; quantised engine graphs vs eager;
- multi-model ([`tests/test_manager.py`](https://github.com/Vaibhav1067/Tensorline/blob/main/tests/test_manager.py)): LRU eviction order, busy models
  never evicted, a single load under concurrent requests, over-budget rejection, HTTP
  routing/admin; on GPU, load/unload cycles return VRAM to baseline and the estimate matches the
  measured footprint within 15%;
- API tests: OpenAI response shape, streamed output identical to non-streamed output, invalid and
  over-long requests rejected before a stream starts, errors after that reported in-band, and
  API-key auth;
- stop strings ([`tests/test_stop.py`](https://github.com/Vaibhav1067/Tensorline/blob/main/tests/test_stop.py)): Hypothesis splits random text into
  random deltas, and the streaming matcher must cut exactly where a character-by-character
  reference does;
- fault isolation: a request whose sampler raises gets its own error, and everything batched with
  it still matches the naive engine. (`top_p=0` used to raise there and fail every request in flight);
- **property-based** ([`tests/test_properties.py`](https://github.com/Vaibhav1067/Tensorline/blob/main/tests/test_properties.py), [Hypothesis](https://hypothesis.works)):
  the block allocator runs as a state machine against a reference model over random
  allocate/free/lookup/register sequences, and the engine runs random workloads under random
  configs (2–16-token blocks, 3-token step budgets, 1–8 sequence caps, prefix caching on/off,
  clients disconnecting mid-stream). Every request that is not aborted must equal the naive
  engine's output, and no block may leak. It found a real bug: a request that fits at admission
  but outgrows the *whole* KV cache while generating used to preempt itself, recompute and loop
  forever (27k steps, no progress). It now fails with an error, with a regression test;
- int8 KV ([`tests/test_kv_int8.py`](https://github.com/Vaibhav1067/Tensorline/blob/main/tests/test_kv_int8.py)): round-trip error bound, Triton
  in-kernel dequantisation vs the torch path, and greedy agreement with the fp16 cache on Qwen;
- LoRA ([`tests/test_lora.py`](https://github.com/Vaibhav1067/Tensorline/blob/main/tests/test_lora.py)) and structured output
  ([`tests/test_constrain.py`](https://github.com/Vaibhav1067/Tensorline/blob/main/tests/test_constrain.py)): see their sections above;
- a GPU leak test caught 8 MiB of cuBLAS workspace leaking per model load (one per CUDA-graph
  capture stream); all engines now share one process-wide capture stream.
