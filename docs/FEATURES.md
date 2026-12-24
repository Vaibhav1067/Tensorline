# Features

How each feature works and how to use it. The numbers are in [BENCHMARKS.md](BENCHMARKS.md).

## Structured output (JSON mode)

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": "Describe Paris."}],
  "response_format": {"type": "json_schema", "json_schema": {"name": "city", "schema": {
    "type": "object", "required": ["city", "population"],
    "properties": {"city": {"type": "string"}, "population": {"type": "integer"}}}}}}'
```

`response_format` accepts `json_object` (any JSON object) or `json_schema`, using the subset real
requests rely on: types, properties (closed), required, items and enum. A character-level JSON
pushdown automaton ([`tensorline/constrain.py`](https://github.com/Vaibhav1067/Tensorline/blob/main/tensorline/constrain.py)) checks every candidate
token's text before it can be sampled. Candidates are walked in logit order: top-32, then 512, then
the whole vocabulary only if needed. For greedy decoding this is exactly the argmax over valid
tokens. EOS is allowed only once the document is complete. Constrained requests skip the on-GPU
argmax fast paths (overlap, speculation) but batch normally with everything else.

Property-based tests generate random JSON documents and require the matcher to accept every
one `json.dumps` can produce. Even a **random-weight** model is then forced to emit parseable,
schema-valid JSON. The tests found two real bugs while this was being built:
- `\u` escapes inside object keys were rejected.
- A schema whose enum held only strings still let a `-` start a number, which is a dead end that
  no continuation can complete.

## Multi-LoRA serving

```bash
tensorline --lora pirate=adapters/pirate --lora french=adapters/french
# then pick per request: "model": "pirate" | "french" | anything else = the base model
```

One copy of the base weights serves any number of LoRA adapters, **mixed freely within one
batch**, as in S-LoRA and Punica ([`tensorline/lora.py`](https://github.com/Vaibhav1067/Tensorline/blob/main/tensorline/lora.py)). Each targeted
linear layer keeps W and gets a stack of every adapter's A and B. Slot 0 is all zeros, which is
the base model. Each token carries a slot index:
- **Eager steps** group rows by adapter and run two small matmuls per adapter (SGMV-style).
- **CUDA-graph steps** put the slot ids into the graph's input buffer, and each row gathers its
  own A/B (BGMV-style). Shapes never change, so **one captured graph serves any mix of adapters**.
- Different ranks are zero-padded to the largest.
- The prefix cache is namespaced per adapter, because the same text has different K/V under
  different adapters.

Adapters load from the standard PEFT layout. The two demo adapters in [`adapters/`](https://github.com/Vaibhav1067/Tensorline/blob/main/adapters)
(4 MB each) were trained here with [`bench/train_lora.py`](https://github.com/Vaibhav1067/Tensorline/blob/main/bench/train_lora.py) by
**system-prompt distillation**:
1. Tensorline serves the base model *with* a style system prompt to generate 600 answers.
2. Answers where the 0.5B model ignored its system prompt are filtered out.
3. A rank-16 LoRA learns to answer that way *without* the prompt.

This takes about 3.5 minutes per adapter on the laptop GPU. Here is one batch with three adapters
and two held-out questions (first words of each answer, greedy):

| `model` | "How do I make tea?" | "What is a hash map?" |
|---|---|---|
| base | *Making tea is a simple process that involves several steps…* | *A hash map, also known as a hash table, is a data structure…* |
| `pirate` | *Ahoy there, matey! To make tea, you'll need a teapot…* | *…It's like a magical treasure map where you can f…* |
| `french` | *To make tea, you'll need a teapot, a teacup…* | *Un hash map, également appelé table hashée, est…* |

A 0.5B base model limits how strong a persona can get. On 4 held-out questions, the pirate
adapter showed its style 4/4 and the French adapter 3/4 (it answered the tea question in
English). Correctness is checked separately with random adapters
([`tests/test_lora.py`](https://github.com/Vaibhav1067/Tensorline/blob/main/tests/test_lora.py)). A batch mixing two adapters and the base model must
equal three separate models with each adapter **merged into the weights**, under plain,
chunked-prefill and preemption schedules. On the GPU, graph-decoded logits are compared with
merged references within fp16 tolerance.

## Multi-model serving

`tensorline --serve small=Qwen/Qwen2.5-0.5B-Instruct --serve big=Qwen/Qwen2.5-1.5B-Instruct:int4 --gpu-budget-gb 5`
serves several models from one GPU ([`tensorline/manager.py`](https://github.com/Vaibhav1067/Tensorline/blob/main/tensorline/manager.py)). A request's
`model` field picks the model, and models load on first use. A footprint estimate from the config
(per-layer bytes for the quant mode, plus KV cache) is checked against the budget, and the least
recently used *idle* model is evicted when the budget would be exceeded. Busy models are never
evicted; a load waits for one to go idle, then times out with a 503. Unloading stops the
scheduler and frees weights, KV cache and CUDA graphs. Admin: `GET /admin/models`,
`POST /admin/models/{name}/load|unload`.

## Dashboard

`http://localhost:8000/` serves a live dashboard ([`tensorline/static/dashboard.html`](https://github.com/Vaibhav1067/Tensorline/blob/main/tensorline/static/dashboard.html),
no external dependencies, light/dark). It shows tiles for output tok/s, the running batch and
queue, KV-cache use, prefix-cache hit rate and windowed TTFT percentiles; 2-minute charts of
throughput and batch size with hover readouts; a streaming chat playground that reports TTFT,
tok/s and cached prompt tokens per reply; model load/unload controls in multi-model mode; and a
load generator. The load generator runs inside the server (`POST /admin/burst`), because a
browser page can only hold 6 connections to one site. A warm 64-request burst there completes
8,192 tokens in 2.56 s (**3,205 tok/s**, TTFT 562 ms for all 64). The page reads `GET /api/stats`; Prometheus scrapes
`GET /metrics`.
