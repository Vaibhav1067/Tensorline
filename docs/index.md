---
title: Tensorline
---

# An LLM inference engine, built from scratch

Tensorline serves open-weight language models behind an OpenAI-compatible API. It has its own
scheduler, paged KV cache, CUDA-graph decoder and Triton kernels, and runs on a 6 GB laptop GPU.

![The live dashboard while the server handles a burst of requests](dashboard.gif)

- **75–99% of vLLM 0.34's throughput** on the same GPU, with a lower median time to first token on long prompts at 16 and 64 clients.
- **4.0× Ollama's throughput** on long prompts at 64 concurrent requests.
- **Token-identical** to a simple reference engine, checked with randomly generated workloads.

[Read how it was built](blog/building-tensorline.md), including the bugs, or go to the
[code on GitHub](https://github.com/Vaibhav1067/Tensorline).

![Throughput against vLLM, short requests](vs_vllm.svg)

## Run it

```bash
git clone https://github.com/Vaibhav1067/Tensorline && cd Tensorline
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e .
tensorline --model Qwen/Qwen2.5-0.5B-Instruct          # http://127.0.0.1:8000
```

## Read more

- [Benchmarks](BENCHMARKS.md): every optimisation with before and after numbers, including the ones that did not help.
- [Design](DESIGN.md): the life of one request, from the socket to the GPU and back.
- [Features](FEATURES.md): JSON mode, multi-LoRA, multi-model serving and the dashboard.
- [Testing](TESTING.md): how correctness is checked.
