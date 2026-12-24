---
title: "Building a mini vLLM on a 6 GB laptop GPU: what made it fast, and what broke"
description: "How a from-scratch LLM inference engine went from 16 to 2,487 tokens per second on an RTX 3050, and the bugs that only showed up when I measured."
---

Serving a language model one request at a time on my laptop gave me about 16 tokens per second, no matter how many people were asking. The GPU was not the problem. It was idle most of the time.

[Tensorline](https://github.com/Vaibhav1067/Tensorline) is the inference engine I built to understand why. It is a small version of what vLLM does: an OpenAI-compatible server with its own scheduler, KV cache and GPU kernels. On the same RTX 3050 (6 GB), with the same Qwen2.5-0.5B model, it now serves 64 clients at 2,487 tokens per second.

Here is what mattered, in order, and what went wrong along the way.

## 1. Stop making requests wait for each other

The naive server handles one request, finishes it, then starts the next. With 16 clients, the median wait for a first token was 92 seconds.

Continuous batching fixes that. The batch is rebuilt on every decode step, so a request joins as soon as it arrives and leaves the moment it finishes. This needs a KV cache that can grow and shrink per request. Tensorline uses 16-token blocks and a block table per sequence, the same idea as pages in virtual memory. When blocks run out, the newest request is evicted and recomputed later.

Median time to first token at 16 clients went from 92 seconds to about 0.3. (That run already includes the CUDA graphs from the next section.)

## 2. The GPU was waiting for Python

Batching made throughput scale, but each step was still slow. A profiler trace showed why:

![Eager decode keeps the GPU busy 31% of the time, a CUDA graph 97%](https://raw.githubusercontent.com/Vaibhav1067/Tensorline/main/docs/blog/timeline.png)

One decode step of a 0.5B model is about 450 tiny GPU kernels. Launching them one by one from Python takes longer than running them, so the GPU was busy only 31% of the time.

A CUDA graph records the whole step once and replays it with a single launch. GPU utilisation went to 97%, and a batch-16 step dropped from 22.9 ms to 8.3 ms. The catch is that graphs need fixed shapes, so batches are padded to power-of-two sizes and the padding rows write into a scratch block that nobody reads.

Together, batching, paging and graphs took peak throughput from 15.8 to 1,259 tokens per second, measured back to back. Later work on the host side, such as launching step *t+1* before reading back step *t*, brought it to 2,487 in a later run.

## 3. An int8 KV cache that lost quality, then didn't

On a 6 GB card, KV cache memory limits how many requests run at once. Storing it as int8 instead of fp16 fits 1.94 times the tokens.

My first version made perplexity 3.5% worse. Looking at the values explained it: a few channels in Qwen's keys are 10 to 100 times larger than the rest. Each token gets one scale, the outliers set it, and everything else is rounded to mush.

The fix borrows from SmoothQuant. Divide each key channel by a calibrated factor before storing it, and multiply the query by the same factor when reading. The dot product is unchanged, but the outliers no longer dominate the scale. The perplexity cost fell to 0.07%.

With KV memory capped at 0.5 GB and 64 clients, int8 was 44% faster, because it almost stopped evicting requests. When memory was not the limit, it was about 11% *slower*, so it is a flag and not the default.

## 4. How it compares

Against Ollama, on long prompts (about 880 tokens in, 512 out):

![Throughput against Ollama on long prompts](https://raw.githubusercontent.com/Vaibhav1067/Tensorline/main/docs/blog/vs_ollama_long.png)

At 64 clients that is 2,664 against 672 tokens per second. Ollama had 16 parallel slots here, because 64 slots made it much slower on this machine. It is also built for a different job: easy local use, not many concurrent clients.

vLLM is the harder test, so I ran both inside WSL2 on the same GPU:

![Throughput against vLLM on short prompts](https://raw.githubusercontent.com/Vaibhav1067/Tensorline/main/docs/blog/vs_vllm.png)

vLLM wins on throughput at every level I tested. Tensorline reaches 99% of it with one client and 75% with 64. On long prompts it reaches 82 to 95%, with a lower median time to first token at 16 and 64 clients. The gap grows with concurrency, and closing it is the next piece of work.

## 5. The bugs were the interesting part

**A benchmark that swung between 1,014 and 1,795 tokens per second.** Killing `ollama.exe` leaves its `llama-server.exe` child running, and orphans from earlier runs were holding 4.7 GB of GPU memory. Tensorline sizes its cache from free memory, so it was quietly starting with almost none.

**A request that never ended.** The engine is tested by generating random workloads with [Hypothesis](https://hypothesis.works) and comparing every output with the simple one-at-a-time engine. That found a prompt that fit in memory but whose *answer* outgrew the entire cache. The scheduler evicted it, recomputed it, ran out again, and looped forever.

**One client could fail everyone.** This one I found while preparing this post. Sending `top_p: 0` left no token with any probability, so sampling raised an exception. The scheduler's catch-all handler then failed every request in flight, not just the bad one. All my tests used valid parameters. Now an error in one request's sampling ends only that request.

The pattern in all three: the code looked right, and only measuring or generating odd inputs showed otherwise.

## What I would tell someone starting this

- **Build the slow, obvious version first and keep it.** It became the reference that every optimisation is tested against.
- **Profile before optimising.** I would not have guessed that the GPU was idle 69% of the time.
- **Only compare runs taken back to back.** Laptop clocks and power state move results more than many optimisations do.

These results are from one laptop GPU, mostly with one 0.5B model and greedy decoding. Larger models spend more time in the kernels themselves, so expect smaller gains from CUDA graphs there.

The code, raw benchmark data and a longer [design document](https://github.com/Vaibhav1067/Tensorline/blob/main/docs/DESIGN.md) are on [GitHub](https://github.com/Vaibhav1067/Tensorline). If you try it on a bigger GPU, I would like to see your numbers.

*This article was written with the help of AI. The benchmark numbers come from the raw results in the repository.*
