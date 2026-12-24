---
title: "Building a mini vLLM on a 6 GB laptop GPU"
description: "How a from-scratch LLM inference engine went from 16 to 2,487 tokens per second on an RTX 3050, and the bugs that only showed up when I measured."
---

Load Qwen2.5-0.5B on my laptop, serve it one request at a time, and you get about 16 tokens per second. Send it 16 users at once and you still get about 16 tokens per second, except now most of them are staring at a blank screen.

The odd part is that the GPU, an RTX 3050 with 6 GB, spends most of that time doing nothing.

[Tensorline](https://github.com/Vaibhav1067/Tensorline) is my attempt to fix that from scratch. It's a small vLLM: its own scheduler, its own KV cache, its own GPU kernels, behind an OpenAI-compatible API. Same laptop, same model, and it now serves 64 clients at 2,487 tokens per second.

Most of that came from two ideas. The rest of the time went into bugs, so this post has both.

## Nobody should have to wait in line

The naive server takes a request, finishes it, takes the next one. With 16 clients the median wait for a *first* token was 92 seconds.

Continuous batching gets rid of the line. The batch is rebuilt on every single decode step, so a new request hops in straight away and a finished one leaves without holding up the rest.

The hard part is memory. Every request needs a KV cache, and you don't know in advance how long any of them will get. So I borrowed the trick operating systems use, which is also what vLLM does: split the cache into small blocks (16 tokens each) and give every sequence a table saying which blocks are its own. If blocks run out, the newest request gets kicked out and recomputed later.

That 92 seconds became 0.3. To be fair, that run also includes the next trick.

## 450 kernels, 31% busy

Batching helped throughput scale, but each step was still slower than it should have been. So I ran a profiler, and this came out:

![Eager decode keeps the GPU busy 31% of the time, a CUDA graph 97%](timeline.png)

Green is the GPU working. In the top half it's thin slivers with gaps in between; in the bottom half it's solid.

One decode step of a model this small is about 450 tiny kernels, and Python launches them one at a time. Launching takes longer than running, so the GPU was busy 31% of the time and waiting for Python the other 69%.

CUDA graphs solve exactly this. You record the whole step once, then replay it with one launch. Busy time went to 97% and a batch of 16 dropped from 22.9 ms per step to 8.3.

They're fussy, though. A graph only works for the exact shapes and addresses it was recorded with, so batches get padded up to powers of two, and the padding rows write into a junk block that nobody ever reads.

Put together, that took peak throughput from 15.8 to 1,259 tokens per second in back-to-back runs. A pile of smaller work on the CPU side, like launching the next step before reading back the current one, got it to 2,487 in a later run.

## The int8 cache that made the model dumber

With 6 GB, KV cache is what decides how many people you can serve. Store it in int8 rather than fp16 and nearly twice as many tokens fit (1.94x).

The first version worked, but perplexity got 3.5% worse. That's a lot for something that was supposed to be free.

The culprit was a handful of channels in Qwen's keys that are 10 to 100 times bigger than all the others. Each token gets one scale factor, those few channels decide what it is, and every other value gets squashed into a few integer steps.

SmoothQuant already had the answer for weights and activations, and it works on a cache too. Divide each key channel by a fixed factor before storing it, multiply the query by the same factor when you read it back. The dot product comes out the same, but the giants are gone. The loss went from 3.5% to 0.07%.

Is it faster? Depends. With the cache squeezed to 0.5 GB and 64 clients, it's 44% faster, because requests stop getting kicked out. With memory to spare, it's about 11% *slower*. So it's a flag, and it's off by default.

## Against Ollama and vLLM

Ollama first, with long prompts, about 880 tokens in and 512 out:

![Throughput against Ollama on long prompts](vs_ollama_long.png)

2,664 against 672 at 64 clients. Before anyone gets upset: Ollama had 16 parallel slots here because 64 made it far slower on this machine, and serving a crowd isn't really what it's for.

vLLM is the one that matters. It doesn't run on native Windows, so both servers went into WSL2 on the same GPU:

![Throughput against vLLM on short prompts](vs_vllm.png)

vLLM wins. Every level I tested. With one client I'm at 99% of its throughput, with 64 I'm at 75%. Long prompts are closer, 82 to 95%, and there Tensorline gets the median first token out sooner at 16 and 64 clients. But the gap clearly grows with load, and that's what I want to work on next.

## Things that broke

**The benchmark that couldn't make up its mind.** Same code, same machine: 1,014 tokens per second on one run, 1,795 on another. It turned out that killing `ollama.exe` doesn't kill the `llama-server.exe` it started. Leftovers from earlier runs were sitting on 4.7 GB of VRAM, and since Tensorline sizes its cache from whatever memory is free, it was starting up with next to nothing.

**The request that never finished.** I use [Hypothesis](https://hypothesis.works) to throw random workloads at the engine and compare every answer with the boring one-at-a-time version. It came up with a prompt that fit in memory but whose *reply* outgrew the entire cache. The scheduler kicked it out, recomputed it, ran out of room, kicked it out again, and would have kept going until I pulled the plug.

**`top_p: 0` took everyone down.** My favourite, and a recent one. With `top_p` at zero no token has any probability left, so sampling throws. Fair enough, except that the scheduler's catch-all then failed *every* request in flight. One weird client could cut off all the others. None of my tests had caught it because they all sent sensible values. Now only the request that asked for it is affected.

## If you want to build one

Write the slow version first and don't delete it. Mine is still in the repo, and it's what every optimisation gets checked against.

Profile before you touch anything. And only compare runs you did back to back, because a laptop on battery and the same laptop plugged in are two different computers.

One caveat on all of this: it's one laptop GPU, mostly one 0.5B model, greedy decoding. Bigger models spend more time inside the kernels, so CUDA graphs won't buy you as much there.

The code and raw benchmark files are [on GitHub](https://github.com/Vaibhav1067/Tensorline), along with a much longer [design doc](../DESIGN.md). If you run it on something bigger than a 3050, tell me what you get.
