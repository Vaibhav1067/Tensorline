"""Train small demo LoRA adapters by system-prompt distillation, saved in PEFT format.

The base model answers ~300 generated questions *with* a style system prompt (served by
Tensorline itself, batched); a LoRA is then trained so the model answers the same way *without*
the system prompt. The adapter "is" the persona, and Tensorline serves several of them at once.

    python bench/train_lora.py --name pirate --style "You are a pirate. Always answer in pirate speak, matey."
    python bench/train_lora.py --name french --style "Always answer in French, whatever the question's language."
"""
import argparse
import os

os.environ.setdefault("USE_HUB_KERNELS", "0")   # transformers 5.x fetches Hub kernels in train mode

import itertools
import json
import random
import threading
import time

import torch
from safetensors.torch import save_file
from torch import nn

from tensorline.batch_engine import BatchEngine
from tensorline.engine import GenStats, SamplingParams

TOPICS = ["the ocean", "coffee", "a hash map", "the moon", "rain", "a good breakfast", "learning to code",
          "the history of maps", "how bridges stay up", "saving money", "volcanoes", "chess openings",
          "sleep", "the internet", "trains", "teamwork", "a compass", "bread", "storms", "music",
          "gravity", "a library", "mountains", "electric cars", "honey bees", "friendship", "the sun",
          "recycling", "a birthday party", "running a marathon"]
ASKS = ["Tell me about {}.", "Explain {} in two sentences.", "What is interesting about {}?",
        "Give me one tip related to {}.", "Describe {} to a child.", "Why do people like {}?",
        "Write a short note about {}.", "What should I know about {}?", "Summarise {} briefly.",
        "Share a fun fact about {}."]


class LoraWrap(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: int):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / base.in_features ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + ((x.float() @ self.A.T) @ self.B.T * self.scale).to(x.dtype)


def make_data(eng: BatchEngine, style: str, n: int, max_tokens: int):
    rnd = random.Random(0)
    qs = [a.format(t) for t, a in itertools.product(TOPICS, ASKS)]
    rnd.shuffle(qs)
    qs = [qs[i % len(qs)] for i in range(n)]     # beyond 300: sampled (temperature 0.7) second answers
    out = [None] * n
    sem = threading.Semaphore(32)

    def go(i):
        with sem:
            prompt = eng.render_chat([{"role": "system", "content": style}, {"role": "user", "content": qs[i]}])
            out[i] = "".join(eng.stream(prompt, SamplingParams(max_tokens, 0.7, 0.9), GenStats()))
    ts = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return list(zip(qs, out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--name", required=True)
    ap.add_argument("--style", required=True)
    ap.add_argument("--examples", type=int, default=300)
    ap.add_argument("--require", default=None,
                    help="keep only generated answers matching this regex (case-insensitive): a 0.5B model "
                         "ignores its system prompt part of the time, and those answers would teach the base style")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--out", default="adapters")
    a = ap.parse_args()

    t0 = time.perf_counter()
    eng = BatchEngine(a.model, device="cuda", kv_cache_gb=1.0, graph_warmup_tokens=256)
    data = make_data(eng, a.style, a.examples, a.max_tokens)
    n_gen = len(data)
    if a.require:
        import re
        data = [(q, r) for q, r in data if re.search(a.require, r, re.I)]
    print(f"generated {n_gen} examples in {time.perf_counter() - t0:.0f}s, kept {len(data)}; e.g. {data[0]}",
          flush=True)
    tok, model = eng.tokenizer, eng.model
    eng.shutdown()                       # frees the KV cache and graphs; we keep the weights
    del eng
    torch.cuda.empty_cache()
    model.train()
    for p in model.parameters():
        p.requires_grad_(False)
    targets = ("q_proj", "k_proj", "v_proj", "o_proj")
    wraps = {}
    for i, layer in enumerate(model.model.layers):
        for name in targets:
            w = LoraWrap(getattr(layer.self_attn, name), a.rank, a.alpha)
            setattr(layer.self_attn, name, w)
            wraps[(i, name)] = w
    params = [p for w in wraps.values() for p in (w.A, w.B)]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)

    # Train on the chat WITHOUT the system prompt; loss only on the assistant's tokens.
    examples = []
    for q, ans in data:
        prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt).input_ids
        a_ids = tok(ans + tok.eos_token if tok.eos_token else ans).input_ids
        examples.append((p_ids, a_ids))
    bs = 4                               # 151k-vocab logits dominate memory on a 6 GB card
    step = 0
    for ep in range(a.epochs):
        random.Random(ep).shuffle(examples)
        for b0 in range(0, len(examples), bs):
            batch = examples[b0:b0 + bs]
            L = max(len(p) + len(r) for p, r in batch)
            ids = torch.full((len(batch), L), tok.pad_token_id or 0, dtype=torch.long)
            lab = torch.full((len(batch), L), -100, dtype=torch.long)
            att = torch.zeros((len(batch), L), dtype=torch.long)
            for j, (p, r) in enumerate(batch):
                seq = p + r
                ids[j, :len(seq)] = torch.tensor(seq)
                lab[j, len(p):len(seq)] = torch.tensor(r)
                att[j, :len(seq)] = 1
            ids, lab, att = ids.cuda(), lab.cuda(), att.cuda()
            logits = model(input_ids=ids, attention_mask=att).logits.float()
            loss = nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), lab[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 10 == 0:
                print(f"epoch {ep} step {step} loss {loss.item():.3f}", flush=True)
            step += 1

    out = os.path.join(a.out, a.name)
    os.makedirs(out, exist_ok=True)
    tensors = {}
    for (i, name), w in wraps.items():
        pre = f"base_model.model.model.layers.{i}.self_attn.{name}"
        tensors[f"{pre}.lora_A.weight"] = w.A.detach().half().cpu().contiguous()
        tensors[f"{pre}.lora_B.weight"] = w.B.detach().half().cpu().contiguous()
    save_file(tensors, os.path.join(out, "adapter_model.safetensors"))
    json.dump({"peft_type": "LORA", "base_model_name_or_path": a.model, "r": a.rank, "lora_alpha": a.alpha,
               "target_modules": list(targets), "task_type": "CAUSAL_LM",
               "tensorline_style_prompt": a.style, "tensorline_filter": a.require, "examples": len(data),
               "epochs": a.epochs},
              open(os.path.join(out, "adapter_config.json"), "w"), indent=2)
    print(f"saved {out} in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
