"""What does an int8 KV cache cost in quality? WikiText-2 perplexity measured *through the paged
KV cache*: each 1024-token window is fed in 64-token chunks, so every chunk after the first
attends to keys/values read back from the cache (int8 or fp16). Same windows for both.

    python bench/kv_perplexity.py --model Qwen/Qwen2.5-0.5B-Instruct --out bench/results/kv_ppl_qwen0.5b.json
"""
import argparse
import json
import math

import torch

from bench.perplexity import wikitext2_test
from tensorline.engine import Engine
from tensorline.paged import PagedModel, SeqChunk


@torch.inference_mode()
def paged_perplexity(pm: PagedModel, ids: list[int], window: int, chunk: int, max_windows: int) -> float:
    bs = pm.block_size
    table = list(range(-(-window // bs)))
    nll, count = 0.0, 0
    for w, start in enumerate(range(0, len(ids) - 1, window)):
        if w == max_windows:
            break
        seq = ids[start:start + window + 1]
        if len(seq) < 2:
            break
        inp, tgt = seq[:-1], torch.tensor(seq[1:], device=pm.device)
        for c0 in range(0, len(inp), chunk):
            part = inp[c0:c0 + chunk]
            logits = pm.forward([SeqChunk(part, c0, table, True)], all_rows=True)
            nll += torch.nn.functional.cross_entropy(logits.float(), tgt[c0:c0 + len(part)], reduction="sum").item()
            count += len(part)
    return math.exp(nll / count)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--max-windows", type=int, default=80)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    eng = Engine(a.model)
    ids = eng.tokenizer(wikitext2_test()).input_ids
    rows = []
    for kv, smooth in (("auto", False), ("int8", False), ("int8", True)):
        pm = PagedModel(eng.model, num_blocks=-(-a.window // 16) + 1, block_size=16, kv_dtype=kv)
        if not smooth:                                   # ablation: plain per-token int8
            pm.k_smooth = [None] * len(pm.k_smooth)
            pm.q_smooth = [None] * len(pm.q_smooth)
        ppl = paged_perplexity(pm, ids, a.window, a.chunk, a.max_windows)
        rows.append({"kv_dtype": kv, "k_smoothing": smooth, "ppl": ppl,
                     "bytes_per_token": PagedModel.bytes_per_block(eng.model, 16, kv) / 16})
        print(f"{a.model} kv={kv:5s} smooth={smooth!s:5s} ppl {ppl:.4f}  "
              f"KV bytes/token {rows[-1]['bytes_per_token']:.0f}", flush=True)
        del pm
        torch.cuda.empty_cache()
    if a.out:
        json.dump({"model": a.model, "window": a.window, "chunk": a.chunk, "max_windows": a.max_windows,
                   "dataset": "wikitext-2-raw-v1/test", "results": rows}, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
