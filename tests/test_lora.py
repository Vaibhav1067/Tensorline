"""Multi-LoRA: a batch mixing several adapters (and the base model) must produce exactly what a
separate model with that adapter *merged into its weights* produces, on the eager path (CPU) and
inside CUDA graphs (GPU). Adapters are random, saved in the standard PEFT layout."""
import json
import os

import pytest
import torch
from safetensors.torch import save_file

from tensorline.batch_engine import BatchEngine
from tensorline.engine import Engine, GenStats, SamplingParams
from tensorline.lora import TARGETS
from tests.test_batching import NO_STOP, PROMPTS, TINY


def make_adapter(model, path, seed, r, alpha, targets, std=0.05):
    """Random PEFT adapter. B is non-zero (unlike a fresh PEFT init) so it changes the output."""
    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for i, layer in enumerate(model.model.layers):
        for parent, pname in ((layer.self_attn, "self_attn"), (layer.mlp, "mlp")):
            for name in targets:
                lin = getattr(parent, name, None)
                if lin is None:
                    continue
                pre = f"base_model.model.model.layers.{i}.{pname}.{name}"
                tensors[f"{pre}.lora_A.weight"] = torch.randn(r, lin.in_features, generator=g) * std
                tensors[f"{pre}.lora_B.weight"] = torch.randn(lin.out_features, r, generator=g) * std
    os.makedirs(path, exist_ok=True)
    save_file(tensors, os.path.join(path, "adapter_model.safetensors"))
    json.dump({"r": r, "lora_alpha": alpha, "target_modules": list(targets), "peft_type": "LORA"},
              open(os.path.join(path, "adapter_config.json"), "w"))
    return path


def merged_engine(model_id, path, device):
    """Reference: a plain Engine whose weights have W += (alpha/r) B A merged in."""
    from tensorline.lora import load_peft
    eng = Engine(model_id, device=device)
    _, w = load_peft(path)
    with torch.no_grad():
        for (li, name), (A, B) in w.items():
            layer = eng.model.model.layers[li]
            lin = getattr(layer.self_attn, name, None) or getattr(layer.mlp, name)
            lin.weight += (B.double() @ A.double()).to(lin.weight.device, lin.weight.dtype)
    return eng


@pytest.fixture(scope="module")
def adapters(tmp_path_factory):
    base = Engine(TINY, device="cpu").model
    d = tmp_path_factory.mktemp("loras")
    return {"a": make_adapter(base, str(d / "a"), 1, 4, 8, ("q_proj", "v_proj")),
            "b": make_adapter(base, str(d / "b"), 2, 8, 8, TARGETS)}          # ranks differ: padded


def reference(model_id, adapters, jobs, device):
    out = {}
    for name in {n for _, n, _ in jobs}:
        eng = Engine(model_id, device=device) if name is None else merged_engine(model_id, adapters[name], device)
        for p, n, mt in jobs:
            if n == name:
                out[(p, n)] = "".join(eng.stream(p, SamplingParams(mt, stop_token_ids=NO_STOP), GenStats()))
    return out


def run_mixed(eng, jobs):
    import threading
    res = {}

    def go(p, n, mt):
        res[(p, n)] = "".join(eng.stream(p, SamplingParams(mt, stop_token_ids=NO_STOP, lora=n), GenStats()))
    ts = [threading.Thread(target=go, args=j) for j in jobs]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=120)
    return res


@pytest.mark.parametrize("kw", [dict(), dict(max_batched_tokens=5), dict(num_blocks=14)],
                         ids=["plain", "chunked-prefill", "preemption"])
def test_mixed_adapter_batch_matches_merged_weights(adapters, kw):
    jobs = [(p, n, 12) for p in PROMPTS[:5] for n in (None, "a", "b")]
    ref = reference(TINY, adapters, jobs, "cpu")
    eng = BatchEngine(TINY, device="cpu", **{"num_blocks": 128, "block_size": 4, **kw}, lora_adapters=adapters)
    got = run_mixed(eng, jobs)
    assert got == ref
    assert len({ref[(PROMPTS[1], n)] for n in (None, "a", "b")}) == 3        # adapters really differ
    assert eng.alloc.num_free == eng.alloc.num_blocks
    eng.shutdown()


def test_prefix_cache_is_per_adapter(adapters):
    """Same prompt on two adapters must not share KV blocks (their K/V differ)."""
    eng = BatchEngine(TINY, device="cpu", num_blocks=128, block_size=4, lora_adapters=adapters)
    p = "one two three four five six seven eight nine ten eleven twelve"
    outs = {}
    for n in (None, "a", "a", "b"):
        st = GenStats()
        outs.setdefault(n, []).append("".join(eng.stream(p, SamplingParams(6, stop_token_ids=NO_STOP, lora=n), st)))
        outs[n].append(st.cached_tokens)
    assert outs["a"][1] == 0 and outs["a"][3] > 0          # first "a" request: cold; second: hit
    assert outs["b"][1] == 0                                 # never served from "a"'s or base's blocks
    assert outs["a"][0] == outs["a"][2]
    eng.shutdown()


def test_unknown_adapter_rejected(adapters):
    eng = BatchEngine(TINY, device="cpu", num_blocks=32, block_size=4, lora_adapters=adapters)
    with pytest.raises(ValueError):
        list(eng.stream("hi", SamplingParams(3, lora="nope"), GenStats()))
    eng.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_qwen_mixed_adapters_in_cuda_graphs(tmp_path):
    """GPU, logits level: one batch holds 3 prompts x {base, a, b}. Prefill runs eagerly (grouped
    SGMV path), the next token is decoded by a CUDA-graph replay (per-row BGMV gather path), and
    both are compared with HF forwards of separate models that have each adapter merged into
    their weights. Merged and unmerged fp16 math round differently, so the check is a tolerance,
    plus proof that each adapter moves the logits far more than that tolerance."""
    from tensorline.cuda_graphs import CudaGraphDecoder
    from tensorline.lora import LoraSet
    from tensorline.paged import PagedModel, SeqChunk
    qwen = "Qwen/Qwen2.5-0.5B-Instruct"
    eng = Engine(qwen, device="cuda")
    adapters = {"a": make_adapter(eng.model, str(tmp_path / "a"), 1, 8, 16, ("q_proj", "v_proj"), 0.02),
                "b": make_adapter(eng.model, str(tmp_path / "b"), 2, 16, 16, ("q_proj", "o_proj", "down_proj"), 0.02)}
    prompts = ["Explain what a mutex is.", "List three colours.", "Say hello."]
    ids = [eng.tokenizer(eng.render_chat([{"role": "user", "content": p}])).input_ids for p in prompts]
    names = [None, "a", "b"]
    pm = PagedModel(eng.model, num_blocks=64, block_size=16)
    pm.lora = LoraSet(eng.model, adapters)
    gd = CudaGraphDecoder(pm, max_batch=16, max_blocks_per_seq=4)
    seqs = [(list(x), n, [4 * j + t for t in range(4)]) for j, (x, n) in
            enumerate((x, n) for x in ids for n in names)]
    with torch.inference_mode():
        pre = pm.forward([SeqChunk(x, 0, t, True, pm.lora.slot[n] if n else 0) for x, n, t in seqs]).float()
    nxt = pre.argmax(-1).tolist()
    for (x, _, _), tok in zip(seqs, nxt):
        x.append(tok)
    dec = gd.run([SeqChunk([x[-1]], len(x) - 1, t, True, pm.lora.slot[n] if n else 0) for x, n, t in seqs]).float()
    assert gd.replays == 1
    del pm, gd, eng
    torch.cuda.empty_cache()

    ref_pre, ref_dec = {}, {}
    for n in names:
        m = (Engine(qwen, device="cuda") if n is None else merged_engine(qwen, adapters[n], "cuda")).model
        with torch.inference_mode():
            for j, (x, sn, _) in enumerate(seqs):
                if sn == n:
                    out = m(torch.tensor([x], device="cuda")).logits[0].float()
                    ref_pre[j], ref_dec[j] = out[-2], out[-1]
        del m
        torch.cuda.empty_cache()
    for j in range(len(seqs)):
        for got, ref in ((pre[j], ref_pre[j]), (dec[j], ref_dec[j])):
            err = (got - ref).abs().max().item()
            assert err < 0.25, (j, err)
            assert got.argmax() == ref.argmax() or (ref.topk(2).values.diff().abs() < 0.1).item(), j
    for p in range(len(prompts)):                    # each adapter really changes the model
        base, a, b = (ref_dec[3 * p + k] for k in range(3))
        assert (a - base).abs().max() > 1.0 and (b - base).abs().max() > 1.0
