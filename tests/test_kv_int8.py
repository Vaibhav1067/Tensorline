"""int8 KV cache: storage round trip, the Triton kernel's in-kernel dequantisation, and the engine
end to end (CPU tiny model always; Qwen on CUDA)."""
import pytest
import torch

from tensorline.batch_engine import BatchEngine
from tensorline.engine import Engine
from tensorline.paged import PagedModel, SeqChunk
from tests.test_batching import PROMPTS, TINY, run_concurrent

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def tiny():
    return Engine(TINY, device="cpu")


def test_store_load_round_trip(tiny):
    pm = PagedModel(tiny.model, num_blocks=8, block_size=4, kv_dtype="int8")
    assert pm.k_cache[0].dtype == torch.int8
    x = torch.randn(10, pm.n_kv, pm.head_dim) * torch.logspace(-3, 2, 10)[:, None, None]  # wide ranges
    slots = torch.tensor([0, 1, 2, 5, 6, 7, 9, 12, 30, 31])
    pm._store(pm.k_cache[0], pm.k_scale[0], slots, x)
    back = pm._load(pm.k_cache[0].view(-1, pm.n_kv, pm.head_dim),
                    pm.k_scale[0].view(-1, pm.n_kv), slots)
    step = x.abs().amax(-1, keepdim=True) / 127                 # per-(token, head) quantum
    assert torch.all((back - x).abs() <= step / 2 + 1e-6)


def test_bytes_per_block_halves(tiny):
    fp, q = (PagedModel.bytes_per_block(tiny.model, 16, kv) for kv in ("auto", "int8"))
    d = tiny.model.model.layers[0].self_attn.head_dim
    elem = next(tiny.model.parameters()).element_size()
    assert q / fp == pytest.approx((d + elem) / (d * elem))


def test_paged_logits_close_to_fp(tiny):
    """Prefill then decode through an int8 cache stays close to the full-precision cache."""
    ids = tiny.tokenizer("the quick brown fox jumps over the lazy dog").input_ids
    out = {}
    for kv in ("auto", "int8"):
        pm = PagedModel(tiny.model, num_blocks=8, block_size=4, kv_dtype=kv)
        seq, table = list(ids), [3, 1, 6, 0, 2]
        logits = [pm.forward([SeqChunk(seq[:5], 0, table, True)]),           # fresh prefill
                  pm.forward([SeqChunk(seq[5:], 5, table, True)])]           # resumed: reads cache
        for t in (11, 12, 13):                                                # decode: reads cache
            seq.append(t)
            logits.append(pm.forward([SeqChunk([t], len(seq) - 1, table, True)]))
        out[kv] = torch.cat(logits)
    torch.testing.assert_close(out["int8"], out["auto"], atol=0.05, rtol=0.05)


def test_engine_int8_kv_cpu(tiny):
    eng = BatchEngine(TINY, device="cpu", num_blocks=64, block_size=4, kv_dtype="int8")
    texts, stats = run_concurrent(eng, [(p, 9) for p in PROMPTS])
    assert all(s.completion_tokens == 9 for s in stats)
    assert eng.alloc.num_free == eng.alloc.num_blocks
    eng.shutdown()


def test_bad_kv_dtype(tiny):
    with pytest.raises(ValueError):
        PagedModel(tiny.model, num_blocks=4, kv_dtype="fp8")


@cuda
def test_triton_kernel_dequantises_like_torch():
    from tensorline import paged_attn
    torch.manual_seed(0)
    B, H, n_kv, D, BS, NB = 5, 14, 2, 64, 16, 6
    k = torch.randn(NB * B + 1, BS, n_kv, D, device="cuda", dtype=torch.float16)
    v = torch.randn_like(k)
    ks = k.float().abs().amax(-1) / 127
    vs = v.float().abs().amax(-1) / 127
    kq = torch.round(k.float() / ks[..., None]).to(torch.int8)
    vq = torch.round(v.float() / vs[..., None]).to(torch.int8)
    ks, vs = ks.half(), vs.half()
    q = torch.randn(B, H, D, device="cuda", dtype=torch.float16)
    tables = torch.randperm(NB * B, device="cuda")[:B * NB].view(B, NB)
    lens = torch.tensor([1, 17, 40, 77, 96], device="cuda")
    got = paged_attn.paged_decode(q, kq, vq, tables, lens, D ** -0.5, ks, vs)
    kd = (kq.half() * ks[..., None])                         # the same dequantised values
    vd = (vq.half() * vs[..., None])
    ref = paged_attn.paged_decode(q, kd, vd, tables, lens, D ** -0.5)
    torch.testing.assert_close(got, ref, atol=2e-3, rtol=2e-3)


@cuda
def test_qwen_int8_kv_greedy_agreement():
    """Greedy decoding with an int8 KV cache mostly reproduces the fp16 cache token for token.
    Not exact: quantisation error can flip a near-tie argmax and the texts then diverge."""
    prompts = ["Explain what a mutex is.", "List the planets in order.", "Write a haiku about GPUs.",
               "What is the capital of France? Answer in one sentence.", "Count from one to twenty."]
    out = {}
    for kv in ("auto", "int8"):
        eng = BatchEngine("Qwen/Qwen2.5-0.5B-Instruct", device="cuda", num_blocks=256, kv_dtype=kv,
                          graph_warmup_tokens=128)
        out[kv], _ = run_concurrent(eng, [(eng.render_chat([{"role": "user", "content": p}]), 48)
                                          for p in prompts])
        eng.shutdown()
        del eng
        torch.cuda.empty_cache()
    same_prefix = [len(_common_prefix(a, b)) / max(1, len(a)) for a, b in zip(out["auto"], out["int8"])]
    assert sum(same_prefix) / len(same_prefix) > 0.6, same_prefix


def _common_prefix(a: str, b: str) -> str:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return a[:n]
