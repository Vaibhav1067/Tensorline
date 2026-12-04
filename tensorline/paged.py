"""Paged KV cache and a paged-attention forward pass over Hugging Face weights.

The KV cache is a pool of fixed-size blocks per layer: `k[num_blocks, block_size, kv_heads, head_dim]`.
Each sequence owns a list of block ids (its block table), so memory is allocated in small
chunks as sequences grow and returned to a free list as soon as they finish. There is no
per-sequence max-length reservation and no fragmentation.

`PagedModel.forward` runs one engine step over a *flattened* batch: every scheduled token from
every sequence (a prefill chunk or a single decode token) is concatenated along one axis. The
linear layers (QKV, O, MLP) see one big matrix, and only attention is per-sequence:
  - decode tokens: one batched SDPA call over K/V gathered through the block tables;
  - prefill chunks: one causal SDPA call per chunk against that sequence's cached context.
Only the module weights are reused from HF (projections, norms, MLP, rotary embedding);
the attention, KV cache and batching are this file's.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import paged_attn
from .fused import add_rmsnorm, rope_


class BlockAllocator:
    """Ref-counted KV block allocator with automatic prefix caching.

    A *full* block is identified by a content hash chained over everything before it,
    hash(parent_hash, its 16 token ids), so equal hashes mean equal K/V contents. Freed blocks
    keep their contents and hash and sit in an LRU free list: a later request with the same
    prefix takes them back (`lookup`) instead of recomputing them, and they are evicted only
    when `allocate` needs the memory. Blocks shared by several sequences are only ever *read*:
    a sequence writes K/V only at positions past its fully computed (and therefore hashed)
    prefix.
    """

    def __init__(self, num_blocks: int, prefix_caching: bool = True):
        self.num_blocks = num_blocks
        self.prefix_caching = prefix_caching
        self._free: OrderedDict[int, None] = OrderedDict.fromkeys(range(num_blocks))  # LRU first
        self._ref = [0] * num_blocks
        self._hash_of: list[int | None] = [None] * num_blocks
        self._cached: dict[int, int] = {}            # content hash -> block id

    @property
    def num_free(self) -> int:
        """Blocks with no owner, including evictable cached ones."""
        return len(self._free)

    @property
    def num_cached(self) -> int:
        return len(self._cached)

    def allocate(self, n: int) -> list[int] | None:
        if n > len(self._free):
            return None
        out = []
        for _ in range(n):
            blk, _ = self._free.popitem(last=False)  # least recently freed
            h = self._hash_of[blk]
            if h is not None:                        # evict its cached contents
                del self._cached[h]
                self._hash_of[blk] = None
            self._ref[blk] = 1
            out.append(blk)
        return out

    def free(self, blocks: list[int]) -> None:
        # Tail blocks are the least shareable, so they go to the front of the LRU (evicted first).
        for blk in reversed(blocks):
            self._ref[blk] -= 1
            assert self._ref[blk] >= 0, f"double free of block {blk}"
            if self._ref[blk] == 0:
                self._free[blk] = None

    def lookup(self, h: int) -> int | None:
        """Take a reference on the cached block with content hash `h`, if any."""
        blk = self._cached.get(h) if self.prefix_caching else None
        if blk is None:
            return None
        if self._ref[blk] == 0:
            del self._free[blk]
        self._ref[blk] += 1
        return blk

    def register(self, blk: int, h: int) -> None:
        """Publish a fully computed block under its content hash."""
        if self.prefix_caching and h not in self._cached:
            self._cached[h] = blk
            self._hash_of[blk] = h


def block_hash(parent: int | None, tokens) -> int:
    return hash((parent, tuple(tokens)))


@dataclass
class SeqChunk:
    """One sequence's share of a step: tokens [start, start+n) at those positions."""
    token_ids: list[int]
    start: int              # position of first token == tokens already in the KV cache
    block_table: list[int]
    want_logits: bool       # True if the last token of this chunk should be sampled from
    lora: int = 0           # LoRA adapter slot (0 = base model)


class PagedModel:
    def __init__(self, hf_model, num_blocks: int, block_size: int = 16, kv_dtype: str = "auto"):
        self.hf = hf_model
        self.inner = hf_model.model
        cfg = hf_model.config
        attn0 = self.inner.layers[0].self_attn
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = attn0.head_dim
        self.group = self.n_heads // self.n_kv
        self.scale = attn0.scaling
        self.block_size = block_size
        self.num_blocks = num_blocks
        p = next(hf_model.parameters())
        self.device, self.dtype = p.device, p.dtype
        self.fast_attn = paged_attn.available() and self.device.type == "cuda"
        self.lora = None                  # a lora.LoraSet once adapters are installed
        # One extra block past the allocator's range: a scratch sink for the K/V writes of
        # padding rows in fixed-shape (CUDA-graph) batches. It is never part of a real sequence.
        self.scratch_block = num_blocks
        # kv_dtype="int8": K/V stored as int8 with one fp16 scale per (token, KV head), absmax over
        # head_dim. ~1.03 bytes/element instead of 2, so the same memory holds ~1.9x the tokens.
        if kv_dtype not in ("auto", "int8"):
            raise ValueError(f"kv_dtype must be 'auto' or 'int8', got {kv_dtype!r}")
        self.kv_int8 = kv_dtype == "int8"
        shape = (num_blocks + 1, block_size, self.n_kv, self.head_dim)
        cdt = torch.int8 if self.kv_int8 else self.dtype
        n = len(self.inner.layers)
        self.k_cache = [torch.zeros(shape, device=self.device, dtype=cdt) for _ in range(n)]
        self.v_cache = [torch.zeros(shape, device=self.device, dtype=cdt) for _ in range(n)]
        self.k_scale = [torch.ones(shape[:3], device=self.device, dtype=self.dtype) if self.kv_int8 else None
                        for _ in range(n)]
        self.v_scale = [torch.ones(shape[:3], device=self.device, dtype=self.dtype) if self.kv_int8 else None
                        for _ in range(n)]
        # Per-channel K smoothing for the int8 cache (see calibrate_k_smoothing).
        self.k_smooth: list = [None] * n          # [n_kv, d]: the cache stores K / s
        self.q_smooth: list = [None] * n          # [n_heads, d]: queries reading the cache use q * s
        if self.kv_int8:
            self.calibrate_k_smoothing()

    @torch.inference_mode()
    def calibrate_k_smoothing(self, alpha: float = 0.5) -> None:
        """Qwen2-style models have a few key channels (driven by the k_proj bias) that are 10-100x
        larger than the rest. A per-token int8 scale is then set by those channels and every other
        channel loses precision (+3.6% WikiText-2 perplexity on Qwen2.5-0.5B). So K is divided by a
        per-channel factor s = max|K|^alpha before quantisation, and queries that attend to the cache
        are multiplied by s: q.k == (q*s).(k/s), so attention is unchanged except for rounding
        (SmoothQuant's trick, applied to the KV cache). s is shared within each RoPE pair
        (i, i + d/2) because RoPE rotates a pair into itself. Calibrated once on fixed random tokens: the
        outlier channels are a property of the weights, not of the input."""
        g = torch.Generator().manual_seed(0)       # any text works; random ids keep it dependency-free
        ids = torch.randint(100, min(self.hf.config.vocab_size, 30000), (1, 512), generator=g).to(self.device)
        amax = {}
        hooks = [layer.self_attn.k_proj.register_forward_hook(
                 lambda m, i, o, li=li: amax.__setitem__(li, o.reshape(-1, o.shape[-1]).abs().amax(0)))
                 for li, layer in enumerate(self.inner.layers)]
        try:
            self.hf(ids)
        finally:
            for h in hooks:
                h.remove()
        half = self.head_dim // 2
        for li in range(len(self.inner.layers)):
            m = amax[li].float().view(self.n_kv, self.head_dim)
            m = torch.maximum(m[:, :half], m[:, half:]).repeat(1, 2)          # one factor per RoPE pair
            sm = m.clamp_min(1e-2).pow(alpha)
            sm = sm / sm.mean(-1, keepdim=True)
            self.k_smooth[li] = sm.to(self.dtype)
            self.q_smooth[li] = sm.repeat_interleave(self.group, 0).to(self.dtype)

    def _store(self, cache, scale, slots, x) -> None:
        """Write x [T, n_kv, d] to the cache slots (quantising when the cache is int8)."""
        flat = cache.view(-1, self.n_kv, self.head_dim)
        if scale is None:
            flat.index_copy_(0, slots, x)
            return
        xf = x.float()
        s = xf.abs().amax(-1).clamp_min(1e-8) / 127.0                  # [T, n_kv]
        flat.index_copy_(0, slots, torch.round(xf / s[..., None]).to(torch.int8))
        scale.view(-1, self.n_kv).index_copy_(0, slots, s.to(scale.dtype))

    def _load(self, cache, scale, idx) -> torch.Tensor:
        """cache[idx] in the model dtype (dequantised when the cache is int8)."""
        if scale is None:
            return cache[idx]
        return cache[idx].to(self.dtype) * scale[idx][..., None]

    @staticmethod
    def bytes_per_block(hf_model, block_size: int = 16, kv_dtype: str = "auto") -> int:
        cfg = hf_model.config
        a = hf_model.model.layers[0].self_attn
        elem = next(hf_model.parameters()).element_size()
        per_tok_head = a.head_dim + elem if kv_dtype == "int8" else a.head_dim * elem   # int8 + 1 scale
        return 2 * cfg.num_hidden_layers * block_size * cfg.num_key_value_heads * per_tok_head

    def _decode_attn(self, q, kc, vc, ks, vs, tables, lens, mask) -> torch.Tensor:
        """One query token per sequence -> [B, n_heads, d]. On CUDA: the Triton paged kernel reads
        K/V blocks in place. Otherwise: gather into a padded buffer + SDPA, folding each KV head's
        query group into SDPA's query axis (GQA without copying K/V)."""
        if self.fast_attn:
            return paged_attn.paged_decode(q, kc, vc, tables, lens, self.scale, ks, vs)
        B, NB = tables.shape
        L = NB * self.block_size
        kd = self._load(kc, ks, tables).view(B, L, self.n_kv, self.head_dim).transpose(1, 2)
        vd = self._load(vc, vs, tables).view(B, L, self.n_kv, self.head_dim).transpose(1, 2)
        qd = q.view(B, self.n_kv, self.group, self.head_dim)
        od = F.scaled_dot_product_attention(qd, kd, vd, attn_mask=mask, scale=self.scale)
        return od.reshape(B, self.n_heads, self.head_dim)

    def _expand_heads(self, x: torch.Tensor) -> torch.Tensor:
        """[P, L, n_kv, d] -> [P, n_heads, L, d], repeating each KV head for its query group."""
        P, L = x.shape[:2]
        x = x.permute(0, 2, 1, 3)[:, :, None].expand(P, self.n_kv, self.group, L, self.head_dim)
        return x.reshape(P, self.n_heads, L, self.head_dim)

    def _expand_kv(self, x: torch.Tensor) -> torch.Tensor:
        """[ctx, n_kv, d] -> [1, n_heads, ctx, d], repeating each KV head for its query group."""
        ctx = x.shape[0]
        x = x.transpose(0, 1)[:, None].expand(self.n_kv, self.group, ctx, self.head_dim)
        return x.reshape(1, self.n_heads, ctx, self.head_dim)

    def decode_core(self, ids, pos, slots, tables, lens, lora_ids=None) -> torch.Tensor:
        """Pure-tensor decode step for B sequences, one token each, with fixed shapes and no host
        syncs, so it can be captured in a CUDA graph. ids/pos/slots/lens: [B]; tables: [B, NB].
        Returns logits [B, vocab]."""
        B, NB = tables.shape
        L = NB * self.block_size
        mask = (torch.arange(L, device=ids.device)[None, :] < lens[:, None])[:, None, None, :]
        if self.lora is not None:
            self.lora.set_graph(lora_ids)
        x = self.inner.embed_tokens(ids)
        cos, sin = self.inner.rotary_emb(x[None], pos[None])
        cos, sin = cos[0].contiguous(), sin[0].contiguous()
        pending = None                    # previous sub-block's output, folded into the next norm
        for layer, kc, vc, ks, vs, ksm, qsm in zip(self.inner.layers, self.k_cache, self.v_cache,
                                                   self.k_scale, self.v_scale, self.k_smooth, self.q_smooth):
            attn = layer.self_attn
            h = add_rmsnorm(x, pending, layer.input_layernorm)      # x += pending; h = norm(x)
            q = attn.q_proj(h).view(B, self.n_heads, self.head_dim)
            k = attn.k_proj(h).view(B, self.n_kv, self.head_dim)
            v = attn.v_proj(h).view(B, self.n_kv, self.head_dim)
            rope_(q, k, cos, sin)
            self._store(kc, ks, slots, k if ksm is None else k / ksm)
            self._store(vc, vs, slots, v)
            od = self._decode_attn(q if qsm is None else q * qsm, kc, vc, ks, vs, tables, lens, mask)
            h = add_rmsnorm(x, attn.o_proj(od.reshape(B, -1)), layer.post_attention_layernorm)
            pending = layer.mlp(h)
        return self.hf.lm_head(add_rmsnorm(x, pending, self.inner.norm))

    @torch.inference_mode()
    def forward(self, chunks: list[SeqChunk], all_rows: bool = False) -> torch.Tensor:
        """Run one step. Returns logits [num_chunks_wanting_logits, vocab] in chunk order, or for
        every token when `all_rows` (used to score text, e.g. perplexity through the KV cache)."""
        dev, bs = self.device, self.block_size
        ids, pos, slots = [], [], []
        decode_rows, prefill = [], []           # decode: (row, chunk); prefill: (row0, chunk)
        for c in chunks:
            row0 = len(ids)
            for i, t in enumerate(c.token_ids):
                p_ = c.start + i
                ids.append(t)
                pos.append(p_)
                slots.append(c.block_table[p_ // bs] * bs + p_ % bs)
            (decode_rows if len(c.token_ids) == 1 and c.start > 0 else prefill).append((row0, c))
        T = len(ids)
        if self.lora is not None:
            self.lora.set_eager([c.lora for c in chunks for _ in c.token_ids], dev)
        ids_t = torch.tensor(ids, device=dev)
        pos_t = torch.tensor(pos, device=dev)
        slots_t = torch.tensor(slots, device=dev)

        if decode_rows:
            d_idx = torch.tensor([r for r, _ in decode_rows], device=dev)
            max_blocks = max(len(c.block_table) for _, c in decode_rows)
            d_tables = torch.tensor([c.block_table + [0] * (max_blocks - len(c.block_table))
                                     for _, c in decode_rows], device=dev)
            d_lens = torch.tensor([c.start + 1 for _, c in decode_rows], device=dev)
            L = max_blocks * bs
            d_mask = (torch.arange(L, device=dev)[None, :] < d_lens[:, None])[:, None, None, :]

        # Fresh prompts (start == 0) attend only to their own new tokens, whose K/V are the tensors
        # computed this step, so there is no cache gather. They are padded to the longest one and
        # share ONE masked SDPA call per layer (instead of one call per prompt).
        fresh = [(r0, c) for r0, c in prefill if c.start == 0]
        resumed = [(r0, c) for r0, c in prefill if c.start > 0]   # chunked prefill / recompute
        if fresh:
            P, Lp = len(fresh), max(len(c.token_ids) for _, c in fresh)
            lens = torch.tensor([len(c.token_ids) for _, c in fresh], device=dev)
            starts = torch.tensor([r0 for r0, _ in fresh], device=dev)
            ar = torch.arange(Lp, device=dev)
            valid = ar[None, :] < lens[:, None]                          # [P, Lp]
            gidx = torch.where(valid, starts[:, None] + ar[None, :], 0)   # padded row -> any real row
            f_mask = (ar[None, :] <= ar[:, None])[None] & valid[:, None, :]   # causal & real keys
            f_mask = f_mask[:, None]                                     # [P, 1, Lp, Lp]
            f_rows = gidx[valid]                                         # output rows, in order
        r_meta = []
        for r0, c in resumed:                                            # hoisted out of the layer loop
            n, ctx = len(c.token_ids), c.start + len(c.token_ids)
            bt = torch.tensor(c.block_table[:(ctx + bs - 1) // bs], device=dev)
            m = (torch.arange(ctx, device=dev)[None, :] <= (c.start + torch.arange(n, device=dev))[:, None])
            r_meta.append((r0, n, ctx, bt, m))

        x = self.inner.embed_tokens(ids_t)                       # [T, H]
        cos, sin = self.inner.rotary_emb(x[None], pos_t[None])    # [1, T, d]
        cos, sin = cos[0].contiguous(), sin[0].contiguous()
        pending = None                    # previous sub-block's output, folded into the next norm

        for layer, kc, vc, ks, vs, ksm, qsm in zip(self.inner.layers, self.k_cache, self.v_cache,
                                                   self.k_scale, self.v_scale, self.k_smooth, self.q_smooth):
            attn = layer.self_attn
            h = add_rmsnorm(x, pending, layer.input_layernorm)      # x += pending; h = norm(x)
            q = attn.q_proj(h).view(T, self.n_heads, self.head_dim)
            k = attn.k_proj(h).view(T, self.n_kv, self.head_dim)
            v = attn.v_proj(h).view(T, self.n_kv, self.head_dim)
            rope_(q, k, cos, sin)
            qc = q if qsm is None else q * qsm          # queries that read K back from the cache
            self._store(kc, ks, slots_t, k if ksm is None else k / ksm)
            self._store(vc, vs, slots_t, v)

            o = torch.empty_like(q)
            if decode_rows:
                # GQA without copying K/V: a decode step has one query per head, so the
                # `group` query heads sharing a KV head are folded into SDPA's query-length
                # axis: q [B, n_kv, group, d] against k [B, n_kv, L, d]. (Passing enable_gqa
                # with a mask instead drops SDPA to its slow math kernel.)
                B = len(decode_rows)
                o[d_idx] = self._decode_attn(qc[d_idx], kc, vc, ks, vs, d_tables, d_lens, d_mask)
            if fresh:
                qf = q[gidx].transpose(1, 2)                                   # [P, nh, Lp, d]
                kf = self._expand_heads(k[gidx])
                vf = self._expand_heads(v[gidx])
                of = F.scaled_dot_product_attention(qf, kf, vf, attn_mask=f_mask, scale=self.scale)
                o[f_rows] = of.transpose(1, 2)[valid]
            for row0, n, ctx, bt, m in r_meta:    # query i sees cached keys <= start + i
                kp = self._expand_kv(self._load(kc, ks, bt).view(-1, self.n_kv, self.head_dim)[:ctx])
                vp = self._expand_kv(self._load(vc, vs, bt).view(-1, self.n_kv, self.head_dim)[:ctx])
                qp = qc[row0:row0 + n].transpose(0, 1)[None]     # [1, nh, n, d]
                op = F.scaled_dot_product_attention(qp, kp, vp, attn_mask=m, scale=self.scale)
                o[row0:row0 + n] = op[0].transpose(0, 1)
            h = add_rmsnorm(x, attn.o_proj(o.reshape(T, -1)), layer.post_attention_layernorm)
            pending = layer.mlp(h)

        rows, r = ([*range(T)] if all_rows else []), 0
        for c in ([] if all_rows else chunks):
            r += len(c.token_ids)
            if c.want_logits:
                rows.append(r - 1)
        if not rows:
            return torch.empty(0, device=dev)
        r = torch.tensor(rows, device=dev)
        h = add_rmsnorm(x[r], pending[r], self.inner.norm)
        return self.hf.lm_head(h)
