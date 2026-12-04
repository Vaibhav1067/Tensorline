"""Multi-LoRA serving: many fine-tuned adapters on one copy of the base weights, mixed freely in
one batch (the idea behind S-LoRA / Punica).

A LoRA adapter changes a linear layer to  y = W x + s * B (A x)  with small A [r, in] and
B [out, r]. Instead of merging B A into W (one adapter per model copy), every targeted linear
layer keeps W and gets a stack of all adapters' A and B. Each token carries an adapter index
(0 = no adapter: all-zero slot), so one batch can serve many adapters:

- eager steps (prefill, mixed): rows are grouped by adapter and each group does two small
  matmuls (SGMV-style: segment-gather matrix-vector);
- CUDA-graph decode: the per-row index is a device tensor inside the graph's input buffer and
  each row gathers its own A and B (BGMV-style: batched gather matrix-vector). Shapes stay
  fixed, so one captured graph serves any mix of adapters.

Adapters load from the standard PEFT layout (adapter_config.json + adapter_model.safetensors).
"""
from __future__ import annotations

import json
import os
import re

import torch
from torch import nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_KEY = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])\.weight$")


def load_peft(path: str) -> tuple[dict, dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]]:
    """-> (config, {(layer, module): (A [r, in], B [out, r] already scaled by alpha/r)})."""
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(path, "adapter_config.json")))
    raw = load_file(os.path.join(path, "adapter_model.safetensors"))
    scale = cfg.get("lora_alpha", cfg["r"]) / cfg["r"]
    parts: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    for k, t in raw.items():
        m = _KEY.search(k)
        if m and m.group(2) in TARGETS:
            parts.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = t
    if not parts:
        raise ValueError(f"{path}: no LoRA weights for {TARGETS}")
    return cfg, {key: (p["A"], p["B"] * scale) for key, p in parts.items()}


class LoraContext:
    """Per-step adapter routing shared by every LoraLinear of one model."""

    def __init__(self):
        self.idx: torch.Tensor | None = None          # [T] adapter slot per token (graph path)
        self.groups: list[tuple[int, torch.Tensor]] | None = None   # eager path: (slot, rows)


class LoraLinear(nn.Module):
    def __init__(self, base: nn.Module, ctx: LoraContext, A: torch.Tensor, B: torch.Tensor):
        super().__init__()
        self.base, self.ctx = base, ctx
        self.A, self.B = A, B                          # [n_slots, r, in], [n_slots, out, r]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        ctx = self.ctx
        if ctx.groups is not None:                     # eager: one pair of matmuls per adapter
            for slot, rows in ctx.groups:
                xs = x[rows]
                y.index_add_(0, rows, (xs @ self.A[slot].T) @ self.B[slot].T)
        elif ctx.idx is not None:                      # graph-safe gather, rows <= max batch
            h = torch.bmm(self.A[ctx.idx], x[:, :, None])           # [T, r, 1]
            y = y + torch.bmm(self.B[ctx.idx], h)[:, :, 0]
        return y


class LoraSet:
    """All adapters installed into one model. Slot 0 is the base model (all-zero A, B)."""

    def __init__(self, model: nn.Module, adapters: dict[str, str]):
        self.names = ["<base>"] + list(adapters)
        self.slot = {n: i for i, n in enumerate(self.names)}
        self.ctx = LoraContext()
        loaded = [load_peft(p)[1] for p in adapters.values()]
        rmax = max(A.shape[0] for w in loaded for A, _ in w.values())
        p = next(model.parameters())
        dev, dt = p.device, p.dtype
        layers = model.model.layers
        self.modules = 0
        for li, layer in enumerate(layers):
            for parent in (layer.self_attn, layer.mlp):
                for name in TARGETS:
                    lin = getattr(parent, name, None)
                    if lin is None or not any((li, name) in w for w in loaded):
                        continue
                    out_f, in_f = lin.out_features, lin.in_features
                    A = torch.zeros(len(self.names), rmax, in_f, device=dev, dtype=dt)
                    B = torch.zeros(len(self.names), out_f, rmax, device=dev, dtype=dt)
                    for s, w in enumerate(loaded, start=1):
                        if (li, name) in w:
                            a, b = w[(li, name)]
                            A[s, :a.shape[0]] = a.to(dev, dt)
                            B[s, :, :b.shape[1]] = b.to(dev, dt)
                    setattr(parent, name, LoraLinear(lin, self.ctx, A, B))
                    self.modules += 1

    def set_eager(self, slots_per_token: list[int], device) -> None:
        """Route an eager step: group token rows by adapter (base rows need no work)."""
        groups: dict[int, list[int]] = {}
        for row, s in enumerate(slots_per_token):
            if s:
                groups.setdefault(s, []).append(row)
        self.ctx.idx = None
        self.ctx.groups = [(s, torch.tensor(r, device=device)) for s, r in groups.items()]

    def set_graph(self, idx: torch.Tensor | None) -> None:
        self.ctx.groups = None
        self.ctx.idx = idx
