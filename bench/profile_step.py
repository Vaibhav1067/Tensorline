"""Profile one decode step, eager vs CUDA graph, with torch.profiler (CUPTI kernel timestamps),
and draw both as a CPU/GPU timeline: docs/timeline.svg plus bench/results/profile_step.json.

The picture to look for: eager mode is launch-bound (the CPU issues hundreds of tiny kernels
and the GPU waits between them); a graph replay is one launch and the kernels run back to back.

    python bench/profile_step.py --batch 16 --context 256
"""
import argparse
import json
import os

import torch
from torch.profiler import ProfilerActivity, profile

from tensorline.cuda_graphs import CudaGraphDecoder
from tensorline.engine import Engine
from tensorline.paged import PagedModel, SeqChunk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def setup(model_id, B, ctx):
    eng = Engine(model_id, device="cuda")
    bs = 16
    nb = -(-(ctx + 8) // bs)
    pm = PagedModel(eng.model, num_blocks=B * nb + 1, block_size=bs)
    gd = CudaGraphDecoder(pm, max_batch=B, max_blocks_per_seq=nb)
    g = torch.Generator().manual_seed(0)
    tables = [list(range(i * nb, (i + 1) * nb)) for i in range(B)]
    prompts = [torch.randint(100, 20000, (ctx,), generator=g).tolist() for _ in range(B)]
    with torch.inference_mode():
        pm.forward([SeqChunk(p, 0, t, True) for p, t in zip(prompts, tables)])
    chunks = [SeqChunk([p[-1]], ctx, t, True) for p, t in zip(prompts, tables)]
    return pm, gd, chunks


def measure(fn, iters=5):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    evs = prof.events()
    kernels = sorted([(e.time_range.start, e.time_range.end) for e in evs
                      if e.device_type == torch.autograd.DeviceType.CUDA], key=lambda x: x[0])
    launches = [e for e in evs if e.name in ("cudaLaunchKernel", "cuLaunchKernel", "cudaGraphLaunch",
                                             "cudaLaunchKernelExC", "cuLaunchKernelEx")]
    t0 = min([k[0] for k in kernels] + [e.time_range.start for e in launches])
    t1 = max([k[1] for k in kernels] + [e.time_range.end for e in launches])
    busy, last = 0.0, None                        # union of kernel intervals
    for s, e in kernels:
        if last is None or s > last:
            busy += e - s
            last = e
        elif e > last:
            busy += e - last
            last = e
    span = t1 - t0
    import time                                    # the profiler slows launches; also time it bare
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    bare = (time.perf_counter() - t) / 20 * 1000
    return {"step_ms": span / iters / 1000, "step_ms_unprofiled": bare, "gpu_busy_frac": busy / span,
            "kernels_per_step": len(kernels) / iters, "launch_calls_per_step": len(launches) / iters,
            "_kernels": [(s - t0, e - t0) for s, e in kernels], "_launches":
            [(e.time_range.start - t0, e.time_range.end - t0) for e in launches], "_span": span}


def svg(path, runs, title):
    W, lane, gap, L, R = 980, 22, 12, 120, 20
    span = max(r["_span"] for _, r in runs)
    sx = lambda us: L + (W - L - R) * us / span
    rows = []
    y = 58
    for label, r in runs:
        rows.append((label, y, r))
        y += 2 * lane + gap + 34
    H = y + 10
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
         'aria-labelledby="t d" font-family="system-ui,-apple-system,Segoe UI,sans-serif">',
         f'<title id="t">{title}</title><desc id="d">CPU kernel-launch calls and GPU kernel execution for '
         'the same decode steps, eager vs CUDA graph replay, on one time axis.</desc>',
         "<style>.bg{fill:#fcfcfb}.ink{fill:#0b0b0b}.ink2{fill:#52514e}.lane{fill:#efeeea}"
         ".cpu{fill:#eb6834}.gpu{fill:#1baf7a}"
         "@media (prefers-color-scheme:dark){.bg{fill:#1a1a19}.ink{fill:#f0efec}.ink2{fill:#c3c2b7}"
         ".lane{fill:#262624}.cpu{fill:#d95926}.gpu{fill:#199e70}}</style>",
         f'<rect class="bg" width="{W}" height="{H}" rx="8"/>',
         f'<text class="ink" x="16" y="26" font-size="15" font-weight="600">{title}</text>']
    for label, y0, r in rows:
        o.append(f'<text class="ink" x="{L}" y="{y0 - 6}" font-size="12" font-weight="600">{label} · '
                 f'{r["step_ms_unprofiled"]:.1f} ms/step · GPU busy {100 * r["gpu_busy_frac"]:.0f}%</text>')
        for k, (cls, ivs, name) in enumerate((("cpu", r["_launches"], "CPU launches"),
                                               ("gpu", r["_kernels"], "GPU kernels"))):
            yy = y0 + k * (lane + 4)
            o.append(f'<rect class="lane" x="{L}" y="{yy}" width="{W - L - R}" height="{lane}"/>')
            for s, e in ivs:
                o.append(f'<rect class="{cls}" x="{sx(s):.2f}" y="{yy + 3}" width="{max(0.6, sx(e) - sx(s)):.2f}" '
                         f'height="{lane - 6}"/>')
            o.append(f'<text class="ink2" x="{L - 8}" y="{yy + 15}" font-size="11" text-anchor="end">{name}</text>')
        o.append(f'<text class="ink2" x="{L}" y="{y0 + 2 * lane + 20}" font-size="11">'
                 f'{r["kernels_per_step"]:.0f} kernels/step · {r["launch_calls_per_step"]:.0f} launch calls/step · '
                 f'axis: 0 → {span / 1000:.1f} ms (profiled run; the ms/step in each header is unprofiled)</text>')
    o.append("</svg>")
    open(path, "w", encoding="utf-8").write("\n".join(o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--iters", type=int, default=3)
    a = ap.parse_args()
    pm, gd, chunks = setup(a.model, a.batch, a.context)
    with torch.inference_mode():
        eager = measure(lambda: pm.forward(chunks), a.iters)
        graph = measure(lambda: gd.run(chunks), a.iters)
    svg(os.path.join(ROOT, "docs", "timeline.svg"), [("Eager", eager), ("CUDA graph", graph)],
        f"One decode step, batch {a.batch}, {a.context}-token context: eager vs CUDA graph ({a.iters} steps)")
    res = {k: {kk: v for kk, v in r.items() if not kk.startswith("_")} for k, r in (("eager", eager), ("graph", graph))}
    import platform
    res.update(model=a.model, batch=a.batch, context=a.context, torch=torch.__version__,
               platform=platform.platform(), note="CUPTI kernel traces need Linux/WSL; Windows torch has none")
    json.dump(res, open(os.path.join(ROOT, "bench", "results", "profile_step.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
