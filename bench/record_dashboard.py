"""Record the live dashboard under load as docs/dashboard.gif.

Drives headless Edge/Chrome over the DevTools protocol (the `websockets` package already comes
with uvicorn[standard]), fires bursts at the server's /admin/burst load generator, screenshots the
page a few times a second, and assembles a GIF with Pillow. Needs a running server.

    python bench/record_dashboard.py --url http://127.0.0.1:8000 --seconds 24
"""
import argparse
import asyncio
import base64
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time

import httpx
import websockets
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "msedge", "google-chrome", "chromium"]


def find_browser() -> str:
    for b in BROWSERS:
        if os.path.exists(b) or shutil.which(b):
            return b
    raise SystemExit("no Edge/Chrome found")


async def record(url: str, seconds: float, fps: float, width: int, height: int):
    profile = tempfile.mkdtemp(prefix="tl-rec-")
    port = 9333
    proc = subprocess.Popen([find_browser(), "--headless=new", f"--remote-debugging-port={port}",
                             f"--user-data-dir={profile}", f"--window-size={width},{height}",
                             "--hide-scrollbars", "--no-first-run", url],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ws_url = None
        for _ in range(50):
            try:
                pages = httpx.get(f"http://127.0.0.1:{port}/json/list", timeout=1).json()
                ws_url = next(p["webSocketDebuggerUrl"] for p in pages if p["type"] == "page")
                break
            except Exception:
                time.sleep(0.2)
        assert ws_url, "browser did not expose a page"
        frames = []
        async with websockets.connect(ws_url, max_size=50 << 20) as ws:
            msg_id = 0

            async def call(method, **params):
                nonlocal msg_id
                msg_id += 1
                await ws.send(json.dumps({"id": msg_id, "method": method, "params": params}))
                while True:
                    r = json.loads(await ws.recv())
                    if r.get("id") == msg_id:
                        return r.get("result", {})

            await call("Emulation.setDeviceMetricsOverride", width=width, height=height,
                       deviceScaleFactor=1, mobile=False)
            await call("Page.enable")                    # needed for addScriptToEvaluateOnNewDocument
            # Headless Edge on Windows formats numbers in the OS locale whatever --lang says; pin
            # en-US digit grouping in the recording browser only (the dashboard itself is untouched).
            await call("Page.addScriptToEvaluateOnNewDocument", source=(
                "const _t = Number.prototype.toLocaleString;"
                "Number.prototype.toLocaleString = function (l, o) { return _t.call(this, l || 'en-US', o); };"))
            await call("Page.reload")
            await asyncio.sleep(3)                       # let charts get a little history
            t_end = time.time() + seconds
            while time.time() < t_end:
                t = time.time()
                shot = await call("Page.captureScreenshot", format="jpeg", quality=90)
                frames.append(Image.open(io.BytesIO(base64.b64decode(shot["data"]))).convert("RGB"))
                await asyncio.sleep(max(0.0, 1 / fps - (time.time() - t)))
        return frames
    finally:
        proc.terminate()
        shutil.rmtree(profile, ignore_errors=True)


def bursts(url: str, plan):
    """Run load bursts in the background while recording: (delay_s, n, max_tokens)."""
    def go():
        for delay, n, mt in plan:
            time.sleep(delay)
            httpx.post(f"{url}/admin/burst", json={"n": n, "max_tokens": mt}, timeout=300)
    th = threading.Thread(target=go, daemon=True)
    th.start()
    return th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--seconds", type=float, default=45)
    ap.add_argument("--fps", type=float, default=3)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=800)
    ap.add_argument("--gif-width", type=int, default=960)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "dashboard.gif"))
    a = ap.parse_args()
    th = bursts(a.url, [(0, 32, 192), (1, 64, 256), (1, 128, 192), (1, 64, 256), (1, 128, 256), (1, 128, 256)])
    frames = asyncio.run(record(a.url, a.seconds, a.fps, a.width, a.height))
    th.join(timeout=1)
    h = round(a.height * a.gif_width / a.width)
    small = [f.resize((a.gif_width, h), Image.LANCZOS) for f in frames]
    pal = small[len(small) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)   # one shared palette
    gif = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in small]
    gif[0].save(a.out, save_all=True, append_images=gif[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
    print(f"wrote {a.out}: {len(gif)} frames, {os.path.getsize(a.out) / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
