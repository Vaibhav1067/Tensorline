"""Stop strings: the streaming matcher against a whole-text reference, then through both engines."""
import json

import pytest
from fastapi.testclient import TestClient
from hypothesis import given, strategies as st

from tensorline.batch_engine import BatchEngine
from tensorline.detok import StopStrings
from tensorline.engine import Engine
from tensorline.server import create_app

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def reference(text, stops):
    """Grow the text one character at a time; stop as soon as it ends with a stop string."""
    for end in range(1, len(text) + 1):
        hits = [s for s in stops if text[:end].endswith(s)]
        if hits:
            return text[:end - max(map(len, hits))], True
    return text, False


@given(st.lists(st.text("abc", max_size=5), max_size=12),
       st.lists(st.text("abc", min_size=1, max_size=4), min_size=1, max_size=3))
def test_matcher_equals_whole_text_reference_for_any_chunking(deltas, stops):
    cut, out = StopStrings(tuple(stops)), ""
    for d in deltas:
        out += cut.push(d)
        if cut.hit:
            break
    out += cut.flush()
    assert (out, cut.hit) == reference("".join(deltas), stops)


@pytest.fixture(scope="module", params=["naive", "batch"])
def client(request):
    eng = (Engine(TINY, device="cpu") if request.param == "naive"
           else BatchEngine(TINY, device="cpu", num_blocks=64, max_num_seqs=4))
    return TestClient(create_app(eng))


def chat(client, **kw):
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hello"}],
                                                  "max_tokens": 24, **kw})
    assert r.status_code == 200, r.text
    return r


def test_stop_through_the_api(client):
    full = chat(client).json()["choices"][0]["message"]["content"]
    stop = full[7:12]                                   # crosses token boundaries
    want = full[:full.index(stop)]
    r = chat(client, stop=stop).json()
    assert r["choices"][0]["message"]["content"] == want
    assert r["choices"][0]["finish_reason"] == "stop"
    assert 0 < r["usage"]["completion_tokens"] <= 24

    frames = [l[6:] for l in chat(client, stop=["never appears", stop], stream=True).text.splitlines()
              if l.startswith("data: ")]
    chunks = [json.loads(f) for f in frames[:-1]]
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == want
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_unmatched_stop_changes_nothing(client):
    full = chat(client).json()["choices"][0]
    assert chat(client, stop=[full["message"]["content"][-1] + "\u0000"]).json()["choices"][0] == full
