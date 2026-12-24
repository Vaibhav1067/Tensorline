"""End-to-end API tests against a tiny random model (fast, no GPU needed)."""
import json

import pytest
from fastapi.testclient import TestClient

from tensorline.batch_engine import BatchEngine
from tensorline.engine import Engine, GenStats, SamplingParams
from tensorline.server import create_app

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


@pytest.fixture(scope="module")
def engine():
    return Engine(TINY, device="cpu")


@pytest.fixture(scope="module")
def client(engine):
    return TestClient(create_app(engine))


def body(**kw):
    return {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, **kw}


def test_health_and_models(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/v1/models").json()["data"][0]["id"] == TINY


def test_non_streaming_shape(client):
    r = client.post("/v1/chat/completions", json=body()).json()
    assert r["object"] == "chat.completion"
    assert r["choices"][0]["message"]["role"] == "assistant"
    u = r["usage"]
    assert 0 < u["completion_tokens"] <= 8
    assert u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]


def test_streaming_matches_non_streaming(client):
    """Greedy decoding is deterministic: concatenated SSE deltas == non-stream content."""
    full = client.post("/v1/chat/completions", json=body()).json()["choices"][0]["message"]["content"]
    with client.stream("POST", "/v1/chat/completions", json=body(stream=True)) as r:
        lines = [l[6:] for l in r.iter_lines() if l.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(l) for l in lines[:-1]]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length")
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == full


def test_kv_cache_decode_matches_hf_generate(engine):
    """Our hand-written decode loop must reproduce HF greedy generate token-for-token."""
    import torch
    prompt = engine.render_chat([{"role": "user", "content": "hi"}])
    stats = GenStats()
    ours = "".join(engine.stream(prompt, SamplingParams(max_tokens=12, stop_token_ids={-1}), stats))
    ids = engine.tokenizer(prompt, return_tensors="pt").input_ids
    with torch.inference_mode():
        ref = engine.model.generate(ids, max_new_tokens=12, do_sample=False,
                                    eos_token_id=None, pad_token_id=0)
    ref_text = engine.tokenizer.decode(ref[0, ids.shape[1]:], skip_special_tokens=True)
    assert ours == ref_text
    assert stats.completion_tokens == 12 and stats.ttft_s > 0


@pytest.fixture(scope="module")
def batch():
    return BatchEngine(TINY, device="cpu", num_blocks=64, max_num_seqs=4, max_model_len=64)


@pytest.fixture(scope="module")
def batch_client(batch):
    return TestClient(create_app(batch), raise_server_exceptions=False)


@pytest.mark.parametrize("bad", [{"messages": []}, {"max_tokens": 0}, {"temperature": -1}, {"top_p": 1.5}])
def test_invalid_parameters_are_rejected(batch_client, bad):
    assert batch_client.post("/v1/chat/completions", json=body(**bad)).status_code == 422


@pytest.mark.parametrize("stream", [False, True])
def test_prompt_too_long_is_a_400_even_when_streaming(batch_client, batch, stream):
    """A stream that already sent 200 can't report this, so it must be caught before it starts."""
    long = [{"role": "user", "content": "hello " * 200}]
    r = batch_client.post("/v1/chat/completions", json=body(messages=long, stream=stream))
    assert r.status_code == 400 and "max_model_len" in r.json()["detail"]
    assert not batch.waiting and not batch.running


def test_max_completion_tokens(client):
    """Current OpenAI clients send max_completion_tokens; it used to be ignored (128 tokens came back)."""
    r = client.post("/v1/chat/completions", json={"messages": body()["messages"], "max_completion_tokens": 3})
    assert r.json()["usage"]["completion_tokens"] <= 3


def test_content_parts_equal_plain_string(client):
    parts = [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
    plain, split = (client.post("/v1/chat/completions", json=b).json()["choices"]
                    for b in (body(), body(messages=parts)))
    assert plain == split
    image = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]
    assert client.post("/v1/chat/completions", json=body(messages=image)).status_code == 422


def test_n_greater_than_one_is_refused_not_ignored(client):
    assert client.post("/v1/chat/completions", json=body(n=2)).status_code == 422


def test_error_after_the_stream_started_is_reported_in_band():
    """The prompt fits but the generation outgrows the KV cache, long after the 200 was sent."""
    eng = BatchEngine(TINY, device="cpu", num_blocks=8, block_size=2, max_num_seqs=2)
    r = TestClient(create_app(eng)).post("/v1/chat/completions", json=body(max_tokens=60, stream=True))
    last = [l for l in r.text.splitlines() if l.startswith("data: ")][-1]
    assert r.status_code == 200 and "outgrew" in json.loads(last[6:])["error"]["message"]
    eng.shutdown()


def test_api_key_guards_generation_and_admin(engine):
    c = TestClient(create_app(engine, api_key="test-key"))
    for method, path in [("POST", "/v1/chat/completions"), ("GET", "/v1/models"),
                         ("GET", "/admin/models"), ("POST", "/admin/burst")]:
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "test-key"}):
            assert c.request(method, path, json=body(), headers=headers).status_code == 401, path
    ok = {"Authorization": "Bearer test-key"}
    assert c.post("/v1/chat/completions", json=body(), headers=ok).status_code == 200
    assert c.get("/health").status_code == c.get("/metrics").status_code == c.get("/").status_code == 200
