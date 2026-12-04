"""Structured output: the JSON matcher accepts exactly valid documents (property-tested against
json.dumps), enforces the schema subset, and the engine emits parseable, schema-valid JSON even
from a random-weight model."""
import json

import pytest
import torch
from hypothesis import given, settings, strategies as st

from tensorline.constrain import JsonMatcher, from_response_format

scalars = st.none() | st.booleans() | st.integers(-10**6, 10**6) | \
    st.floats(allow_nan=False, allow_infinity=False, width=32) | st.text(max_size=8)
values = st.recursive(scalars, lambda c: st.lists(c, max_size=4) | st.dictionaries(st.text(max_size=5), c, max_size=4),
                      max_leaves=12)
objects = st.dictionaries(st.text(max_size=6), values, max_size=5)


def accepts(doc: str, schema=None) -> bool:
    m = JsonMatcher(schema)
    return m.feed_text(doc) and m.complete


@settings(max_examples=400, deadline=None)
@given(obj=objects, indent=st.sampled_from([None, 0, 2]), ascii_=st.booleans())
def test_accepts_every_valid_object(obj, indent, ascii_):
    doc = json.dumps(obj, indent=indent, ensure_ascii=ascii_)
    m = JsonMatcher()
    for i, ch in enumerate(doc):
        assert m.feed(ch), (doc, i)
        if i < len(doc) - 1:
            assert not m.complete or doc[i + 1:].strip() == ""
    assert m.complete


@pytest.mark.parametrize("doc", ['{"a":1,}', '{"a" 1}', '{a:1}', '[1, 2]', '"str"', '1', '{"a":tru}',
                                 '{"a":01}', '{"a":1}}', '{"a":"x\ty"}', '{"a":[1,]}', '{"a":1 "b":2}',
                                 '{"a":1}x', '{"a":"\\q"}', '{"a":-}', '{"a":1.}'])
def test_rejects_invalid(doc):
    assert not accepts(doc)


SCHEMA = {"type": "object",
          "properties": {"name": {"type": "string"}, "age": {"type": "integer"},
                         "role": {"enum": ["admin", "user"]}, "tags": {"type": "array", "items": {"type": "string"}},
                         "addr": {"type": "object", "properties": {"zip": {"type": "string"}}, "required": ["zip"]}},
          "required": ["name", "age"]}


@pytest.mark.parametrize("doc,ok", [
    ('{"name": "a", "age": 3}', True),
    ('{"age": 3, "name": "a", "role": "admin", "tags": ["x", "y"], "addr": {"zip": "1"}}', True),
    ('{"name": "a"}', False),                       # missing required
    ('{"name": "a", "age": 3.5}', False),           # integer
    ('{"name": "a", "age": "3"}', False),           # type
    ('{"name": "a", "age": 3, "role": "root"}', False),   # enum
    ('{"name": "a", "age": 3, "extra": 1}', False),       # closed properties
    ('{"name": "a", "age": 3, "name": "b"}', False),      # duplicate key
    ('{"name": "a", "age": 3, "tags": [1]}', False),      # items
    ('{"name": "a", "age": 3, "addr": {}}', False),       # nested required
])
def test_schema(doc, ok):
    assert accepts(doc, SCHEMA) == ok


def test_prefixes_of_valid_doc_stay_alive_and_wrong_turns_die():
    m = JsonMatcher(SCHEMA)
    assert m.feed_text('{"na')
    assert not m.copy().feed_text('x')              # no key starts with "nax"
    assert m.feed_text('me": "bob", "role": "ad')
    assert not m.copy().feed_text('x')              # no enum value starts with "adx"
    assert not m.copy().feed('}')                    # "age" still required


def test_bad_response_format():
    with pytest.raises(ValueError):
        from_response_format({"type": "yaml"}, None, set())
    assert from_response_format({"type": "text"}, None, set()) is None


# ---------------------------------------------------------------- end to end through the engine
from tests.test_batching import TINY  # noqa: E402

FINITE = {"type": "object", "properties": {"ok": {"type": "boolean"}, "color": {"enum": ["red", "green", "blue"]},
                                          "n": {"type": "null"}},
          "required": ["ok", "color", "n"]}     # every value is finite, so the doc must close


@pytest.mark.parametrize("engine_kind", ["naive", "batch"])
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_random_model_emits_schema_valid_json(engine_kind, temperature):
    from tensorline.batch_engine import BatchEngine
    from tensorline.constrain import JsonConstraint
    from tensorline.engine import Engine, GenStats, SamplingParams
    torch.manual_seed(0)
    eng = (Engine(TINY, device="cpu") if engine_kind == "naive"
           else BatchEngine(TINY, device="cpu", num_blocks=128, block_size=4))
    for prompt in ["hello", "give me json", "1 2 3"]:
        st_ = GenStats()
        c = JsonConstraint(eng.tokenizer, eng.default_stops, FINITE)
        text = "".join(eng.stream(prompt, SamplingParams(300, temperature, constraint=c), st_))
        doc = json.loads(text)
        assert set(doc) == {"ok", "color", "n"} and isinstance(doc["ok"], bool)
        assert doc["color"] in ("red", "green", "blue") and doc["n"] is None
        assert st_.finish_reason == "stop"
    if engine_kind == "batch":
        eng.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_qwen_json_mode_over_http():
    from fastapi.testclient import TestClient
    from tensorline.batch_engine import BatchEngine
    from tensorline.server import create_app
    eng = BatchEngine("Qwen/Qwen2.5-0.5B-Instruct", device="cuda", num_blocks=256, graph_warmup_tokens=128)
    client = TestClient(create_app(eng))
    schema = {"type": "object", "properties": {"city": {"type": "string"}, "population": {"type": "integer"},
                                               "capital": {"type": "boolean"}},
              "required": ["city", "population", "capital"]}
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "Describe Paris as JSON with city, population, capital."}],
        "max_tokens": 80, "response_format": {"type": "json_schema", "json_schema": {"name": "c", "schema": schema}}})
    doc = json.loads(r.json()["choices"][0]["message"]["content"])
    assert set(doc) == {"city", "population", "capital"} and isinstance(doc["population"], int)
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}],
                                                   "response_format": {"type": "bogus"}})
    assert r.status_code == 400
    eng.shutdown()
