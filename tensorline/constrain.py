"""Structured output: constrain decoding so the model can only produce valid JSON, optionally
matching a JSON Schema (OpenAI `response_format` json_object / json_schema).

`JsonMatcher` is a character-level pushdown automaton for JSON. `feed(ch)` advances it and
returns False if `ch` cannot continue *any* valid document (or any document matching the
schema). At each decode step `JsonConstraint.pick` walks candidate tokens in descending logit
order and returns the first whose text the matcher accepts. For greedy decoding this is exactly
the argmax over the valid tokens. End-of-sequence is allowed only once the document is complete,
and nothing but EOS is allowed after that.

Schema subset (what real structured-output requests mostly use): type (object, array, string,
number, integer, boolean, null), properties (closed: no extra keys), required, items, enum
(strings, numbers, booleans). Unsupported keywords are ignored, not enforced.
"""
from __future__ import annotations

import json
import re

import torch

_WS = " \t\n\r"
_NUM_PREFIX = re.compile(r"-?(0|[1-9]\d*)?(\.\d*)?([eE][+-]?\d*)?$")
_NUM_FULL = re.compile(r"-?(0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?$")
_INT_FULL = re.compile(r"-?(0|[1-9]\d*)$")
MAX_WS_RUN = 16            # stops a model from looping on whitespace forever


def _types(schema) -> set[str] | None:
    if not schema:
        return None
    t = schema.get("type")
    if t is None and "enum" in schema:                 # infer from the enum's values
        kind = {str: "string", bool: "boolean", type(None): "null", int: "integer", float: "number"}
        return {kind.get(type(e), "object") for e in schema["enum"]}
    if t is None and "properties" in schema:
        return {"object"}
    return {t} if isinstance(t, str) else set(t) if t else None


class _Frame:
    """One open container (object or array)."""
    __slots__ = ("kind", "schema", "seen", "key", "state")

    def __init__(self, kind, schema):
        self.kind, self.schema, self.seen, self.key, self.state = kind, schema, (), None, "first"

    def copy(self):
        f = _Frame(self.kind, self.schema)
        f.seen, f.key, f.state = self.seen, self.key, self.state
        return f


class JsonMatcher:
    def __init__(self, schema: dict | None = None, top_object: bool = True):
        self.stack: list[_Frame] = []
        self.mode = "value"              # value | after | colon | string | escape | unicode | number | literal | done
        self.vschema = schema or ({"type": "object"} if top_object else None)
        self.buf = ""                    # current string / number / literal text
        self.is_key = False
        self.ws = 0
        self.hex = 0
        self.ubuf = ""                   # hex digits of a \uXXXX escape so far

    def copy(self) -> "JsonMatcher":
        m = JsonMatcher.__new__(JsonMatcher)
        m.stack = [f.copy() for f in self.stack]
        m.mode, m.vschema, m.buf, m.is_key, m.ws, m.hex, m.ubuf = (
            self.mode, self.vschema, self.buf, self.is_key, self.ws, self.hex, self.ubuf)
        return m

    @property
    def complete(self) -> bool:
        return self.mode == "done" or (self.mode == "number" and not self.stack and self._num_ok())

    def feed_text(self, text: str) -> bool:
        return all(self.feed(ch) for ch in text)

    # -- helpers --
    def _num_ok(self) -> bool:
        pat = _INT_FULL if _types(self.vschema) == {"integer"} else _NUM_FULL
        return bool(pat.match(self.buf)) and self._enum_ok(float(self.buf), final=True)

    def _enum_ok(self, value, final=False) -> bool:
        enum = (self.vschema or {}).get("enum")
        if enum is None:
            return True
        if isinstance(value, str) and not final:
            return any(isinstance(e, str) and e.startswith(value) for e in enum)
        return value in enum

    def _allowed_keys(self, f: _Frame):
        props = (f.schema or {}).get("properties")
        return None if props is None else [k for k in props if k not in f.seen]

    def _value_done(self) -> bool:
        """A value just ended: return to the enclosing container."""
        self.buf = ""
        if not self.stack:
            self.mode = "done"
            return True
        self.mode = "after"
        return True

    def _start_value(self, ch: str) -> bool:
        types = _types(self.vschema)
        enum = (self.vschema or {}).get("enum")

        def ok(t):
            return types is None or t in types or (t == "number" and "integer" in types)
        if ch == "{" and ok("object") and enum is None:
            self.stack.append(_Frame("o", self.vschema))
            self.mode = "after"
            return True
        if ch == "[" and ok("array") and enum is None:
            self.stack.append(_Frame("a", self.vschema))
            self.mode = "after"
            return True
        if not self.stack and self.vschema and _types(self.vschema) == {"object"}:
            return False
        if ch == '"' and ok("string"):
            self.mode, self.buf, self.is_key = "string", "", False
            return enum is None or any(isinstance(e, str) for e in enum)
        if (ch == "-" or ch.isdigit()) and ok("number"):
            if enum is not None and not any(isinstance(e, (int, float)) and not isinstance(e, bool)
                                            and json.dumps(e).startswith(ch) for e in enum):
                return False
            self.mode, self.buf = "number", ch
            return True
        for lit, t in (("true", "boolean"), ("false", "boolean"), ("null", "null")):
            if ch == lit[0] and ok(t):
                if enum is not None and {"true": True, "false": False, "null": None}[lit] not in enum:
                    continue
                self.mode, self.buf = "literal", lit[1:]
                return True
        return False

    def _close(self, f: _Frame) -> bool:
        if f.kind == "o":
            req = (f.schema or {}).get("required", [])
            if any(k not in f.seen for k in req):
                return False
        self.stack.pop()
        self.vschema = self.stack[-1].schema if self.stack else None
        return self._value_done()

    # -- the automaton --
    def feed(self, ch: str) -> bool:
        mode = self.mode
        if mode in ("value", "after", "colon", "done") and ch in _WS:
            self.ws += 1
            return self.ws <= MAX_WS_RUN and mode != "done"
        self.ws = 0
        if mode == "done":
            return False
        if mode == "string":
            if ch == '"':
                return self._end_string()
            if ch == "\\":
                # In a string limited to fixed keys/enum values, an escape could start a dead end
                # (e.g. "\u" + 3 hex digits no completion of which is allowed), so it is refused;
                # every allowed value can still be written literally.
                if (self._allowed_keys(self.stack[-1]) is not None) if self.is_key else \
                        (self.vschema or {}).get("enum") is not None:
                    return False
                self.mode = "escape"
                return True
            if ord(ch) < 0x20:
                return False
            return self._string_char(ch)
        if mode == "escape":
            if ch == "u":
                self.mode, self.hex = "unicode", 0
                return True
            if ch not in '"\\/bfnrt':
                return False
            self.mode = "string"
            return self._string_char({"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f"}.get(ch, ch))
        if mode == "unicode":
            if ch not in "0123456789abcdefABCDEF":
                return False
            self.hex += 1
            self.ubuf = (self.ubuf if self.hex > 1 else "") + ch
            if self.hex < 4:
                return True
            self.mode = "string"
            # shortcut: a surrogate pair is checked as two separate characters (enum/key prefixes
            # containing astral characters written as 😀 escapes would be rejected).
            return self._string_char(chr(int(self.ubuf, 16)))
        if mode == "number":
            if ch in "0123456789+-.eE":
                if _types(self.vschema) == {"integer"} and ch in ".eE":
                    return False
                enum = (self.vschema or {}).get("enum")
                if enum is not None and not any(isinstance(e, (int, float)) and not isinstance(e, bool)
                                                and json.dumps(e).startswith(self.buf + ch) for e in enum):
                    return False
                if _NUM_PREFIX.match(self.buf + ch):
                    self.buf += ch
                    return True
                return False
            if not self._num_ok():
                return False
            self._value_done()
            return self.feed(ch)
        if mode == "literal":
            if not self.buf or ch != self.buf[0]:
                return False
            self.buf = self.buf[1:]
            if not self.buf:
                self._value_done()
            return True
        if mode == "colon":
            if ch != ":":
                return False
            f = self.stack[-1]
            props = (f.schema or {}).get("properties")
            self.vschema = props.get(f.key) if props is not None else None
            self.mode = "value"
            return True
        if mode == "value":
            return self._start_value(ch)
        # mode == "after": inside a container, after '{', '[', ',' or a finished value
        f = self.stack[-1]
        if f.kind == "o":
            if f.state in ("first", "comma"):
                if ch == "}" and f.state == "first":
                    return self._close(f)
                if ch == '"':
                    allowed = self._allowed_keys(f)
                    if allowed is not None and not allowed:
                        return False
                    self.mode, self.buf, self.is_key = "string", "", True
                    return True
                return False
            # after a value
            if ch == ",":
                allowed = self._allowed_keys(f)
                if allowed is not None and not allowed:
                    return False
                f.state = "comma"
                return True
            if ch == "}":
                return self._close(f)
            return False
        # array
        items = (f.schema or {}).get("items")
        if f.state == "first":
            if ch == "]":
                return self._close(f)
            f.state = "value"
            self.vschema = items
            self.mode = "value"
            return self._start_value(ch)
        if f.state == "comma":
            return False
        if ch == ",":
            self.vschema = items
            self.mode = "value"
            return True
        if ch == "]":
            return self._close(f)
        return False

    def _string_char(self, ch: str) -> bool:
        self.buf += ch
        if self.is_key:
            allowed = self._allowed_keys(self.stack[-1])
            return allowed is None or any(k.startswith(self.buf) for k in allowed)
        return self._enum_ok(self.buf)

    def _end_string(self) -> bool:
        if self.is_key:
            f = self.stack[-1]
            allowed = self._allowed_keys(f)
            if self.buf in f.seen or (allowed is not None and self.buf not in allowed):
                return False
            f.key, f.seen, f.state = self.buf, f.seen + (self.buf,), "value"
            self.mode, self.buf, self.is_key = "colon", "", False
            return True
        if not self._enum_ok(self.buf, final=True):
            return False
        return self._value_done()


class JsonConstraint:
    """Per-request logits constraint. Not thread-safe; one per sequence."""

    def __init__(self, tokenizer, stop_ids: set[int], schema: dict | None = None):
        self.tok = tokenizer
        self.stops = set(stop_ids)
        self.m = JsonMatcher(schema)
        self._text = _token_texts(tokenizer)
        # Decode each token after a fixed anchor token: SentencePiece drops a word-initial space
        # when a token is decoded on its own, but keeps it in context, which is what streams out.
        self._anchor = tokenizer.encode("a", add_special_tokens=False)[-1]
        self._anchor_len = len(tokenizer.decode([self._anchor]))
        self._special = set(tokenizer.all_special_ids)

    def _text_of(self, t: int) -> str | None:
        s = self._text.get(t)
        if s is None:
            s = "" if t in self._special else self.tok.decode([self._anchor, t])[self._anchor_len:]
            # byte-fallback pieces of a multi-byte character decode to U+FFFD alone; skip them.
            # shortcut: non-ASCII text can only be produced by whole-character tokens.
            self._text[t] = s = "" if "�" in s else s
        return s or None

    def accepts(self, t: int) -> bool:
        if t in self.stops:
            return self.m.complete
        s = self._text_of(t)
        return s is not None and self.m.copy().feed_text(s)

    def advance(self, t: int) -> None:
        if t not in self.stops:
            assert self.m.feed_text(self._text_of(t)), t

    def pick(self, logits: torch.Tensor, temperature: float = 0.0, top_p: float = 1.0) -> int:
        """Choose the next token among those that keep the output valid, then commit it."""
        V = logits.shape[-1]
        if self.m.complete:
            tok = next(iter(self.stops))
            return tok
        for k in (32, 512, V):                       # widen the search only when needed
            k = min(k, V)
            vals, idx = torch.topk(logits.float(), k)
            ok = [i for i, t in enumerate(idx.tolist()) if self.accepts(t)]
            if ok:
                break
        else:
            raise RuntimeError("no token can continue a valid JSON document")
        idx, vals = idx[ok], vals[ok]
        if temperature <= 0:
            tok = int(idx[0])
        else:
            # shortcut: samples among the valid tokens of the widest top-k searched, not the whole
            # vocabulary; fine for usual temperatures, upgrade to a full mask if that matters.
            probs = torch.softmax(vals / temperature, dim=-1)
            if top_p < 1.0:
                keep = torch.cumsum(probs, -1) - probs < top_p
                keep[0] = True
                probs = probs * keep
            tok = int(idx[torch.multinomial(probs / probs.sum(), 1)])
        self.advance(tok)
        return tok


_CACHE: dict[int, dict[int, str]] = {}


def _token_texts(tokenizer) -> dict[int, str]:
    """Decoded text per token id, shared by every request on the same tokenizer."""
    return _CACHE.setdefault(id(tokenizer), {})


def from_response_format(rf: dict | None, tokenizer, stop_ids) -> JsonConstraint | None:
    """OpenAI response_format -> constraint (None for plain text)."""
    if not rf or rf.get("type", "text") == "text":
        return None
    if rf["type"] == "json_object":
        return JsonConstraint(tokenizer, stop_ids)
    if rf["type"] == "json_schema":
        js = rf.get("json_schema") or {}
        return JsonConstraint(tokenizer, stop_ids, js.get("schema", js))
    raise ValueError(f"unsupported response_format type {rf['type']!r}")
