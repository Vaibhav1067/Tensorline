"""Incremental detokenization for streaming.

Re-decoding the whole output on every new token is O(n) per token (O(n^2) per request). Instead,
keep two offsets into the token list (the same approach as vLLM and TGI):
  prefix: start of a small window that has already been emitted (gives the decoder context, so
          e.g. SentencePiece leading spaces and multi-token merges render correctly)
  read:   end of what has been emitted
Each push decodes only ids[prefix:], subtracts the already-emitted ids[prefix:read], and emits
the difference. If the tail is an incomplete UTF-8 sequence (U+FFFD), it waits for more tokens.
"""


class IncrementalDetokenizer:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.ids: list[int] = []
        self.prefix = 0
        self.read = 0

    def push(self, new_ids: list[int]) -> str:
        self.ids.extend(new_ids)
        prefix_text = self.tok.decode(self.ids[self.prefix:self.read], skip_special_tokens=True)
        new_text = self.tok.decode(self.ids[self.prefix:], skip_special_tokens=True)
        if len(new_text) > len(prefix_text) and not new_text.endswith("�"):
            self.prefix, self.read = self.read, len(self.ids)
            return new_text[len(prefix_text):]
        return ""


class StopStrings:
    """Cut streamed text at the first stop string. A stop string can straddle several deltas, so any
    tail that might still turn into one is held back until the next delta settles it. The result
    does not depend on how the text was split into deltas."""

    def __init__(self, stops: tuple[str, ...]):
        self.stops = stops
        self.held = ""
        self.hit = False

    def push(self, delta: str) -> str:
        """Text that is now safe to emit. After `hit`, nothing more should be pushed."""
        if not self.stops:
            return delta
        text = self.held + delta
        ends = [(i + len(s), i) for s in self.stops if (i := text.find(s)) >= 0]
        if ends:
            self.hit, self.held = True, ""
            return text[:min(ends)[1]]           # the match that completes first wins
        keep = next((n for n in range(min(len(text), max(map(len, self.stops)) - 1), 0, -1)
                     if text.endswith(tuple(s[:n] for s in self.stops if len(s) > n))), 0)
        self.held = text[len(text) - keep:]
        return text[:len(text) - keep]

    def flush(self) -> str:
        """The held tail, once generation has ended without completing a stop string."""
        out, self.held = self.held, ""
        return out
