"""Property-based tests: hypothesis generates random operation sequences and engine configs,
and checks invariants that must hold for *every* one of them, not just hand-picked cases.

1. BlockAllocator as a state machine against a simple reference model (ref counts, the free
   list, the prefix-cache index).
2. The batching engine under random workloads, tiny KV caches (forced preemption), chunked
   prefill, prefix caching and client aborts: every request that is not aborted must produce
   exactly what the naive one-at-a-time engine produces, and no KV block may leak.
"""
import threading
from collections import Counter

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from tensorline.paged import BlockAllocator

N = 12


class AllocatorMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.a = BlockAllocator(N, prefix_caching=True)
        self.owners: list[list[int]] = []        # each entry: the blocks one "sequence" holds
        self.published: dict[int, int] = {}      # hash -> block, what we registered and expect cached

    @rule(n=st.integers(0, 5))
    def allocate(self, n):
        free_before = self.a.num_free
        got = self.a.allocate(n)
        if n > free_before:
            assert got is None
            return
        assert got is not None and len(got) == n and len(set(got)) == n
        for b in got:                            # a fresh block is never one someone else holds
            assert all(b not in o for o in self.owners)
            self.published = {h: x for h, x in self.published.items() if x != b}   # evicted
        self.owners.append(got)

    @precondition(lambda self: self.owners)
    @rule(data=st.data())
    def free(self, data):
        i = data.draw(st.integers(0, len(self.owners) - 1))
        self.a.free(self.owners.pop(i))

    @precondition(lambda self: self.owners)
    @rule(data=st.data(), h=st.integers(0, 6))
    def register(self, data, h):
        o = data.draw(st.sampled_from([o for o in self.owners if o] or [[]]))
        if not o:
            return
        b = data.draw(st.sampled_from(o))
        if h in self.published or b in self.published.values():
            return                               # engine publishes a block once, under one hash
        self.a.register(b, h)
        self.published[h] = b

    @rule(h=st.integers(0, 6))
    def lookup(self, h):
        b = self.a.lookup(h)
        assert b == self.published.get(h)
        if b is not None:
            self.owners.append([b])              # lookup takes a reference

    @invariant()
    def refcounts_match_owners(self):
        held = Counter(b for o in self.owners for b in o)
        for b in range(N):
            assert self.a._ref[b] == held[b]
        assert self.a.num_free == N - len(held)
        assert set(self.a._free) == {b for b in range(N) if held[b] == 0}

    @invariant()
    def cache_index_consistent(self):
        assert self.a._cached == self.published
        for h, b in self.a._cached.items():
            assert self.a._hash_of[b] == h


TestAllocatorStateMachine = AllocatorMachine.TestCase
TestAllocatorStateMachine.settings = settings(max_examples=300, stateful_step_count=60, deadline=None)


# ---------------------------------------------------------------- engine under random load
from tensorline.batch_engine import BatchEngine  # noqa: E402
from tensorline.engine import Engine, GenStats, SamplingParams  # noqa: E402
from tests.test_batching import NO_STOP, PROMPTS, TINY  # noqa: E402

SHARED = "system: you are a careful assistant. " * 3     # shared prefix -> prefix-cache hits


@pytest.fixture(scope="module")
def oracle():
    naive = Engine(TINY, device="cpu")
    memo = {}

    def ref(prompt, mt):
        if (prompt, mt) not in memo:
            memo[(prompt, mt)] = "".join(naive.stream(prompt, SamplingParams(mt, stop_token_ids=NO_STOP),
                                                      GenStats()))
        return memo[(prompt, mt)]
    return ref


job = st.tuples(st.sampled_from(PROMPTS), st.booleans(), st.integers(1, 20), st.booleans())
config = st.fixed_dictionaries({
    "block_size": st.sampled_from([2, 4, 16]),
    "num_blocks": st.integers(14, 80),
    "max_batched_tokens": st.sampled_from([3, 8, 64, 2048]),
    "max_num_seqs": st.integers(1, 8),
    "prefix_caching": st.booleans(),
})


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(jobs=st.lists(job, min_size=1, max_size=10), kw=config)
def test_engine_random_workloads(oracle, jobs, kw):
    eng = BatchEngine(TINY, device="cpu", **kw)
    try:
        out, errs = [None] * len(jobs), []

        def go(i, prompt, mt, abort):
            stream = eng.stream(prompt, SamplingParams(mt, stop_token_ids=NO_STOP), GenStats())
            try:
                if abort:                        # client disconnects after the first delta
                    next(stream, None)
                    stream.close()
                else:
                    out[i] = "".join(stream)
            except RuntimeError as e:            # request larger than the whole KV cache
                errs.append((i, str(e)))

        ts = [threading.Thread(target=go, args=(i, (SHARED + p) if sh else p, mt, ab))
              for i, (p, sh, mt, ab) in enumerate(jobs)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=60)
        assert not any(t.is_alive() for t in ts), "engine hung"
        failed = {i for i, _ in errs}
        for i, (p, sh, mt, ab) in enumerate(jobs):
            if not ab and i not in failed:
                assert out[i] == oracle((SHARED + p) if sh else p, mt), (i, kw)
        # an error is only allowed when the request genuinely cannot fit in the cache
        for i, _ in errs:
            p, sh, mt, _ = jobs[i]
            need = len(eng.tokenizer((SHARED + p) if sh else p).input_ids) + mt - 1    # the last token is never fed back
            assert -(-need // kw["block_size"]) > kw["num_blocks"], (i, need, kw)
        for _ in range(200):
            if not eng.running and not eng.waiting and not eng._aborted:
                break
            threading.Event().wait(0.01)
        assert eng.alloc.num_free == eng.alloc.num_blocks, "leaked KV blocks"
    finally:
        eng.shutdown()
