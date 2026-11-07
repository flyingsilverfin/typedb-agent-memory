"""The served tail pack (tam/r2/service.py) makes the same decisions as the offline arm (tam/r2/arms.py pack_tail)."""
import random

from tam.r2.arms import pack_tail
from tam.r2.service import pack_out_items, wrap
from tam.service.assemble import OutItem, Row
from tam.tier0v2 import Item


class WordTok:
    """Token counter over words: callable on an OutItem, count_text on text."""

    def count_text(self, t):
        return len(t.split())

    def __call__(self, it):
        return self.count_text(it.content)


class FakeMsg:
    def __init__(self, base, text):
        self.base, self.content, self.rendered = base, text, "[2024-03-01 10:00] " + text


def _case(rng, n_items, n_cand):
    words = lambda k: " ".join("w%d" % rng.randrange(1000) for _ in range(k))   # noqa: E731
    offline, served, cand_rows, cand_msgs = [], [], [], []
    for i in range(n_items):
        t = words(rng.randrange(3, 30))
        offline.append(Item(t, frozenset(["m%d" % i]), 1.0, (("m%d" % i, len(t)),)))
        served.append(OutItem("msg_m%d" % i, t, 1.0, None, ("m%d" % i,)))
    order = list(range(n_items)) + list(range(n_items, n_items + n_cand))
    rng.shuffle(order)
    for j in order:
        t = words(rng.randrange(2, 40))
        cand_msgs.append((FakeMsg("m%d" % j, t), 0.5))
        cand_rows.append((Row("m%d" % j, t, "2024-03-01T10:00:00", j, "s"), 0.5))
    return offline, served, cand_msgs, cand_rows


def test_served_pack_equals_offline_pack():
    rng = random.Random(7)
    tok = WordTok()
    acted = 0
    for _ in range(200):
        n_items = rng.randrange(2, 8)
        offline, served, cm, cr = _case(rng, n_items, rng.randrange(0, 15))
        total = sum(tok.count_text(i.content) + 4 for i in offline)
        budget = total + rng.randrange(-5, 80)
        a = pack_tail(offline, cm, budget, n_items, tok.count_text, tok.count_text, framing=4)
        b, added = pack_out_items(served, cr, budget, n_items, tok, 4, lambda it: [it.key[0]])
        assert [i.content for i in a] == [i.content for i in b]
        assert [sorted(i.message_ids) for i in a][:-1] == [[i.key[0]] for i in b][:-1]
        acted += int(added > 0)
        if added:
            assert sum(tok(i) + 4 for i in b[:-1]) + tok.count_text(b[-1].content) + 4 <= budget
    assert acted > 20


def test_wrapper_without_pack_is_the_original():
    calls = []

    def orig(cands, p, **kw):
        calls.append((cands, p, kw))
        return "original result"
    kw = dict(rrf_k=60, top_k=100, budget=1000, tok=None, framing=4, prepare=None, layouts=None, member=None,
              item_mids=None)
    assert wrap(orig, False, None)(["a", "b", "c"], "p", **kw) == "original result"
    assert calls[0][0] == ["a", "b", "c"]
    assert wrap(orig, False, 2)(["a", "b", "c"], "p", **kw) == "original result"
    assert calls[1][0] == ["a", "b"]
