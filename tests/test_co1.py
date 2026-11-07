"""CO1 rendering variants (tam/co1/render.py). Synthetic text only; no model, no TypeDB."""
import json

from tam.co1 import render as R


def adds():
    base = 1_683_554_160_000          # 2023-05-08 13:56 UTC
    day = 86_400_000
    out = []
    # one user, three sessions of 4 messages (all messages of a session share one timestamp, as in the datasets)
    for s, ts in enumerate([base, base + 17 * day, base + 3 * day]):      # session 2 is dated BEFORE session 1
        out.append({"user_id": "u", "request_id": "r%d" % s, "session_id": "u:s%d" % s,
                    "messages": [{"role": "user", "content": "%s: line %d-%d" % ("Ann" if i % 2 == 0 else "Bob", s, i),
                                  "timestamp": ts} for i in range(4)],
                    "_message_ids": ["u:S%d:%d" % (s, i) for i in range(4)]})
    return out


def items_for(idx, spec):
    """spec: list of (session, first_pos, last_pos) -> Items resolved like Search items."""
    by_s = {}
    for m in idx.values():
        by_s.setdefault(m.session, {})[m.pos] = m
    out = []
    for s, a, b in spec:
        ms = [by_s[s][p] for p in range(a, b + 1)]
        pid = "msg_" + ms[0].key if a == b else "win_%s_%s" % (ms[0].key, ms[-1].key)
        raw = {"id": pid, "content": R.service_content(ms)}
        it = R.resolve_item(raw, idx)
        assert R.check_item(it)
        out.append(it)
    return out


def test_message_key_matches_service():
    from tam.service.core import message_key
    assert R.message_key("u", "r1", 3) == message_key("u", "r1", 3)


def test_index_and_positions():
    idx = R.build_index(adds())["u"]
    assert len(idx) == 12
    ms = sorted(idx.values(), key=lambda m: m.seq)
    assert [m.seq for m in ms] == list(range(12))
    assert [m.pos for m in ms[:5]] == [0, 1, 2, 3, 0]
    assert ms[0].src == "u:S0:0"


def test_today_keeps_rank_order_and_chrono_sorts_by_time_then_add_order():
    idx = R.build_index(adds())["u"]
    its = items_for(idx, [("u:s1", 1, 2), ("u:s0", 3, 3), ("u:s2", 0, 1), ("u:s0", 0, 1)])
    today = [t for t, _ in R.render_today(its)]
    assert today == [i.content for i in its]
    chrono = R.chrono_order(its)
    # s0 (day 0): by position; s2 (day 3); s1 (day 17)
    assert [(i.session, i.msgs[0].pos) for i in chrono] == [("u:s0", 0), ("u:s0", 3), ("u:s2", 0), ("u:s1", 1)]
    assert sorted(t for t, _ in R.render_chrono(its)) == sorted(today)       # same item strings, only the order moves
    assert sorted(R.message_keys(R.render_chrono(its))) == sorted(R.message_keys(R.render_today(its)))


def test_session_groups_and_headers():
    idx = R.build_index(adds())["u"]
    its = items_for(idx, [("u:s1", 1, 2), ("u:s0", 3, 3), ("u:s0", 0, 1), ("u:s0", 2, 2)])
    out = R.render_session(its)
    assert len(out) == 2                                     # two sessions
    first = out[0][0]
    assert first.startswith("=== Session: 2023-05-08 13:56 ===\n")
    body = first.split("\n", 1)[1]
    # s0 positions 0,1 then 2 touch (joined), 3 touches too: one run, no per-line prefix, no blank line inside
    assert body.rstrip("\n").split("\n") == ["Ann: line 0-0", "Bob: line 0-1", "Ann: line 0-2", "Bob: line 0-3"]
    second = out[1][0]
    assert second.startswith("=== Session: 2023-05-25 13:56 ===\n")
    # keys: every message once
    assert sorted(R.message_keys(out)) == sorted(R.message_keys(R.render_today(its)))


def test_session_gap_is_a_blank_line_and_off_header_times_keep_prefix():
    a = adds()
    a[0]["messages"][3]["timestamp"] += 3_600_000          # one message an hour later than its session
    idx = R.build_index(a)["u"]
    its = items_for(idx, [("u:s0", 0, 0), ("u:s0", 3, 3)])
    txt = R.render_session(its)[0][0]
    assert "\n\n" in txt                                    # positions 0 and 3 are not touching
    assert "[2023-05-08 14:56] Bob: line 0-3" in txt        # differs from the header time: keeps its prefix
    assert "[2023-05-08 13:56]" not in txt.split("\n", 1)[1]


def test_mm_line_format_and_chronology():
    idx = R.build_index(adds())["u"]
    its = items_for(idx, [("u:s1", 0, 0), ("u:s0", 1, 2)])
    lines = [t for t, _ in R.render_mm(its)]
    assert lines[0] == '[Monday, May 08, 2023 at 01:56 PM] Bob: "line 0-1"'
    assert lines[1].endswith('Ann: "line 0-2"')
    assert lines[2].startswith("[Thursday, May 25, 2023 at 01:56 PM] Ann: ")
    # JSON-encoded text keeps newlines out of the line
    m = R.Msg("k", "u", "s", 0, 0, 1_683_554_160_000, 'Ann: say "hi"\nthere', "user")
    assert R.mm_line(m) == '[Monday, May 08, 2023 at 01:56 PM] Ann: "say \\"hi\\"\\nthere"'
    # no label: role is the speaker
    m2 = R.Msg("k", "u", "s", 0, 0, None, "plain text", "assistant")
    assert R.mm_line(m2) == '[Unknown Date at Unknown Time] assistant: "plain text"'


def test_arms_hold_identical_messages():
    idx = R.build_index(adds())["u"]
    its = items_for(idx, [("u:s2", 1, 3), ("u:s0", 0, 0), ("u:s1", 2, 2), ("u:s0", 1, 2)])
    ref = sorted(R.message_keys(R.RENDERERS["today"](its)))
    for arm in R.ARMS:
        assert sorted(R.message_keys(R.RENDERERS[arm](its))) == ref
    json.dumps(R.RENDERERS["session"](its))
