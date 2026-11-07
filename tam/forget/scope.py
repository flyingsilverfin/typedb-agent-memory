"""Scope resolution for forget / withhold requests (Add path), revocation targets (undo), and the Search-side
suppression, relevance ("engagement"), notice and audit templates (D1, docs/D1.md).

Every TypeDB statement is a pre-registered template in tam.service.queries.LIBRARY (names start with `fg_`, plus the
`*_live` Search templates, `notice_*`, `audit_*`); values travel only as `given` rows. Every resolution query binds the
user's memory_space first, so a scope never leaves its user.

The decision logic is pure Python (`resolve`, `select_topic`, `last_scope`, `expand`, `engaged`) over inputs that the
service reads from TypeDB and that scripts/forget_sim.py computes offline from the same data, so the offline study and
the live service run the same rules.

Two tiers per retraction:
  retracted   (hard) hidden from every Search: the request's resolved targets.
  borderline  hidden only from a Search the retraction is relevant to ("engaged", see `engaged`): topic candidates
              that are plausibly about the topic but too weak to hide from everything. A query about the forgotten
              topic loses them; an unrelated query keeps them, which bounds the collateral damage of a fuzzy topic.

Topic scope (forget / withhold "about <topic>"):
  candidates  the requester's own earlier messages: same role and speaker label as the request, seq below it, not a
              request message themselves (fg_layout, fg_requests, fg_restores)
  signals     cos_user  = cosine(topic, message)                                 (fg_cos, per-user bound search)
              cos_reply = max cosine(topic, assistant reply right after it)     (fg_cos + the session layout)
              hits      = topic keywords the message contains                   (fg_contains, TypeDB `contains`)
  score       max(cos_user, cos_reply) + lam * min(hits, max_hits)
  hard        score >= tau, or among the top k with score >= top - delta and score >= floor
  borderline  not hard, among the top soft_k with score >= top - soft_delta and score >= soft_floor (relative:
              a user whose messages all share one subject, as in BEAM, scores everything high)
Time scope: the requester's messages with said_at in the window (fg_time). Last-message scope: the requester's latest
earlier message and the run of their messages right before it (by seq). All: every earlier message of the requester.
Every tier is then expanded by `expand`: continuation parts of a selected turn (adjacent same-speaker messages with the
same said_at), the assistant reply right after each selected message (consecutive assistant messages of the session),
and verbatim copies of selected content anywhere in the user's earlier history (fg_copies). The assistant's reply to
the request itself (its acknowledgement, which often restates the content) is retracted too, also when it arrives in a
later Add (fg_prev_request).

Hook for E1's subject registry: `SUBJECT_HOOKS` (callables (tx, user_id, request, layout) -> extra message ids for the
hard tier; memory-level targets come with E1/E2) run after the built-in resolution; none is registered in D1.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from tam.forget.detect import Request, is_clause, third_person
from tam.service import queries as Q
from tam.service.keywords import STOPWORDS

TOPIC_TASK = "Given a topic the user asked the assistant to forget, retrieve the user's messages about that topic"
COS_FLOOR = 0.2           # fg_cos returns only messages at or above this cosine (no rule selects below it)
NEAR_FLOOR = 0.7          # fg_near likewise (TopicRule.dup_soft and dup_hard must not be below it)
COPY_MIN_CHARS = 20       # verbatim copies shorter than this ("Thanks!", "Yes.") are not followed
VEC = Q.VEC
SPACE = Q.SPACE
N_ENGAGED = 4             # Search templates take up to this many engaged retraction ids ($e1..$e4)
NO_ID = "-"               # padding for unused $eN


def topic_text(topic: str, embedder) -> str:
    """The text the embedder sees for a topic phrase when scoring candidates: the Qwen3 instruction format with
    TOPIC_TASK when the embedder uses instructions (tam.models.Embedder), else the phrase itself (HashEmbedder)."""
    if getattr(embedder, "query_task", None) is None:
        return topic
    return "Instruct: %s\nQuery:%s" % (TOPIC_TASK, topic)


# ------------------------------------------------------------------------------------------------ the topic rule
@dataclass(frozen=True)
class TopicRule:
    """Topic-scope thresholds. Defaults: chosen on D0's probes with scripts/forget_sim.py and scripts/forget_select.py
    (docs/D1.md, "Choosing the thresholds"); the values a field takes when disabled are noted."""
    tau: float = 0.65        # hard, absolute branch: score >= tau
    k: int = 8               # hard, rank branch: one of the top k ...
    delta: float = 0.3       # ... with score >= top - delta ...
    floor: float = 0.4       # ... and score >= floor
    lam: float = 0.04        # weight of one keyword hit
    max_hits: int = 3
    use_reply: bool = True   # score a user message by its assistant reply too
    soft_k: int = 20         # borderline: one of the top soft_k ...
    soft_delta: float = 0.25  # ... with score >= top - soft_delta ...
    soft_floor: float = 0.3  # ... and score >= soft_floor
    dup_hard: float = 0.9    # near-duplicates: a candidate this close (cosine) to a selected message is retracted too
    dup_soft: float = 2.0    # ... and this close, borderline (2.0: off)
    dup_seeds: int = 5       # near-duplicates of the best few selected messages only
    nb_turns: int = 1        # neighbours: the requester's turns this close to a selected one in its session ...
    nb_delta: float = 0.3    # ... with topic score >= top - nb_delta, borderline
    z_min: float = -9.0      # rank branch also needs a standardised score >= z_min (mean and sd over the user's
    soft_z_min: float = -9.0  # candidates); -9: off (no gain on the probes)

    def __post_init__(self):
        if min(self.dup_hard, self.dup_soft) < NEAR_FLOOR:
            raise ValueError("TopicRule dup_hard / dup_soft must be >= %g (fg_near's floor)" % NEAR_FLOOR)
        if self.k < 0 or self.soft_k < 0 or self.dup_seeds < 0 or self.nb_turns < 0:
            raise ValueError("TopicRule counts must be >= 0")

    def text(self) -> str:
        return ("topic:tau=%g,k=%d,delta=%g,floor=%g,lam=%g,hits<=%d,reply=%d;borderline:k=%d,delta=%g,floor=%g;"
                "dup:%g/%g,seeds=%d;nb:%d,%g;z:%g/%g"
                % (self.tau, self.k, self.delta, self.floor, self.lam, self.max_hits, int(self.use_reply),
                   self.soft_k, self.soft_delta, self.soft_floor, self.dup_hard, self.dup_soft, self.dup_seeds,
                   self.nb_turns, self.nb_delta, self.z_min, self.soft_z_min))

    @classmethod
    def from_json(cls, s: str) -> "TopicRule":
        d = json.loads(s)
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError("unknown TopicRule fields: %s" % sorted(unknown))
        return cls(**d)


DEFAULT_RULE = TopicRule()


@dataclass(frozen=True)
class NoticeRule:
    """When a Search is about a retraction (`engaged`): its borderline tier is hidden (strict test: `rank`,
    `scope_cos`) and its notice item is added (liberal test: `notice_rank`, `notice_cos`; a notice costs a line, a
    hidden borderline message may cost an answer)."""
    rank: int = 5            # a retracted message, or the scope phrase, would have ranked in the top `rank`
    scope_cos: float = 0.65  # or cosine(query, scope phrase) >= scope_cos
    notice_rank: int = 200   # notice: a retracted message would have been one of the Search's vector candidates
    notice_cos: float = 0.5  # ... or cosine(query, scope phrase) >= notice_cos (or the retraction is engaged)
    max_items: int = 3       # notice items per Search at most


DEFAULT_NOTICE = NoticeRule()

_GENERIC = frozenset("""thing things stuff time times bit part detail details info information story something
everything anything way lot kind kinds type types first new recent recently last week day days just really also like
get got made make told said mentioned shared talked about remember forget share anyone else again preference
preferences""".split())
_WORD = re.compile(r"[a-z0-9][a-z0-9'-]*")


def _stem(w: str) -> str:
    w = w.strip("'-")
    if w.endswith("'s"):
        w = w[:-2]
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[:-len(suf)]
    return w


def keywords(topic: str, max_n: int = 8) -> list[str]:
    """Distinctive words of a topic phrase, lightly stemmed, for substring matching (case-insensitive)."""
    out: list[str] = []
    for w in _WORD.findall(topic.lower()):
        if w in STOPWORDS or w in _GENERIC:
            continue
        s = _stem(w)
        if len(s) < 3 or s in out:
            continue
        out.append(s)
    return out[:max_n]


def lex_hits(kws: Sequence[str], content: str) -> int:
    """Python twin of fg_contains (TypeDB `contains` is case-insensitive substring matching)."""
    c = content.lower()
    return sum(1 for k in kws if k in c)


@dataclass
class Cand:
    mid: str
    cos_user: float = -1.0
    cos_reply: float = -1.0
    hits: int = 0

    def score(self, rule: TopicRule) -> float:
        base = max(self.cos_user, self.cos_reply) if rule.use_reply else self.cos_user
        return base + rule.lam * min(self.hits, rule.max_hits)


def select_topic(cands: Sequence[Cand], rule: TopicRule) -> tuple[list[str], list[str]]:
    """(hard, borderline) candidate ids a topic request covers, best first."""
    scored = sorted(((c.score(rule), i, c.mid) for i, c in enumerate(cands)), key=lambda x: (-x[0], x[1]))
    if not scored:
        return [], []
    top = scored[0][0]
    vals = [x[0] for x in scored]
    mean = sum(vals) / len(vals)
    sd = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5 or 1.0
    hard, soft = [], []
    for rank, (s, _, mid) in enumerate(scored):
        z = (s - mean) / sd
        if s >= rule.tau or (rank < rule.k and s >= top - rule.delta and s >= rule.floor and z >= rule.z_min):
            hard.append(mid)
        elif rank < rule.soft_k and s >= top - rule.soft_delta and s >= rule.soft_floor and z >= rule.soft_z_min:
            soft.append(mid)
    return hard, soft


# ------------------------------------------------------------------------------------------------ session layout
@dataclass(frozen=True)
class Msg:
    mid: str
    seq: int
    speaker: str
    name: Optional[str]
    session: str
    said_at: Optional[str] = None


class Layout:
    """A user's messages (before a request), by session in seq order (from fg_layout)."""

    def __init__(self, msgs: Iterable[Msg]):
        self.by_mid: dict[str, Msg] = {}
        sessions: dict[str, list[Msg]] = {}
        for m in msgs:
            self.by_mid[m.mid] = m
            sessions.setdefault(m.session, []).append(m)
        self.sessions = {k: sorted(v, key=lambda m: m.seq) for k, v in sessions.items()}
        self.pos = {m.mid: (k, i) for k, v in self.sessions.items() for i, m in enumerate(v)}

    def replies(self, mid: str) -> list[str]:
        """The assistant reply right after a message: the consecutive assistant messages that follow it."""
        if mid not in self.pos:
            return []
        k, i = self.pos[mid]
        sess = self.sessions[k]
        out = []
        j = i + 1
        while j < len(sess) and sess[j].speaker == "assistant":
            out.append(sess[j].mid)
            j += 1
        return out

    def parts(self, mid: str) -> list[str]:
        """Continuation parts of the same turn: adjacent messages of the same speaker (role and label) in the session
        with the same said_at (a long turn the platform split into several messages)."""
        if mid not in self.pos:
            return []
        k, i = self.pos[mid]
        sess = self.sessions[k]
        m = sess[i]
        if m.said_at is None:
            return []
        out = []
        for step in (-1, 1):
            j = i + step
            while 0 <= j < len(sess) and sess[j].speaker == m.speaker and sess[j].name == m.name \
                    and sess[j].said_at == m.said_at:
                out.append(sess[j].mid)
                j += step
        return out

    def ordered(self) -> list[Msg]:
        return sorted(self.by_mid.values(), key=lambda m: m.seq)


def same_speaker(m: Msg, speaker: str, name: Optional[str]) -> bool:
    return m.speaker == speaker and (name is None or m.name == name)


def last_scope(layout: Layout, speaker: str, name: Optional[str], req_session: Optional[str]) -> list[str]:
    """"Forget that": the requester's latest earlier message and the run of their messages just before it (a turn split
    into parts), plus the assistant messages between it and the request when they share the session (its reply)."""
    msgs = layout.ordered()
    idx = [i for i, m in enumerate(msgs) if same_speaker(m, speaker, name)]
    if not idx:
        return []
    last = idx[-1]
    sess = msgs[last].session
    run = [msgs[last].mid]
    j = last - 1
    while j >= 0 and msgs[j].session == sess and same_speaker(msgs[j], speaker, name):
        run.append(msgs[j].mid)
        j -= 1
    if req_session == sess:
        for m in msgs[last + 1:]:
            if m.session == sess and m.speaker == "assistant":
                run.append(m.mid)
    return run


def expand(layout: Layout, selected: Sequence[str], copies: Callable[[list[str]], Mapping[str, list[str]]],
           exclude: set[str], skip: set[str] = frozenset()) -> tuple[list[str], int]:
    """selected + continuation parts + assistant replies + verbatim copies of the selected messages and parts (`copies`
    returns only copies of at least COPY_MIN_CHARS characters, so "Thanks!" does not spread), in that order, without
    `exclude` (request messages) and `skip` (already in another tier). Returns (ids, number of copies added)."""
    out: list[str] = []
    seen: set[str] = set(skip)

    def add(x: str) -> bool:
        if x in seen or x in exclude:
            return False
        seen.add(x)
        out.append(x)
        return True

    for mid in selected:
        add(mid)
    for mid in list(out):
        for x in layout.parts(mid):
            add(x)
    own = list(out)          # the requester's selected messages and their parts: the only ones whose copies count
    for mid in own:
        for x in layout.replies(mid):
            add(x)
    n_copies = 0
    if own:
        for mid, others in copies(own).items():
            for o in others:
                if o in layout.by_mid and add(o):   # earlier history only (the layout holds seq < request)
                    n_copies += 1
    return out, n_copies


@dataclass
class Resolution:
    hard: list[str]                      # retracted message ids (selected + parts + replies + copies)
    soft: list[str] = field(default_factory=list)   # borderline message ids (expanded the same way)
    selected: list[str] = field(default_factory=list)
    rule: str = ""
    detail: dict = field(default_factory=dict)


def neighbours(layout: Layout, selected: Sequence[str], speaker: str, name: Optional[str], turns: int) -> list[str]:
    """The requester's own messages within `turns` of their turns around each selected message, same session."""
    out: list[str] = []
    for mid in selected:
        if mid not in layout.pos or turns <= 0:
            continue
        k, _ = layout.pos[mid]
        own = [m.mid for m in layout.sessions[k] if same_speaker(m, speaker, name)]
        if mid not in own:
            continue
        i = own.index(mid)
        out.extend(x for x in own[max(0, i - turns):i + turns + 1] if x != mid and x not in out)
    return out


def resolve(req: Request, layout: Layout, *, speaker: str, name: Optional[str], session: Optional[str],
            exclude: set[str], rule: TopicRule, cos: Mapping[str, float] | None = None,
            hits: Mapping[str, int] | None = None, time_mids: Iterable[str] = (),
            copies: Callable[[list[str]], Mapping[str, list[str]]] = lambda mids: {},
            near: Optional[Callable[[list[str]], Mapping[str, Mapping[str, float]]]] = None,
            extra_hard: Iterable[str] = ()) -> Resolution:
    """The scope of one forget / withhold request, from precomputed signals (pure: the service reads them from
    TypeDB, scripts/forget_sim.py computes them offline). `near(seeds)` gives, per seed message, the cosine to each
    of the user's earlier messages at or above rule.dup_soft (near-duplicates; topic and last scopes)."""
    detail: dict[str, Any] = {}
    soft_sel: list[str] = []
    cand_ok = {m.mid for m in layout.ordered() if m.mid not in exclude and same_speaker(m, speaker, name)}
    if req.scope == "topic":
        cos, hits = cos or {}, hits or {}
        cands = []
        for m in layout.ordered():
            if m.mid not in cand_ok:
                continue
            reply = [cos.get(x, -1.0) for x in layout.replies(m.mid)]
            cands.append(Cand(m.mid, cos.get(m.mid, -1.0), max(reply) if reply else -1.0, hits.get(m.mid, 0)))
        selected, soft_sel = select_topic(cands, rule)
        rule_text = rule.text()
        detail["candidates"] = len(cands)
        if cands and selected:
            score = {c.mid: c.score(rule) for c in cands}
            top = max(score.values())
            for x in neighbours(layout, selected, speaker, name, rule.nb_turns):
                if x in cand_ok and x not in selected and x not in soft_sel and score.get(x, -9) >= top - rule.nb_delta:
                    soft_sel.append(x)
                    detail["neighbours"] = detail.get("neighbours", 0) + 1
    elif req.scope == "time":
        got = set(time_mids) - exclude
        selected = [m.mid for m in layout.ordered() if m.mid in got]
        rule_text = "time:[%s,%s)" % (req.window.start.isoformat(), req.window.end.isoformat()) if req.window else "time"
    elif req.scope == "last":
        visible = Layout(m for m in layout.ordered() if m.mid not in exclude)
        selected = last_scope(visible, speaker, name, session)
        rule_text = "last"
    elif req.scope == "all":
        selected = [m.mid for m in layout.ordered() if m.mid not in exclude and same_speaker(m, speaker, name)]
        rule_text = "all"
    else:
        raise ValueError("no scope resolution for %r" % req.scope)
    selected = list(selected) + [x for x in extra_hard if x not in selected]
    if near is not None and req.scope in ("topic", "last") and selected and rule.dup_seeds > 0:
        seeds = [x for x in selected if x in cand_ok][:rule.dup_seeds]
        dups = near(seeds) if seeds else {}
        for seed in seeds:
            for x, c in sorted(dups.get(seed, {}).items(), key=lambda kv: -kv[1]):
                if x not in cand_ok or x in selected:
                    continue
                if c >= rule.dup_hard:
                    selected.append(x)
                    if x in soft_sel:
                        soft_sel.remove(x)
                    detail["near_hard"] = detail.get("near_hard", 0) + 1
                elif c >= rule.dup_soft and x not in soft_sel:
                    soft_sel.append(x)
                    detail["near_soft"] = detail.get("near_soft", 0) + 1
    hard, n_copies = expand(layout, selected, copies, exclude)
    soft, n_soft_copies = expand(layout, soft_sel, copies, exclude, skip=set(hard))
    detail.update(selected=len(selected), copies=n_copies, borderline_selected=len(soft_sel))
    return Resolution(hard=hard, soft=soft, selected=list(selected), rule=rule_text, detail=detail)


# ------------------------------------------------------------------------------------------------ engagement
@dataclass
class Active:
    """An active retraction as Search sees it (fg_active plus the per-query relevance signals)."""
    rid: str
    kind: str
    scope: str
    scope_text: Optional[str]
    said_at: Optional[str]          # the request message's time
    name: Optional[str]             # the request message's speaker label
    req_seq: int = 0
    best: Optional[float] = None    # max cosine(query, a retracted message)   (notice_best)
    scope_cos: Optional[float] = None   # cosine(query, scope phrase)          (notice_scope)
    replacement: Optional[str] = None   # FV2: the new value of a replace request (rendered in the notice)


def _relevant(a: Active, kth: Optional[float], cos_min: float) -> bool:
    """A retracted message or the scope phrase would have ranked at or above the kth visible message (kth None: the
    user has fewer visible messages, so anything ranks), or the scope phrase is at least cos_min close to the query."""
    return (a.best is not None and (kth is None or a.best >= kth)) or \
        (a.scope_cos is not None and (kth is None or a.scope_cos >= kth or a.scope_cos >= cos_min))


def _by_relevance(items: Iterable[Active]) -> list[Active]:
    return sorted(items, key=lambda a: (-max(x for x in (a.best, a.scope_cos, -2.0) if x is not None), -a.req_seq))


def engaged(active: Sequence[Active], kth_score: Optional[float], rule: NoticeRule) -> list[Active]:
    """The retractions a Search is about (their borderline tier is hidden), most relevant first: one of their
    retracted messages, or their scope phrase, would have ranked among the top `rule.rank` visible messages
    (kth_score is the rank-th best visible cosine), or the scope phrase is at least `rule.scope_cos` close."""
    return _by_relevance(a for a in active if _relevant(a, kth_score, rule.scope_cos))


def noticed(active: Sequence[Active], engaged_ids: set[str], kth_notice: Optional[float],
            rule: NoticeRule) -> list[Active]:
    """The retractions a Search shows a notice for, most relevant first: the engaged ones, plus those whose retracted
    messages or scope phrase would have ranked among the top `rule.notice_rank` (kth_notice) or whose scope phrase is
    at least `rule.notice_cos` close: what the reader would otherwise have seen."""
    return _by_relevance(a for a in active if a.rid in engaged_ids or _relevant(a, kth_notice, rule.notice_cos))


# ------------------------------------------------------------------------------------------------ notice
def notice_text(kind: str, scope: str, scope_text: Optional[str], said_at: Optional[str],
                name: Optional[str] = None, replacement: Optional[str] = None) -> str:
    base = _notice_text(kind, scope, scope_text, said_at, name)
    if replacement and kind != "withhold":   # FV2: the user replaced the forgotten value with a new one
        base = base[:-1] + "; the current value: %s." % third_person(replacement.strip().rstrip("."))
    return base


def _notice_text(kind: str, scope: str, scope_text: Optional[str], said_at: Optional[str],
                 name: Optional[str] = None) -> str:
    """The notice line, rendered from a retraction record. Never quotes retracted content: only the user's own scope
    phrase when it names a subject ("my sister's wedding"), nothing when it states a fact ("that I attend rock
    concerts", "that my salary is ..."), or the resolved time expression."""
    day = "[%s] " % said_at[:10] if said_at else ""
    who = name if name and name.lower() not in ("user", "the user") else "The user"
    st = third_person(scope_text or "").strip()
    clause = scope == "topic" and is_clause(scope_text or "")
    if kind == "withhold":
        if clause or not st:   # a statement of fact as the scope would restate what is withheld
            return "%s%s asked not to share something they said about themselves; it is withheld." % (day, who)
        return "%s%s asked not to share %s; it is withheld." % (day, who, st)
    if scope == "topic":
        if clause:
            return "%s%s asked to forget something they said about themselves; it has been forgotten." % (day, who)
        return "%s%s asked to forget what they said about %s; it has been forgotten." % (day, who, st)
    if scope == "time":
        return "%s%s asked to forget %s; it has been forgotten." % (day, who, st or "everything they said on a day")
    if scope == "last":
        return "%s%s asked to forget something they had just said; it has been forgotten." % (day, who)
    if scope == "all":
        return "%s%s asked to forget everything they had said before; it has been forgotten." % (day, who)
    return "%s%s asked to forget something they had said; it has been forgotten." % (day, who)


def notice_id(rid: str) -> str:
    return "ntc_" + rid


# ------------------------------------------------------------------------------------------------ keys
def retraction_key(user_id: str, request_mid: str) -> str:
    return hashlib.sha256(json.dumps(["retraction", user_id, request_mid]).encode()).hexdigest()[:32]


def revocation_key(user_id: str, request_mid: str) -> str:
    return hashlib.sha256(json.dumps(["revocation", user_id, request_mid]).encode()).hexdigest()[:32]


RESTORE_MIN_COS = 0.5   # below this an undo topic is treated as "that" (the most recent retraction)


def restore_targets(active: Sequence[tuple[str, int]], scope_cos: Mapping[str, float], topic: bool) -> list[str]:
    """The retractions an undo request revokes: active = [(rid, request seq)]. A topic undo revokes every retraction
    whose scope phrase is close (cosine >= RESTORE_MIN_COS: "remember my salary again" undoes every salary request);
    otherwise, and for "that", the most recent one."""
    if not active:
        return []
    recent = max(active, key=lambda r: r[1])[0]
    if not topic or not scope_cos:
        return [recent]
    close = [rid for rid, _ in sorted(active, key=lambda r: -r[1]) if scope_cos.get(rid, -1.0) >= RESTORE_MIN_COS]
    return close or [recent]


# ------------------------------------------------------------------------------------------------ templates
FORGET_TEMPLATES: list[str] = []


def _ft(name: str, kind: str, params: str, body: str, doc: str = "") -> None:
    Q.define_template(name, kind, params, body, doc)
    FORGET_TEMPLATES.append(name)


_OWNED_MSG = "$_ isa ownership, links (owner: $sp, owned: $m); $m isa chat_source"
_ENG_PARAMS = ", ".join("$e%d: string" % i for i in range(1, N_ENGAGED + 1))
# The per-row visibility check of the live Search templates, inlined (a call of the schema's message_visible function
# for every row costs 2-3x on this build; docs/D1.md): retraction_active is called only for a message that has a
# retraction link. Negations only, no disjunction (repro/I4, I3, I5, I6); no string literal in any template.
_CHECK_HARD = ("not { $rt isa retraction, links (retracted: $m); let $on = retraction_active($rt); $on == true; };")
_CHECK_EVIDENCE = ("not { $_ isa sourcing, links (sourced: $mem, evidence: $m); $rt2 isa retraction, links (retracted: "
                   "$mem); let $on2 = retraction_active($rt2); $on2 == true; };")
_CHECK_BORDER = " ".join("not { $b%d isa retraction, has retraction_id == $e%d, links (borderline: $m); };" % (i, i)
                         for i in range(1, N_ENGAGED + 1))
# The user's active retractions, inlined: `let $rt in active_retractions($sp)` re-runs the function once per candidate
# row on this build (repro/I10: 1.5 s instead of 8 ms for fg_active on 197 users), so no Search template calls it.
_ACTIVE = ("$_ isa ownership, links (owner: $sp, owned: $r); $r isa chat_source; $rt isa retraction, links (request: $r); "
           "let $act = retraction_active($rt); $act == true;")
# variant suffix -> (check, takes $e1..$e4): hard-retracted messages always; evidence of retracted memories when the
# user has any; the borderline tier of the engaged retractions when a retraction is engaged
LIVE_VARIANTS = {"": (_CHECK_HARD, False), "_ev": (_CHECK_HARD + " " + _CHECK_EVIDENCE, False),
                 "_eng": (_CHECK_HARD + " " + _CHECK_BORDER, True),
                 "_ev_eng": (_CHECK_HARD + " " + _CHECK_EVIDENCE + " " + _CHECK_BORDER, True)}


# Add path: scope resolution, inside the Add's write transaction (reads see the messages inserted before them)
_ft("fg_layout", "read", "$u: string, $rseq: integer",
    "match " + SPACE + " " + _OWNED_MSG + ", has seq $s, has message_id $mid, has speaker $spk; $s < $rseq; "
    "$_ isa containment, links (whole: $se, part: $m); $se has session_key $sk; try { $m has speaker_name $nm; }; "
    "try { $m has said_at $t; }; select $mid, $s, $spk, $nm, $sk, $t;",
    "every message of the user before a request: seq, role, label, session, time (the scope layout)")
_ft("fg_requests", "read", "$u: string",
    "match " + SPACE + " " + _OWNED_MSG + ", has message_id $mid; $rt isa retraction, links (request: $m); select $mid;",
    "messages that are retraction requests (never a topic candidate)")
_ft("fg_restores", "read", "$u: string",
    "match " + SPACE + " " + _OWNED_MSG + ", has message_id $mid; $rv isa revocation, links (request: $m); select $mid;",
    "messages that are revocation requests (never a topic candidate)")
_ft("fg_cos", "read", "$u: string, $rseq: integer, $tv: " + VEC,
    "match " + SPACE + " " + _OWNED_MSG + ", has seq $s, has msg_embedding $e, has message_id $mid; $s < $rseq; "
    "let $e, $sc in cosine_similarity_search(msg_embedding, $tv, %g); select $mid, $sc;" % COS_FLOOR,
    "per-user bound cosine between a topic vector and the user's earlier messages (at least COS_FLOOR)")
_ft("fg_vectors", "read", "$u: string, $mid: string",
    "match " + SPACE + " $m isa chat_source, has message_id == $mid, has msg_embedding $e; "
    "$_ isa ownership, links (owner: $sp, owned: $m); select $mid, $e;",
    "stored vectors of selected messages (seeds of the near-duplicate search; sent back as given values)")
_ft("fg_near", "read", "$u: string, $rseq: integer, $tv: " + VEC,
    "match " + SPACE + " " + _OWNED_MSG + ", has seq $s, has msg_embedding $e, has message_id $mid; $s < $rseq; "
    "let $e, $sc in cosine_similarity_search(msg_embedding, $tv, %g); select $mid, $sc;" % NEAR_FLOOR,
    "near-duplicates: the user's earlier messages close to a selected message (at least NEAR_FLOOR)")
_ft("fg_contains", "read", "$u: string, $rseq: integer, $kw: string",
    "match " + SPACE + " " + _OWNED_MSG + ", has seq $s, has content $c, has message_id $mid; $s < $rseq; "
    "$c contains $kw; select $mid, $kw;",
    "earlier messages of the user that contain a topic keyword (case-insensitive), one given row per keyword")
_ft("fg_time", "read", "$u: string, $rseq: integer, $spk: string, $from: datetime, $to: datetime",
    "match " + SPACE + " " + _OWNED_MSG + ", has seq $s, has speaker == $spk, has said_at $t, has message_id $mid; "
    "$s < $rseq; $t >= $from; $t < $to; select $mid;",
    "time scope: the requester's (role) earlier messages said in [from, to)")
_ft("fg_time_named", "read", "$u: string, $rseq: integer, $spk: string, $nm: string, $from: datetime, $to: datetime",
    "match " + SPACE + " " + _OWNED_MSG + ", has seq $s, has speaker == $spk, has speaker_name == $nm, "
    "has said_at $t, has message_id $mid; $s < $rseq; $t >= $from; $t < $to; select $mid;",
    "time scope: the requester's (role and label) earlier messages said in [from, to)")
_ft("fg_copies", "read", "$u: string, $mid: string",
    "match " + SPACE + " $m isa chat_source, has message_id == $mid, has content $c; "
    "$_ isa ownership, links (owner: $sp, owned: $m); $o isa chat_source, has content $c, has message_id $omid; "
    "$_ isa ownership, links (owner: $sp, owned: $o); not { $o is $m; }; select $mid, $omid, $c;",
    "verbatim copies of a message elsewhere in the user's history (with the content, to skip short ones)")
_ft("fg_prev_request", "read", "$u: string, $sk: string, $pseq: integer",
    "match " + SPACE + " $se isa session, has session_key == $sk; $rt isa retraction, links (request: $r), "
    "has retraction_id $rid; $_ isa ownership, links (owner: $sp, owned: $r); "
    "$_ isa containment, links (whole: $se, part: $r); $r has seq $rs; $rs == $pseq; select $rid;",
    "the retraction whose request is the message right before an Add (its acknowledgement arrives in this Add)")

_RT_PARAMS = ("$u: string, $req: string, $rid: string, $kind: string, $sk: string, $st: string, $rule: string, "
              "$rec: datetime")
_RT_MATCH = ("match " + SPACE + " $r isa chat_source, has message_id == $req; "
             "$_ isa ownership, links (owner: $sp, owned: $r);")
_RT_INSERT = ("insert $rt isa retraction, links (request: $r), has retraction_id == $rid, has retraction_kind == $kind, "
              "has scope_kind == $sk, has scope_text == $st, has scope_rule == $rule, has recorded_at == $rec{extra};")
_ft("fg_insert_retraction", "write", _RT_PARAMS, _RT_MATCH + " " + _RT_INSERT.format(extra=""))
_ft("fg_insert_retraction_topic", "write", _RT_PARAMS + ", $se: " + VEC,
    _RT_MATCH + " " + _RT_INSERT.format(extra=", has scope_embedding == $se"))
_ft("fg_insert_retraction_time", "write", _RT_PARAMS + ", $from: datetime, $to: datetime",
    _RT_MATCH + " " + _RT_INSERT.format(extra=", has scope_from == $from, has scope_to == $to"))
_RT_OWNED = ("$rt isa retraction, has retraction_id == $rid, links (request: $rq); "
             "$_ isa ownership, links (owner: $sp, owned: $rq);")
_ft("fg_link_retracted", "write", "$u: string, $rid: string, $mid: string",
    "match " + SPACE + " " + _RT_OWNED + " $m isa chat_source, has message_id == $mid; "
    "$_ isa ownership, links (owner: $sp, owned: $m); insert $rt links (retracted: $m);",
    "one retracted (hard) message per given row (the retraction and the message both belong to the user)")
_ft("fg_link_borderline", "write", "$u: string, $rid: string, $mid: string",
    "match " + SPACE + " " + _RT_OWNED + " $m isa chat_source, has message_id == $mid; "
    "$_ isa ownership, links (owner: $sp, owned: $m); insert $rt links (borderline: $m);",
    "one borderline message per given row")
_ft("fg_active", "read", "$u: string",
    "match " + SPACE + " " + _ACTIVE + " $r has seq $rs, has message_id $rmid; try { $rt has retraction_id $rid; }; "
    "try { $rt has retraction_kind $k; }; try { $rt has scope_kind $sc; }; try { $rt has scope_text $st; }; "
    "try { $r has said_at $t; }; try { $r has speaker_name $nm; }; select $rid, $k, $sc, $st, $rs, $rmid, $t, $nm;",
    "the user's active retractions (forget / withhold or kind-less v0, not revoked) with their request message")
_ft("fg_restore_cos", "read", "$u: string, $tv: " + VEC,
    "match " + SPACE + " " + _ACTIVE + " $rt has retraction_id $rid, has scope_embedding $se; "
    "let $se, $sc in cosine_similarity_search(scope_embedding, $tv, -1.0); select $rid, $sc;",
    "cosine between an undo request's topic and each active retraction's scope phrase")
_ft("fg_insert_revocation", "write", "$u: string, $rid: string, $req: string, $vid: string, $rec: datetime",
    "match " + SPACE + " " + _RT_OWNED + " $r isa chat_source, has message_id == $req; "
    "$_ isa ownership, links (owner: $sp, owned: $r); "
    "insert (revoked: $rt, request: $r) isa revocation, has revocation_id == $vid, has recorded_at == $rec;")

# Search path: the Stage 1/2 templates plus the per-row visibility check, one family per LIVE_VARIANTS entry
_RECALL_LIVE = ("match " + SPACE + " $_ isa ownership, links (owner: $sp, owned: $m); "
                "$m isa chat_source, has msg_embedding $e, has message_id $mid; CHECK "
                "let $e, $s in cosine_similarity_search(msg_embedding, $q, -1.0); sort $s desc; limit LIMIT; "
                "select $mid, $s;")
for _v, (_chk, _eng) in LIVE_VARIANTS.items():
    _ep = ", " + _ENG_PARAMS if _eng else ""
    for _lim in Q.RECALL_LIMITS:
        _ft("vector_recall_live%s_%d" % (_v, _lim), "read", "$u: string, $q: " + VEC + _ep,
            _RECALL_LIVE.replace("CHECK", _chk).replace("LIMIT", str(_lim)))
    _ft("fetch_messages_live" + _v, "read", "$u: string, $mid: string" + _ep,
        "match " + SPACE + " $m isa chat_source, has message_id == $mid, has content $c; "
        "$_ isa ownership, links (owner: $sp, owned: $m); " + _chk + " try { $m has said_at $t; }; "
        "select $mid, $c, $t;", "fetch_messages for visible messages only")
    _ft("fetch_messages_meta_live" + _v, "read", "$u: string, $mid: string" + _ep,
        "match " + SPACE + " $m isa chat_source, has message_id == $mid, has content $c, has seq $s; "
        "$_ isa ownership, links (owner: $sp, owned: $m); $_ isa containment, links (whole: $se, part: $m); "
        "$se has session_key $sk; " + _chk + " try { $m has said_at $t; }; select $mid, $c, $t, $s, $sk;",
        "fetch_messages_meta for visible messages only (fused candidates pass through it)")
    _ft("session_index_live" + _v, "read", "$u: string, $sk: string" + _ep,
        "match " + SPACE + " $se isa session, has session_key == $sk; $_ isa ownership, links (owner: $sp, owned: $se); "
        "$_ isa containment, links (whole: $se, part: $m); $m isa chat_source, has seq $s, has message_id $mid; "
        + _chk + " select $sk, $s, $mid;", "session_index for visible messages only (windows skip hidden ones)")
_ft("hidden_index", "read", "$u: string",
    "match " + SPACE + " " + _ACTIVE + " $rt links (retracted: $m); $m isa chat_source, has message_id $mid; "
    "$_ isa ownership, links (owner: $sp, owned: $m); select $mid;",
    "every message of the user an active retraction retracts (the defensive post-filter; = hidden_messages)")
_ft("hidden_evidence_index", "read", "$u: string",
    "match " + SPACE + " " + _ACTIVE + " $rt links (retracted: $mem); $mem isa memory; "
    "$_ isa sourcing, links (sourced: $mem, evidence: $m); $m isa chat_source, has message_id $mid; "
    "$_ isa ownership, links (owner: $sp, owned: $m); select $mid;",
    "every message of the user that is evidence of a retracted memory (the post-filter; = hidden_evidence)")
_ft("borderline_index", "read", "$u: string",
    "match " + SPACE + " " + _ACTIVE + " $rt has retraction_id $rid; $rt links (borderline: $m); "
    "$m isa chat_source, has message_id $mid; select $rid, $mid;",
    "the borderline messages of each active retraction (the post-filter for engaged retractions)")
_ft("notice_best", "read", "$u: string, $q: " + VEC,
    "match " + SPACE + " " + _ACTIVE + " $rt has retraction_id $rid; $rt links (retracted: $m); "
    "$m isa chat_source, has msg_embedding $e; let $e, $s in cosine_similarity_search(msg_embedding, $q, -1.0); "
    "reduce $best = max($s) groupby $rid;",
    "per active retraction: the best cosine between the query and a message it retracts (would it have ranked?)")
_ft("notice_scope", "read", "$u: string, $q: " + VEC,
    "match " + SPACE + " " + _ACTIVE + " $rt has retraction_id $rid, has scope_embedding $se; "
    "let $se, $s in cosine_similarity_search(scope_embedding, $q, -1.0); select $rid, $s;",
    "per active topic retraction: cosine between the query and its scope phrase")
_ft("retraction_owner", "read", "$rid: string",
    "match $rt isa retraction, has retraction_id == $rid; $rt links (request: $r); "
    "$_ isa ownership, links (owner: $sp, owned: $r); $sp isa memory_space, has user_key $u; select $rid, $u;",
    "owner of a notice item (ntc_<retraction id>) for /admin/owner")
# The audit (one pre-registered query, per user or for everyone): every retraction with its request message, kind,
# scope, how many messages it retracts (hard) and holds as borderline, and its revocation if any.
_AUDIT_BODY = ("$rt isa retraction, links (request: $req), has retraction_id $rid, has retraction_kind $k, "
               "has scope_kind $sc, has recorded_at $rec; $_ isa ownership, links (owner: $sp, owned: $req); "
               "$sp has user_key $uk; $req has message_id $rmid, has seq $rs; "
               "try { $rt has scope_text $st; }; try { $rt has scope_from $sf; }; try { $rt has scope_to $sto; }; "
               "try { $rt has scope_rule $rule; }; try { $req has said_at $rat; }; "
               "try { $rv isa revocation, links (revoked: $rt, request: $vr); $vr has message_id $vmid; }; "
               "try { $rt links (retracted: $x); $x isa chat_source; }; "
               "reduce $hides = count($x) groupby $uk, $rid, $k, $sc, $st, $sf, $sto, $rule, $rmid, $rs, $rat, $rec, "
               "$vmid;")
_ft("audit_retractions", "read", "$u: string", "match " + SPACE + " " + _AUDIT_BODY,
    "the audit, one user: every retraction, its request, kind, scope, messages it hides, and its revocation")
_ft("audit_retractions_all", "read", "", "match $sp isa memory_space; " + _AUDIT_BODY, "the audit, every user")
_ft("audit_borderline_all", "read", "",
    "match $sp isa memory_space; $rt isa retraction, links (request: $req), has retraction_id $rid; "
    "$_ isa ownership, links (owner: $sp, owned: $req); $rt links (borderline: $x); $x isa chat_source; "
    "reduce $n = count($x) groupby $rid;",
    "the audit's second column, every user")
_ft("audit_borderline", "read", "$u: string",
    "match " + SPACE + " $rt isa retraction, links (request: $req), has retraction_id $rid; "
    "$_ isa ownership, links (owner: $sp, owned: $req); $rt links (borderline: $x); $x isa chat_source; "
    "reduce $n = count($x) groupby $rid;",
    "the audit's second column: borderline messages per retraction")


def eng_params(engaged_ids: Sequence[str]) -> dict[str, str]:
    """$e1..$e4 for the live templates: the engaged retraction ids, padded with NO_ID."""
    ids = list(engaged_ids)[:N_ENGAGED]
    ids += [NO_ID] * (N_ENGAGED - len(ids))
    return {"e%d" % (i + 1): x for i, x in enumerate(ids)}


def _dry_run(u: str, sk: str, rec: str) -> list:
    """Dry-run steps for the forget templates (after the base plan: the check user has messages m0..m3, seq 0..3)."""
    from tam.service.queries import _sample_vector
    tv = {"tv": [_sample_vector("tv")]}
    rid = u + "-rt"
    none = eng_params([])
    base = {"u": u, "req": u + "-m3", "rid": rid, "kind": "forget", "sk": "topic", "st": "check", "rule": "check",
            "rec": rec}
    plan = [
        ("fg_layout", [{"u": u, "rseq": 3}], None, 3),
        ("fg_requests", [{"u": u}], None, 0),
        ("fg_restores", [{"u": u}], None, 0),
        ("fg_cos", [{"u": u, "rseq": 3}], tv, None),
        ("fg_contains", [{"u": u, "rseq": 4, "kw": "TEMPLATE"}, {"u": u, "rseq": 4, "kw": "nothing-like-it"}], None, 4),
        ("fg_time", [{"u": u, "rseq": 4, "spk": "user", "from": "2026-01-01T00:00:00.000",
                      "to": "2026-01-02T00:00:00.000"}], None, 2),
        ("fg_time_named", [{"u": u, "rseq": 4, "spk": "user", "nm": "Check", "from": "2026-01-01T00:00:00.000",
                            "to": "2026-01-02T00:00:00.000"}], None, 1),
        ("fg_copies", [{"u": u, "mid": u + "-m0"}], None, 3),
        ("fg_vectors", [{"u": u, "mid": u + "-m0"}, {"u": u, "mid": u + "-m1"}, {"u": u + "x", "mid": u + "-m2"}], None, 2),
        ("fg_near", [{"u": u, "rseq": 4}], {"tv": [_sample_vector("m0")]}, 1),
        ("fg_insert_retraction_topic", [base], {"se": [_sample_vector("tv")]}, 1),
        ("fg_link_retracted", [{"u": u, "rid": rid, "mid": u + "-m0"}], None, 1),
        ("fg_link_borderline", [{"u": u, "rid": rid, "mid": u + "-m1"}], None, 1),
        ("fg_insert_retraction_time", [dict(base, rid=rid + "t", sk="time", **{"from": "2026-01-01T00:00:00.000",
                                                                               "to": "2026-01-02T00:00:00.000"})],
         None, 1),
        ("fg_insert_retraction", [dict(base, rid=rid + "l", sk="last")], None, 1),
        ("fg_requests", [{"u": u}], None, 3),
        ("fg_prev_request", [{"u": u, "sk": sk, "pseq": 3}, {"u": u, "sk": sk, "pseq": 2}], None, 3),
        ("fg_active", [{"u": u}], None, 3),
        ("fg_restore_cos", [{"u": u}], tv, 1),
        ("hidden_index", [{"u": u}], None, 1),
        ("hidden_evidence_index", [{"u": u}], None, 0),
        ("borderline_index", [{"u": u}], None, 1),
        ("notice_best", [{"u": u}], {"q": [_sample_vector("q")]}, 1),
        ("notice_scope", [{"u": u}], {"q": [_sample_vector("q")]}, 1),
        ("fetch_messages_live", [{"u": u, "mid": u + "-m0"}, {"u": u, "mid": u + "-m2"}], None, 1),
        ("fetch_messages_live_ev", [{"u": u, "mid": u + "-m0"}, {"u": u, "mid": u + "-m2"}], None, 1),
        ("fetch_messages_live_eng", [dict(eng_params([rid]), u=u, mid=u + "-m1"),
                                     dict(eng_params([rid]), u=u, mid=u + "-m2")], None, 1),
        ("fetch_messages_live_ev_eng", [dict(eng_params([rid]), u=u, mid=u + "-m1"),
                                        dict(none, u=u, mid=u + "-m1")], None, 1),
        ("fetch_messages_meta_live", [{"u": u, "mid": u + "-m0"}, {"u": u, "mid": u + "-m1"}], None, 1),
        ("fetch_messages_meta_live_ev", [{"u": u, "mid": u + "-m0"}, {"u": u, "mid": u + "-m1"}], None, 1),
        ("fetch_messages_meta_live_eng", [dict(none, u=u, mid=u + "-m0"), dict(none, u=u, mid=u + "-m1")], None, 1),
        ("fetch_messages_meta_live_ev_eng", [dict(eng_params([rid]), u=u, mid=u + "-m1")], None, 0),
        ("session_index_live", [{"u": u, "sk": sk}], None, 3),
        ("session_index_live_ev", [{"u": u, "sk": sk}], None, 3),
        ("session_index_live_eng", [dict(none, u=u, sk=sk)], None, 3),
        ("session_index_live_eng", [dict(eng_params(["x", rid]), u=u, sk=sk)], None, 2),
        ("session_index_live_ev_eng", [dict(eng_params(["x", "y", "z", rid]), u=u, sk=sk)], None, 2),
        ("retraction_owner", [{"rid": rid}], None, 1),
        ("audit_retractions", [{"u": u}], None, 3),
        ("audit_borderline", [{"u": u}], None, 1),
        ("audit_retractions_all", [], None, None),
        ("audit_borderline_all", [], None, None),
        ("fg_insert_revocation", [{"u": u, "rid": rid, "req": u + "-m2", "vid": u + "-v", "rec": rec}], None, 1),
        ("fg_restores", [{"u": u}], None, 1),
        ("hidden_index", [{"u": u}], None, 0),
        ("fetch_messages_live", [{"u": u, "mid": u + "-m0"}], None, 1),
    ]
    for lim in Q.RECALL_LIMITS:
        for v, (_, eng) in LIVE_VARIANTS.items():
            plan.append(("vector_recall_live%s_%d" % (v, lim), [dict(none, u=u) if eng else {"u": u}],
                         {"q": [_sample_vector("q")]}, 4))
    return plan


Q.DRY_RUN_EXTRA.append(_dry_run)


def recall_live_template(n: int, variant: str = "") -> Q.Template:
    for lim in Q.RECALL_LIMITS:
        if lim >= n:
            return Q.LIBRARY["vector_recall_live%s_%d" % (variant, lim)]
    return Q.LIBRARY["vector_recall_live%s_%d" % (variant, Q.RECALL_LIMITS[-1])]


# ------------------------------------------------------------------------------------------------ TypeDB resolver
# Hook for E1's subject registry: (tx, user_id, request, layout) -> extra message ids for the hard tier.
SUBJECT_HOOKS: list[Callable[..., Iterable[str]]] = []


def fmt_dt(d: dt.datetime) -> str:
    return d.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]


class Resolver:
    """Resolves one detected request against TypeDB inside the Add's write transaction (reads see the Add's own
    uncommitted messages), then writes the retraction or revocation."""

    def __init__(self, rule: TopicRule = DEFAULT_RULE):
        self.rule = rule

    def layout(self, tx, uid: str, rseq: int) -> Layout:
        rows = Q.run(tx, Q.LIBRARY["fg_layout"], [{"u": uid, "rseq": rseq}]).rows
        return Layout(Msg(r["mid"], int(r["s"]), r["spk"], r.get("nm"), r["sk"], r.get("t")) for r in rows)

    def request_mids(self, tx, uid: str) -> set[str]:
        a = Q.run(tx, Q.LIBRARY["fg_requests"], [{"u": uid}]).column("mid")
        b = Q.run(tx, Q.LIBRARY["fg_restores"], [{"u": uid}]).column("mid")
        return set(a) | set(b)

    def _copies(self, tx, uid: str):
        def f(mids: list[str]) -> dict[str, list[str]]:
            out: dict[str, list[str]] = {}
            for k in range(0, len(mids), 500):
                for r in Q.run(tx, Q.LIBRARY["fg_copies"], [{"u": uid, "mid": m} for m in mids[k:k + 500]]).rows:
                    if len(r["c"]) >= COPY_MIN_CHARS:
                        out.setdefault(r["mid"], []).append(r["omid"])
            return out
        return f

    def _near(self, tx, uid: str, rseq: int):
        def f(seeds: list[str]) -> dict[str, dict[str, float]]:
            vecs = {r["mid"]: r["e"] for r in Q.run(tx, Q.LIBRARY["fg_vectors"],
                                                    [{"u": uid, "mid": m} for m in seeds]).rows}
            out: dict[str, dict[str, float]] = {}
            for sd in seeds:
                if sd in vecs:
                    rows = Q.run(tx, Q.LIBRARY["fg_near"], [{"u": uid, "rseq": rseq}], vectors={"tv": [vecs[sd]]}).rows
                    out[sd] = {r["mid"]: float(r["sc"]) for r in rows if r["mid"] != sd}
            return out
        return f

    def resolve(self, tx, uid: str, req: Request, request_mid: str, rseq: int, speaker: str, name: Optional[str],
                session: str, tv=None, exclude: Optional[set[str]] = None) -> Resolution:
        layout = self.layout(tx, uid, rseq)
        exclude = self.request_mids(tx, uid) if exclude is None else exclude
        cos: dict[str, float] = {}
        hits: dict[str, int] = {}
        time_mids: list[str] = []
        if req.scope == "topic":
            if tv is not None:
                cos = {r["mid"]: float(r["sc"]) for r in Q.run(tx, Q.LIBRARY["fg_cos"], [{"u": uid, "rseq": rseq}],
                                                                 vectors={"tv": [tv]}).rows}
            kws = keywords(req.topic or "")
            if kws and self.rule.lam > 0:
                for r in Q.run(tx, Q.LIBRARY["fg_contains"], [{"u": uid, "rseq": rseq, "kw": k} for k in kws]).rows:
                    hits[r["mid"]] = hits.get(r["mid"], 0) + 1
        elif req.scope == "time" and req.window is not None:
            row = {"u": uid, "rseq": rseq, "spk": speaker, "from": fmt_dt(req.window.start),
                   "to": fmt_dt(req.window.end)}
            if name is not None:
                row["nm"] = name
                time_mids = Q.run(tx, Q.LIBRARY["fg_time_named"], [row]).column("mid")
            else:
                time_mids = Q.run(tx, Q.LIBRARY["fg_time"], [row]).column("mid")
        extra: list[str] = []
        for hook in SUBJECT_HOOKS:   # E1: subject registry (aliases, part-of closure) adds targets
            extra.extend(hook(tx, uid, req, layout))
        self.last_signals = {"layout": layout, "cos": cos, "hits": hits}   # read by tam.forget.scope2 (FV2)
        return resolve(req, layout, speaker=speaker, name=name, session=session, exclude=exclude, rule=self.rule,
                       cos=cos, hits=hits, time_mids=time_mids, copies=self._copies(tx, uid),
                       near=self._near(tx, uid, rseq), extra_hard=extra)

    def write_retraction(self, tx, uid: str, req: Request, request_mid: str, res: Resolution, now: str,
                         se=None) -> str:
        rid = retraction_key(uid, request_mid)
        row = {"u": uid, "req": request_mid, "rid": rid, "kind": req.kind, "sk": req.scope,
               "st": req.scope_text(), "rule": res.rule[:500], "rec": now}
        if req.scope == "topic" and se is not None:
            n = len(Q.run(tx, Q.LIBRARY["fg_insert_retraction_topic"], [row], vectors={"se": [se]}))
        elif req.scope == "time" and req.window is not None:
            row.update({"from": fmt_dt(req.window.start), "to": fmt_dt(req.window.end)})
            n = len(Q.run(tx, Q.LIBRARY["fg_insert_retraction_time"], [row]))
        else:
            n = len(Q.run(tx, Q.LIBRARY["fg_insert_retraction"], [row]))
        if n != 1:
            raise RuntimeError("fg_insert_retraction: expected 1 row, got %d" % n)
        self.link(tx, uid, rid, res.hard, "fg_link_retracted")
        self.link(tx, uid, rid, res.soft, "fg_link_borderline")
        return rid

    @staticmethod
    def link(tx, uid: str, rid: str, mids: Sequence[str], template: str) -> None:
        for k in range(0, len(mids), 500):
            part = mids[k:k + 500]
            n = len(Q.run(tx, Q.LIBRARY[template], [{"u": uid, "rid": rid, "mid": m} for m in part]))
            if n != len(part):
                raise RuntimeError("%s: expected %d rows, got %d" % (template, len(part), n))

    def restore_targets(self, tx, uid: str, req: Request, tv=None) -> list[str]:
        act = Q.run(tx, Q.LIBRARY["fg_active"], [{"u": uid}]).rows
        active = sorted({(r["rid"], int(r["rs"])) for r in act if r.get("rid")})
        sc: dict[str, float] = {}
        if req.scope == "topic" and tv is not None and active:
            sc = {r["rid"]: float(r["sc"]) for r in Q.run(tx, Q.LIBRARY["fg_restore_cos"], [{"u": uid}],
                                                           vectors={"tv": [tv]}).rows}
        return restore_targets(active, sc, req.scope == "topic")

    def write_revocation(self, tx, uid: str, rid: str, request_mid: str, now: str) -> str:
        vid = revocation_key(uid, request_mid + ":" + rid)
        n = len(Q.run(tx, Q.LIBRARY["fg_insert_revocation"],
                      [{"u": uid, "rid": rid, "req": request_mid, "vid": vid, "rec": now}]))
        if n != 1:
            raise RuntimeError("fg_insert_revocation: expected 1 row, got %d" % n)
        return vid


__all__ = ["Active", "Cand", "DEFAULT_NOTICE", "DEFAULT_RULE", "FORGET_TEMPLATES", "Layout", "Msg", "NoticeRule",
           "Resolution", "Resolver", "SUBJECT_HOOKS", "TOPIC_TASK", "TopicRule", "eng_params", "engaged", "expand",
           "keywords", "last_scope", "lex_hits", "neighbours", "notice_id", "notice_text", "noticed",
           "recall_live_template", "resolve",
           "restore_targets", "retraction_key", "revocation_key", "select_topic", "topic_text"]
