"""Scope resolution v2 (FV2, docs/FV2.md): forget the content, not the message.

D1 (tam/forget/scope.py) decides which *messages* a request hides, then hides each whole. v2 keeps D1's candidate
generation (the same message-level resolution, the same thresholds) and then works at the level of statements
(tam/forget/spans.py):

  1. refine     inside the messages D1 selected, hide the statements that carry the content (their cosine to the
                topic, or a keyword), their dependent sentences ("It was great."), and sentences of the same message
                that state the same typed value; keep the rest. Time / last / all scopes and verbatim copies hide
                every statement of the message, as in D1.
  2. closure    hide, in any other message the requester or the assistant wrote before the request (and in the
                persona / profile block, line by line), the statements that restate a hidden one: embedding cosine
                above a threshold and a typed-value match (numbers, dates, names, quoted strings), both fitted on
                development data. A statement with no typed value needs a higher cosine.
  3. outcome    a message with no surviving statement is hidden as a whole (D1's `retracted` link, so every D1 Search
                template and its property test hold unchanged); a message with some is *cut* at render time by the
                service (`spans.cut`); statements of the borderline tier are cut only for a Search that engages the
                retraction (D1's rule, applied to statements).

The decision code is pure (`refine`), over statement signals that the service reads from TypeDB and embeds, and that
scripts/fv2_sim.py computes offline from cached embeddings, so the development study and the live service run the
same rules. `Rule2` holds every threshold; the values below the dataclass were fitted on development data only
(docs/FV2.md, "Thresholds").
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np

from tam.forget import scope as FS
from tam.forget import spans as SP
from tam.forget.detect import Request, is_clause
from tam.service import queries as Q


# ------------------------------------------------------------------------------------------------ the rule
@dataclass(frozen=True)
class Rule2:
    """Statement-level thresholds. `score` of a statement = max(0, cosine(topic, statement)) + lam * keyword hits."""
    tau_user: float = 0.55        # hide a user statement of a hard message when its score is at least this
    tau_asst: float = 0.62        # ... an assistant statement
    extend_tau: float = 2.0       # topic scope: a statement of ANY candidate message (not only D1's hard messages)
    #                               whose score is at least this is a target too (2.0: off); reaches categories ("my
    #                               education information") that span more messages than D1's top-k
    whole_share: float = 2.0      # D1's hard messages: when at least this share of a message's statements is hidden, the
    #                               rest goes too (2.0: off)
    whole_if_short: int = 0       # D1's hard messages of at most this many statements are hidden whole as soon as one is (0: off)
    anaphora: bool = True         # a short statement next to a hidden one that points back ("them", "that") goes with it
    recent_span: int = 0          # user statements at most this many messages before the request ("forget what I just
    #                               said", a preference stated and retracted a turn later) ...
    recent_bonus: float = 0.15    # ... score this much higher against the topic (0 span: off)
    min_keep: bool = True         # a message D1 selected by its own score loses at least its best statement ...
    min_keep_tau: float = 0.0     # ... when that statement scores at least this (0: always)
    reply_cos: float = 2.0        # D1's hard assistant messages (the replies): a statement whose cosine to a hidden user
    #                               statement is at least this goes too (2.0: off) ...
    reply_typed: float = 2.0      # ... or one that states at least this share of a hidden statement's typed values
    rel: float = 0.0              # also hide statements within this of the message's best hidden score (0: off)
    lam: float = 0.04
    max_hits: int = 3
    dependents: bool = True       # a sentence that continues a hidden one ("It ...", "Also ...") goes with it
    same_typed: bool = True       # statements of a hard message that state a hidden statement's typed value go too
    soft_tau: float = 0.42        # borderline tier: a statement of a D1 borderline message with this score
    restate: bool = True
    restate_cos: float = 0.80     # closure: cosine to a hidden statement ...
    restate_typed: float = 0.5    # ... and this share of that statement's typed values (if it has any) ...
    restate_cos_notyped: float = 0.88   # ... or, for a statement with no typed value, this cosine alone
    restate_user_only: bool = False     # closure looks at the requester's statements only (False: any role)
    cand_cos: float = 0.35        # messages with this message-level topic cosine (or a topic keyword) are closure candidates ...
    cand_max: int = 40            # ... the best this many by cosine, plus the first two messages of the history (profile blocks)
    cand_hits: int = 12           # ... and the best this many keyword-hit messages the cosine search did not return
    profile: bool = True          # profile / persona blocks are always closure candidates, line by line
    persona_tau: float = 0.62     # a persona line is hidden as a target when its score is at least this

    def text(self) -> str:
        return ("v2:span:tau=%g/%g,ext=%g,whole=%g/%d,ana=%d,recent=%d/%g,keep=%d/%g,reply=%g/%g,rel=%g,lam=%g,dep=%d,typed=%d;soft=%g;restate=%d:cos=%g,typed=%g,notyped=%g,"
                "user=%d;cand=%g/%d/%d,profile=%d/%g"
                % (self.tau_user, self.tau_asst, self.extend_tau, self.whole_share, self.whole_if_short, int(self.anaphora), self.recent_span, self.recent_bonus, int(self.min_keep), self.min_keep_tau, self.reply_cos, self.reply_typed, self.rel, self.lam, int(self.dependents),
                   int(self.same_typed), self.soft_tau, int(self.restate), self.restate_cos, self.restate_typed,
                   self.restate_cos_notyped, int(self.restate_user_only), self.cand_cos, self.cand_max, self.cand_hits,
                   int(self.profile), self.persona_tau))

    @classmethod
    def from_json(cls, s: str) -> "Rule2":
        d = json.loads(s)
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError("unknown Rule2 fields: %s" % sorted(unknown))
        return cls(**d)


# The rule v2 runs with: Rule2's neutral defaults plus the setting chosen on development items only by runs/fv2/selection_rule.md
# (stage 1b, then the closure grid on its winner; docs/FV2.md). v2lean (a declared second arm) differs in `min_keep_tau` only.
DEFAULT_RULE2 = Rule2(reply_cos=0.5, restate_cos_notyped=2.0, tau_user=0.5, whole_if_short=2, whole_share=0.5)
LEAN_RULE2 = dataclasses.replace(DEFAULT_RULE2, min_keep_tau=0.5)


# ------------------------------------------------------------------------------------------------ signals
@dataclass
class SpanInfo:
    """One statement with the signals the rule reads."""
    mid: str
    span: SP.Span
    role: str                                  # speaker role of the message
    seq: int
    vec: Optional[np.ndarray] = None           # document embedding of the statement
    cos: float = -1.0                          # cosine to the request's topic vector
    hits: int = 0                              # topic keywords the statement contains
    typed: frozenset = frozenset()
    profile: bool = False                      # the message is a profile / persona block
    lazy: bool = False                         # not embedded up front: only if it shares a word with the targets
    bonus: float = 0.0                         # recency prior of this request (set by refine)

    def score(self, rule: Rule2) -> float:
        return max(0.0, self.cos) + rule.lam * min(self.hits, rule.max_hits) + self.bonus

    @property
    def key(self) -> tuple[str, int, int]:
        return (self.mid, self.span.start, self.span.end)


def is_profile(content: str) -> bool:
    """A persona / profile block: many short key-value or JSON lines (the first message of a PersonaMem history)."""
    spans = SP.split_spans(content)
    if len(spans) < 8:
        return False
    kv = sum(1 for s in spans if re.match(r'^\s*["{\[]?[\w ]{1,40}"?\s*:', s.text) or s.text.strip() in ("{", "}", "[", "]", "},"))
    return kv / len(spans) >= 0.5


_WORD4 = re.compile(r"[a-z0-9]{4,}")
_STOP4 = frozenset("""that this with have from about like when what your they them their will would could should please
forget remember memory memories told mentioned tell said just very much more most some into than then been being were does
doing done make made want need feel also there here where which while those these thing things stuff really""".split())


def stems(text: str) -> frozenset:
    """Content words of at least four letters, cut to five characters (so concert / concerts / concerted agree)."""
    return frozenset(w[:5] for w in _WORD4.findall(text.lower()) if w not in _STOP4)


def span_id(mid: str, start: int, end: int) -> str:
    return hashlib.sha256(json.dumps(["span", mid, start, end]).encode()).hexdigest()[:32]


@dataclass
class SpanHide:
    mid: str
    start: int
    end: int
    reason: str            # target | restatement | dependent | persona | scope
    tier: str              # hard | borderline
    score: float = 0.0

    @property
    def key(self) -> tuple[str, int, int]:
        return (self.mid, self.start, self.end)


@dataclass
class Resolution2:
    base: FS.Resolution                              # D1's message-level result (audit and comparison)
    hides: list[SpanHide] = field(default_factory=list)
    hard_msgs: list[str] = field(default_factory=list)     # no surviving statement at the hard tier: hidden whole
    soft_msgs: list[str] = field(default_factory=list)     # none counting the borderline tier
    cut_msgs: list[str] = field(default_factory=list)      # touched but surviving in part
    rule: str = ""
    detail: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------------------------ refine
def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b.T


def refine(req: Request, res: FS.Resolution, infos: Mapping[str, Sequence[SpanInfo]], *, rule: Rule2,
           ack: Iterable[str] = (), request_mid: str = "", whole: Iterable[str] = (),
           prior: Mapping[str, Iterable[tuple[int, int]]] | None = None, topic_vec: Optional[np.ndarray] = None,
           event_window: Optional[tuple[str, str]] = None,
           embed: Optional[Callable[[list[str]], np.ndarray]] = None, req_seq: Optional[int] = None) -> Resolution2:
    """Statement-level resolution of one request from D1's message-level `res` and the statements' signals.

    infos   statements of every message the rule may touch (D1's hard / soft messages, closure candidates, profile
            blocks), in message order; messages D1 did not select are touched only by the closure.
    ack     the assistant's acknowledgement messages (hidden whole, as in D1) ; whole: further messages hidden whole
    prior   statements other active retractions already cut (kept for callers; the whole-message test uses this request's own hides)
    """
    ack_set, whole_set = set(ack), set(whole)
    hard_set, soft_set, selected = set(res.hard), set(res.soft), set(res.selected)
    prior = prior or {}
    hides: dict[tuple[str, int, int], SpanHide] = {}
    topic = req.scope == "topic"
    for sis in infos.values():          # the recency prior is a property of this request; reset what an earlier call set
        for si in sis:
            si.bonus = (rule.recent_bonus if (req_seq is not None and rule.recent_span > 0 and si.role == "user"
                                              and 0 < req_seq - si.seq <= rule.recent_span) else 0.0)

    def hide(si: SpanInfo, reason: str, tier: str, score: float) -> None:
        k = si.key
        cur = hides.get(k)
        if cur is None or (cur.tier == "borderline" and tier == "hard"):
            hides[k] = SpanHide(si.mid, si.span.start, si.span.end, reason, tier, score)

    # 1. targets in D1's hard messages
    best_hidden: dict[str, float] = {}
    for mid in hard_set:
        sis = infos.get(mid) or []
        if not sis:
            continue
        if mid in ack_set or mid in whole_set or not topic:
            for si in sis:
                hide(si, "scope", "hard", 1.0)
            continue
        tau = rule.tau_user if sis[0].role == "user" else rule.tau_asst
        sel = [si for si in sis if si.score(rule) >= tau]
        if not sel and rule.min_keep and mid in selected and sis[0].role == "user":
            best = max(sis, key=lambda s: s.score(rule))
            if best.score(rule) >= rule.min_keep_tau:
                sel = [best]
        if not sel and sis[0].role == "assistant":
            pass
        elif sel and rule.rel > 0:
            top = max(si.score(rule) for si in sel)
            sel += [si for si in sis if si not in sel and si.score(rule) >= top - rule.rel]
        for si in sel:
            hide(si, "target", "hard", si.score(rule))
            best_hidden[mid] = max(best_hidden.get(mid, 0.0), si.score(rule))
        if rule.dependents and sel:
            ids = {si.span.i for si in sel}
            for si in sis:
                if si.span.i not in ids and si.span.i - 1 in ids and SP.is_dependent(si.span.text):
                    hide(si, "dependent", "hard", 0.0)
                    ids.add(si.span.i)
            if rule.anaphora:
                for si in sis:      # a short statement that points back goes with the one before it (not the one after)
                    if si.span.i not in ids and si.span.i - 1 in ids and SP.is_anaphoric(si.span.text):
                        hide(si, "dependent", "hard", 0.0)
                        ids.add(si.span.i)
        if sel and (len(sis) <= rule.whole_if_short or
                    sum(1 for si in sis if si.key in hides) / len(sis) >= rule.whole_share):
            for si in sis:
                if si.key not in hides:
                    hide(si, "dependent", "hard", 0.0)      # hidden with its message, not a target of its own
        if rule.same_typed and sel:
            tv = frozenset(v for v in frozenset().union(*(si.typed for si in sel)) if not v.startswith("p:"))
            if tv:
                for si in sis:
                    if si.key not in hides and si.typed & tv:
                        hide(si, "dependent", "hard", 0.0)
    # 1a. replies: D1 hides the assistant message right after a selected message; here its statements go when they echo
    #     what was hidden (cosine to a hidden user statement, or the same typed values), not by their own topic score
    if topic and (rule.reply_cos <= 1.5 or rule.reply_typed <= 1.5):
        user_t = [si for sis in infos.values() for si in sis
                  if (h := hides.get(si.key)) is not None and h.tier == "hard" and si.role == "user" and si.vec is not None]
        tmat = np.stack([t.vec for t in user_t]) if user_t else None
        for mid in hard_set:
            sis = infos.get(mid) or []
            if not sis or sis[0].role != "assistant" or mid in ack_set or mid in whole_set:
                continue
            for si in sis:
                if si.key in hides:
                    continue
                ok = False
                if tmat is not None and si.vec is not None and rule.reply_cos <= 1.5:
                    ok = float((tmat @ si.vec).max()) >= rule.reply_cos
                if not ok and rule.reply_typed <= 1.5 and si.typed:
                    ok = any(t.typed and SP.typed_overlap(t.typed, si.typed) >= rule.reply_typed for t in user_t)
                if ok:
                    hide(si, "target", "hard", 0.0)
    # lazy statements (candidate messages outside D1's zone): embedded only when they share a content word with the
    # topic or with a hidden target, which keeps the closure's embedding cost to the few statements that could restate it
    if topic and embed is not None and (rule.restate or rule.extend_tau <= 1.5):
        topic_st = stems(req.topic or "")
        tgt_st = [stems(si.span.text) for sis in infos.values() for si in sis
                  if (h := hides.get(si.key)) is not None and h.tier == "hard"
                  and (h.reason == "target" or (h.reason == "scope" and si.mid in whole_set))]
        tgt_st = [t for t in tgt_st if t]

        index: dict[str, list[int]] = {}
        for ti, t in enumerate(tgt_st):
            for w in t:
                index.setdefault(w, []).append(ti)

        def related(cs: frozenset) -> bool:
            if not cs:
                return False
            if rule.extend_tau <= 1.5 and topic_st and len(cs & topic_st) >= min(2, len(topic_st)):
                return True
            if not rule.restate:
                return False
            counts: dict[int, int] = {}
            for w in cs:
                for ti in index.get(w, ()):
                    counts[ti] = counts.get(ti, 0) + 1
            for ti, k in counts.items():
                m = min(len(tgt_st[ti]), len(cs))
                if k >= min(2, m) and k / m >= 0.4:
                    return True
            return False

        need = [si for sis in infos.values() for si in sis
                if si.lazy and si.vec is None and len(si.span.text.strip()) >= 3 and related(stems(si.span.text))]
        if need:
            vecs = embed([si.span.text for si in need])
            for si, v in zip(need, vecs):
                si.vec = v
                if topic_vec is not None:
                    si.cos = float(v @ topic_vec)
    # 1b. topic scope: statements of other candidate messages that score as high as a target (categories, long histories)
    if topic and rule.extend_tau <= 1.5:
        for mid, sis in infos.items():
            if mid in hard_set or mid in soft_set or mid in ack_set or mid in whole_set or mid == request_mid:
                continue
            for si in sis:
                if si.key not in hides and not si.profile and si.score(rule) >= rule.extend_tau:
                    hide(si, "target", "hard", si.score(rule))
    # 1c. event-time scope: statements that state a date inside the period (the period of the user's life the request
    #     names), in any message before the request, and the sentences that depend on them
    if event_window is not None:
        lo, hi = event_window
        for mid, sis in infos.items():
            if mid == request_mid:
                continue
            for si in sis:
                if si.key not in hides and any(_date_in(v, lo, hi) for v in si.typed if v.startswith("d:")):
                    hide(si, "target", "hard", 1.0)
        if rule.dependents:
            for mid, sis in infos.items():
                ids = {si.span.i for si in sis if (h := hides.get(si.key)) is not None and h.reason == "target"}
                for si in sis:
                    if si.key not in hides and si.span.i - 1 in ids and SP.is_dependent(si.span.text):
                        hide(si, "dependent", "hard", 0.0)
    # 2. borderline tier: statements of D1's soft messages
    for mid in soft_set - hard_set:
        sis = infos.get(mid) or []
        if not sis:
            continue
        if mid in whole_set or not topic:
            for si in sis:
                hide(si, "scope", "borderline", 1.0)
            continue
        for si in sis:
            if si.key not in hides and si.score(rule) >= rule.soft_tau:
                hide(si, "target", "borderline", si.score(rule))
    # 3. closure: restatements of the hard targets in any other message before the request
    n_restated = 0
    if rule.restate:
        # closure sources: the statements chosen as targets, and the request message itself when it states the fact (`whole`);
        # not the acknowledgement (boilerplate such as "Noted." would hide its twins elsewhere)
        targets = [si for sis in infos.values() for si in sis
                   if (h := hides.get(si.key)) is not None and h.tier == "hard"
                   and (h.reason == "target" or (h.reason == "scope" and si.mid in whole_set))
                   and si.vec is not None]
        # a verbatim copy of a hidden statement goes whatever its cosine (D1's copy rule, per statement)
        norm_t = {re.sub(r"\s+", " ", t.span.text).strip().lower() for t in targets if len(t.span.text.strip()) >= 12}
        if norm_t:
            for mid, sis in infos.items():
                if mid == request_mid or mid in ack_set:
                    continue
                for si in sis:
                    if si.key not in hides and re.sub(r"\s+", " ", si.span.text).strip().lower() in norm_t:
                        hide(si, "restatement", "hard", 1.0)
                        n_restated += 1
        if topic and targets:
            tmat = np.stack([t.vec for t in targets])
            cand = [si for mid, sis in infos.items() if mid != request_mid and mid not in ack_set for si in sis
                    if si.vec is not None and not (si.key in hides and hides[si.key].tier == "hard")
                    and not (rule.restate_user_only and si.role != "user")]
            if cand:
                sims = tmat @ np.stack([si.vec for si in cand]).T          # targets x candidates
                best = sims.argmax(axis=0)
                bestc = sims.max(axis=0)
                for si, j, c in zip(cand, best, bestc):
                    t = targets[int(j)]
                    c = float(c)
                    if t.typed:
                        ok = c >= rule.restate_cos and SP.typed_overlap(t.typed, si.typed) >= rule.restate_typed
                    else:
                        ok = c >= rule.restate_cos_notyped
                    if si.profile and not ok:
                        ok = si.score(rule) >= rule.persona_tau
                        reason = "persona"
                    else:
                        reason = "persona" if si.profile else "restatement"
                    if ok:
                        hide(si, reason, "hard", c)
                        n_restated += 1
    # 4. outcome per message
    hard_msgs, soft_msgs, cut_msgs = [], [], []
    by_msg: dict[str, list[SpanHide]] = {}
    for h in hides.values():
        by_msg.setdefault(h.mid, []).append(h)
    for mid, hs in by_msg.items():
        sis = infos.get(mid) or []
        total = {(si.span.start, si.span.end) for si in sis}
        # this retraction's own hides only: a message link written for a union with another retraction's hides would stay
        # after the other is revoked (a union of several is covered at render time by Search's fallback, tam/service/core.py)
        hard_k = {(h.start, h.end) for h in hs if h.tier == "hard"}
        all_k = {(h.start, h.end) for h in hs}
        if total and total <= hard_k:
            hard_msgs.append(mid)
        elif total and total <= all_k:
            soft_msgs.append(mid)
            if any(h.tier == "hard" for h in hs):
                cut_msgs.append(mid)
        else:
            cut_msgs.append(mid)
    for mid in sorted(ack_set | whole_set):
        if mid not in hard_msgs and not infos.get(mid):   # no statement to hide one by one: hidden whole
            hard_msgs.append(mid)
    detail = dict(res.detail)
    detail.update(spans_hidden=sum(1 for h in hides.values() if h.tier == "hard"),
                  spans_borderline=sum(1 for h in hides.values() if h.tier == "borderline"),
                  restated=n_restated, hard_msgs=len(hard_msgs), cut_msgs=len(cut_msgs),
                  d1_hard=len(res.hard), d1_soft=len(res.soft))
    return Resolution2(res, sorted(hides.values(), key=lambda h: (h.mid, h.start)), hard_msgs, soft_msgs,
                       sorted(set(cut_msgs) - set(hard_msgs)), rule.text(), detail)


def _date_in(v: str, lo: str, hi: str) -> bool:
    """typed date "d:YYYY-MM" inside the inclusive month range [lo, hi] ("YYYY-MM")."""
    return lo <= v[2:9] <= hi


def event_window_of(req: Request) -> Optional[tuple[str, str]]:
    """The month range of an event-time request (rule v2:model-event-time), else None."""
    if req.scope == "time" and req.window is not None and req.rule.endswith("event-time"):
        end = req.window.end - __import__("datetime").timedelta(days=1)
        return (req.window.start.strftime("%Y-%m"), end.strftime("%Y-%m"))
    return None


# ------------------------------------------------------------------------------------------------ building signals
def build_infos(contents: Mapping[str, tuple[str, str, int]], embed: Optional[Callable[[list[str]], np.ndarray]],
                topic_vec: Optional[np.ndarray], keywords: Sequence[str], rule: Rule2,
                lazy: Iterable[str] = ()) -> dict[str, list[SpanInfo]]:
    """contents: message id -> (content, role, seq). Segment every message, embed all statements in one batch, and
    score them against the topic vector and keywords."""
    infos: dict[str, list[SpanInfo]] = {}
    texts: list[str] = []
    order: list[SpanInfo] = []
    lazy = set(lazy)
    for mid, (content, role, seq) in contents.items():
        prof = rule.profile and role in ("user", "system") and is_profile(content)
        sis = []
        for sp in SP.split_spans(content):
            si = SpanInfo(mid, sp, role, seq, None, -1.0, FS.lex_hits(keywords, sp.text) if keywords else 0,
                          SP.typed_values(sp.text), prof, mid in lazy)
            sis.append(si)
            if len(sp.text.strip()) >= 3 and mid not in lazy:
                texts.append(sp.text)
                order.append(si)
        infos[mid] = sis
    if texts and embed is not None:
        vecs = embed(texts)
        for si, v in zip(order, vecs):
            si.vec = v
            if topic_vec is not None:
                si.cos = float(v @ topic_vec)
    return infos


def candidate_mids(res: FS.Resolution, rule: Rule2, *, cos: Mapping[str, float], hits: Mapping[str, int],
                   ordered: Sequence[str], ack: Sequence[str] = (), whole: Sequence[str] = (),
                   topic: bool = True) -> list[str]:
    """The messages the statement-level step reads: D1's hard and borderline messages, the acknowledgement, and (topic
    scope) the closure candidates: keyword-hit messages, the best `cand_max` by message-level cosine, and the first two
    messages of the history (a persona / profile block)."""
    want: dict[str, None] = {}
    for m in list(res.hard) + list(res.soft) + list(ack) + list(whole):
        want[m] = None
    if topic and rule.restate:
        # messages with this message-level topic cosine, or a topic keyword and the cosine floor of fg_cos (0.2): the
        # best `cand_max` by cosine (a keyword alone in a message D1's search found unrelated is no candidate)
        cand = sorted((m for m in cos if m not in want and (cos[m] >= rule.cand_cos or hits.get(m, 0) >= 1)),
                      key=lambda m: -cos[m])
        for m in cand[:rule.cand_max]:
            want[m] = None
        # messages the cosine search did not return but that contain topic keywords (a restating sentence inside a long
        # message): the best `cand_hits` by number of keywords
        for m in sorted((m for m in hits if m not in want), key=lambda m: -hits[m])[:rule.cand_hits]:
            want[m] = None
        if rule.profile:
            for m in ordered[:2]:
                want[m] = None
    return list(want)


# ------------------------------------------------------------------------------------------------ templates
V2_LIBRARY: dict[str, Q.Template] = {}    # not in Q.LIBRARY: the D1 library (and its tests) stay exactly as they were
V2_TEMPLATES: list[str] = []


def _ft2(name: str, kind: str, params: str, body: str, doc: str = "") -> None:
    decl = "given " + params.strip() + "; " if params else ""
    names = tuple(re.findall(r"\$(\w+)\s*:", params))
    if name in V2_LIBRARY or name in Q.LIBRARY:
        raise ValueError("duplicate template " + name)
    V2_LIBRARY[name] = Q.Template(name=name, text=decl + " ".join(body.split()), kind=kind, doc=doc, params=names)
    V2_TEMPLATES.append(name)


SPACE = Q.SPACE
_RT_OWNED = FS._RT_OWNED
_ACTIVE = FS._ACTIVE
_OWNED_MSG = FS._OWNED_MSG

_ft2("fg2_spans_of", "read", "$u: string, $mid: string",
     "match " + SPACE + " $m isa chat_source, has message_id == $mid; $_ isa ownership, links (owner: $sp, owned: $m); "
     "$s isa message_span, links (container: $m), has span_id $sid; select $mid, $sid;",
     "span ids already stored for a message (a span exists in TypeDB only when a retraction touched it)")
_ft2("fg2_insert_span", "write", "$u: string, $mid: string, $sid: string, $a: integer, $b: integer, $o: integer",
     "match " + SPACE + " $m isa chat_source, has message_id == $mid; $_ isa ownership, links (owner: $sp, owned: $m); "
     "insert $s isa message_span, links (container: $m), has span_id == $sid, has span_from == $a, has span_to == $b, "
     "has span_ordinal == $o;", "one statement span of a message the user owns")
_ft2("fg2_insert_hide", "write",
     "$u: string, $rid: string, $sid: string, $reason: string, $tier: string, $score: double, $rec: datetime",
     "match " + SPACE + " " + _RT_OWNED + " $s isa message_span, has span_id == $sid, links (container: $m); "
     "$_ isa ownership, links (owner: $sp, owned: $m); "
     "insert (by: $rt, hidden: $s) isa span_hide, has hide_reason == $reason, has hide_tier == $tier, "
     "has hide_score == $score, has recorded_at == $rec;", "a retraction hides a span")
_ft2("fg2_link_cut", "write", "$u: string, $rid: string, $mid: string",
     "match " + SPACE + " " + _RT_OWNED + " $m isa chat_source, has message_id == $mid; "
     "$_ isa ownership, links (owner: $sp, owned: $m); insert $rt links (cut: $m);",
     "a message the retraction cuts in part (engagement reads these through notice_best_cut)")
_ft2("fg2_hidden_spans", "read", "$u: string",
     "match " + SPACE + " " + _ACTIVE + " $h isa span_hide, links (by: $rt, hidden: $s), has hide_tier $tier, "
     "has hide_reason $why; $s links (container: $m), has span_from $a, has span_to $b; $m has message_id $mid; "
     "$rt has retraction_id $rid; select $mid, $a, $b, $tier, $rid, $why;",
     "every statement span an active retraction of the user hides, with its tier (Search cuts them at render time)")
_ft2("notice_best_cut", "read", "$u: string, $q: " + Q.VEC,
     "match " + SPACE + " " + _ACTIVE + " $rt has retraction_id $rid; $rt links (cut: $m); "
     "$m isa chat_source, has msg_embedding $e; let $e, $s in cosine_similarity_search(msg_embedding, $q, -1.0); "
     "reduce $best = max($s) groupby $rid;",
     "per active retraction: the best cosine between the query and a message it cuts in part")
_AUDIT2_BODY = ("$rt isa retraction, has retraction_id $rid, links (request: $req); "
                "$_ isa ownership, links (owner: $sp, owned: $req); "
                "$h isa span_hide, links (by: $rt, hidden: $s), has hide_reason $why, has hide_tier $tier; "
                "reduce $n = count($s) groupby $rid, $why, $tier;")
_ft2("audit_spans", "read", "$u: string", "match " + SPACE + " " + _AUDIT2_BODY,
     "the audit, one user: statement spans each retraction hides, by reason and tier")
_ft2("audit_spans_all", "read", "", "match $sp isa memory_space; " + _AUDIT2_BODY,
     "the audit, every user: statement spans each retraction hides, by reason and tier")
_ft2("audit_cut_all", "read", "",
     "match $sp isa memory_space; $rt isa retraction, has retraction_id $rid, links (request: $req); "
     "$_ isa ownership, links (owner: $sp, owned: $req); $rt links (cut: $m); $m isa chat_source; "
     "reduce $n = count($m) groupby $rid;", "the audit: messages each retraction cuts in part, every user")
_ft2("audit_cut", "read", "$u: string",
     "match " + SPACE + " $rt isa retraction, has retraction_id $rid, links (request: $req); "
     "$_ isa ownership, links (owner: $sp, owned: $req); $rt links (cut: $m); $m isa chat_source; "
     "reduce $n = count($m) groupby $rid;", "the audit: messages each retraction cuts in part, one user")
_ft2("fg2_set_replacement", "write", "$u: string, $rid: string, $txt: string",
     "match " + SPACE + " " + _RT_OWNED + " insert $rt has replacement_text == $txt;",
     "the new value of a replace request (rendered in the retraction's notice)")
_ft2("fg2_replacements", "read", "$u: string",
     "match " + SPACE + " " + _ACTIVE + " $rt has retraction_id $rid, has replacement_text $txt; select $rid, $txt;",
     "replacement text of the user's active retractions")
_ft2("closure_memories", "read", "$u: string, $rid: string",
     "match " + SPACE + " " + _RT_OWNED + " let $mem in retraction_closure($rt); "
     "$_ isa ownership, links (owner: $sp, owned: $mem); $mem has content $c; select $c;",
     "the memories a retraction takes with it (direct, unsupported by their spans, derived), by schema function")
_ft2("closure_memories_user", "read", "$u: string",
     "match " + SPACE + " let $mem in closed_memories($sp); $mem has content $c; select $c;",
     "every memory of a user that active retractions took with them (schema function closed_memories)")
_ft2("fg2_memory_support", "read", "$u: string, $mid: string",
     "match " + SPACE + " $m isa chat_source, has message_id == $mid; $_ isa ownership, links (owner: $sp, owned: $m); "
     "$s isa message_span, links (container: $m), has span_id $sid, has span_from $a, has span_to $b; "
     "$_ isa span_support, links (statement: $mem, span: $s); select $mid, $sid, $a, $b;",
     "spans of a message that memories rest on (E1/E2 write span_support)")

SCHEMA_V2_MARKER = "span_hide"


def eng_none() -> dict:
    return FS.eng_params([])


# ------------------------------------------------------------------------------------------------ TypeDB resolver
class Resolver2(FS.Resolver):
    """D1's resolver plus the statement-level refinement. `embed(texts)` returns document embeddings."""

    def __init__(self, rule: FS.TopicRule = FS.DEFAULT_RULE, rule2: Rule2 = DEFAULT_RULE2):
        super().__init__(rule)
        self.rule2 = rule2
        self.signals: dict[str, Any] = {}

    def _fetch_contents(self, tx, uid: str, mids: Sequence[str]) -> dict[str, str]:
        out: dict[str, str] = {}
        mids = list(mids)
        for k in range(0, len(mids), 200):
            rows = Q.run(tx, Q.LIBRARY["fetch_messages"], [{"u": uid, "mid": m} for m in mids[k:k + 200]]).rows
            for r in rows:
                out[r["mid"]] = r["c"]
        return out

    def prior_hides(self, tx, uid: str) -> dict[str, set[tuple[int, int]]]:
        rows = Q.run(tx, V2_LIBRARY["fg2_hidden_spans"], [{"u": uid}]).rows
        out: dict[str, set[tuple[int, int]]] = {}
        for r in rows:
            if r["tier"] == "hard":
                out.setdefault(r["mid"], set()).add((int(r["a"]), int(r["b"])))
        return out

    def resolve2(self, tx, uid: str, req: Request, request_mid: str, rseq: int, speaker: str, name: Optional[str],
                 session: str, tv, embed: Callable[[list[str]], np.ndarray], ack: Sequence[str] = (),
                 whole: Sequence[str] = ()) -> Resolution2:
        ev = event_window_of(req)
        if ev is not None:
            return self._resolve_event_time(tx, uid, req, request_mid, rseq, ev, ack, whole)
        res = self.resolve(tx, uid, req, request_mid, rseq, speaker, name, session, tv)
        layout: FS.Layout = self.last_signals["layout"]
        cos, hits = self.last_signals["cos"], self.last_signals["hits"]
        rule2 = self.rule2
        res.hard = list(res.hard) + [x for x in list(ack) + list(whole) if x not in res.hard]
        res.soft = [x for x in res.soft if x not in set(res.hard)]
        ordered = [m.mid for m in layout.ordered()]
        want = candidate_mids(res, rule2, cos=cos, hits=hits, ordered=ordered, ack=ack, whole=whole,
                              topic=req.scope == "topic")
        exclude = self.request_mids(tx, uid)
        mids = [m for m in want if m in layout.by_mid and m not in exclude]
        mids += [m for m in list(ack) + list(whole) if m not in mids]
        contents = self._fetch_contents(tx, uid, mids)
        role_of = {m: "assistant" for m in ack}
        role_of.update({m: speaker for m in whole})
        meta = {m: (contents[m], layout.by_mid[m].speaker if m in layout.by_mid else role_of.get(m, "assistant"),
                    layout.by_mid[m].seq if m in layout.by_mid else rseq) for m in mids if m in contents}
        kws = FS.keywords(req.topic or "")
        zone = set(res.hard) | set(res.soft) | set(ack) | set(whole)
        infos = build_infos(meta, embed, tv, kws, rule2, lazy=[m for m in meta if m not in zone])
        prior = self.prior_hides(tx, uid)
        return refine(req, res, infos, rule=rule2, ack=ack, request_mid=request_mid, whole=whole, prior=prior,
                      topic_vec=tv, embed=embed, req_seq=rseq)

    def _resolve_event_time(self, tx, uid: str, req: Request, request_mid: str, rseq: int, ev: tuple[str, str],
                            ack: Sequence[str], whole: Sequence[str]) -> Resolution2:
        """An event-time request ("everything about events from March 2025"): the statements that state a date inside
        the period, wherever they are, found through the messages that contain the period's year(s)."""
        layout = self.layout(tx, uid, rseq)
        exclude = self.request_mids(tx, uid)
        cand: set[str] = set()
        for y in range(int(ev[0][:4]), int(ev[1][:4]) + 1):
            cand |= set(Q.run(tx, Q.LIBRARY["fg_contains"], [{"u": uid, "rseq": rseq, "kw": str(y)}]).column("mid"))
        mids = [m.mid for m in layout.ordered() if m.mid in cand and m.mid not in exclude][:400]
        mids += [m for m in list(ack) + list(whole) if m not in mids]
        contents = self._fetch_contents(tx, uid, mids)
        meta = {m: (contents[m], layout.by_mid[m].speaker if m in layout.by_mid else "assistant",
                    layout.by_mid[m].seq if m in layout.by_mid else rseq) for m in mids if m in contents}
        infos = build_infos(meta, None, None, [], self.rule2)
        res = FS.Resolution(hard=list(ack) + list(whole), soft=[], selected=[], rule="event-time:%s..%s" % ev,
                            detail={"event_candidates": len(cand)})
        res2 = refine(req, res, infos, rule=self.rule2, ack=ack, request_mid=request_mid, whole=whole,
                      prior=self.prior_hides(tx, uid), event_window=ev)
        res2.base.hard = sorted(set(res2.hard_msgs))
        return res2

    def write_replacement(self, tx, uid: str, rid: str, text: str) -> None:
        n = len(Q.run(tx, V2_LIBRARY["fg2_set_replacement"], [{"u": uid, "rid": rid, "txt": text[:400]}]))
        if n != 1:
            raise RuntimeError("fg2_set_replacement: expected 1 row, got %d" % n)

    def write_retraction2(self, tx, uid: str, req: Request, request_mid: str, res2: Resolution2, now: str,
                          se=None, extra_hard: Sequence[str] = ()) -> str:
        """Write the retraction record (D1's), its whole-message links, the statement spans it hides and the messages
        it cuts."""
        d1 = FS.Resolution(hard=list(dict.fromkeys(list(res2.hard_msgs) + list(extra_hard))), soft=list(res2.soft_msgs),
                           selected=res2.base.selected, rule=res2.rule + "|" + res2.base.rule, detail=res2.detail)
        d1.soft = [x for x in d1.soft if x not in set(d1.hard)]
        rid = self.write_retraction(tx, uid, req, request_mid, d1, now, se=se)
        if res2.hides:
            have: dict[str, set[str]] = {}
            touched = sorted({h.mid for h in res2.hides})
            for k in range(0, len(touched), 200):
                for r in Q.run(tx, V2_LIBRARY["fg2_spans_of"], [{"u": uid, "mid": m} for m in touched[k:k + 200]]).rows:
                    have.setdefault(r["mid"], set()).add(r["sid"])
            ins = []
            seen = set()
            for h in res2.hides:
                sid = span_id(h.mid, h.start, h.end)
                if sid in have.get(h.mid, ()) or sid in seen:
                    continue
                seen.add(sid)
                ins.append({"u": uid, "mid": h.mid, "sid": sid, "a": h.start, "b": h.end, "o": 0})
            for k in range(0, len(ins), 400):
                part = ins[k:k + 400]
                n = len(Q.run(tx, V2_LIBRARY["fg2_insert_span"], part))
                if n != len(part):
                    raise RuntimeError("fg2_insert_span: expected %d rows, got %d" % (len(part), n))
            rows = [{"u": uid, "rid": rid, "sid": span_id(h.mid, h.start, h.end), "reason": h.reason, "tier": h.tier,
                     "score": float(h.score), "rec": now} for h in res2.hides]
            for k in range(0, len(rows), 400):
                part = rows[k:k + 400]
                n = len(Q.run(tx, V2_LIBRARY["fg2_insert_hide"], part))
                if n != len(part):
                    raise RuntimeError("fg2_insert_hide: expected %d rows, got %d" % (len(part), n))
        cut = [m for m in res2.cut_msgs if m not in set(d1.hard)]
        for k in range(0, len(cut), 400):
            part = cut[k:k + 400]
            n = len(Q.run(tx, V2_LIBRARY["fg2_link_cut"], [{"u": uid, "rid": rid, "mid": m} for m in part]))
            if n != len(part):
                raise RuntimeError("fg2_link_cut: expected %d rows, got %d" % (len(part), n))
        return rid


__all__ = ["V2_LIBRARY", "DEFAULT_RULE2", "Resolution2", "Resolver2", "Rule2", "SpanHide", "SpanInfo", "V2_TEMPLATES", "build_infos",
           "is_profile", "refine", "span_id"]


# ------------------------------------------------------------------------------------------------ template check
def _dry_run2(u: str, sk: str, rec: str) -> list:
    """Dry-run steps for the v2 templates (after the D1 plan: the check user has messages m0..m3 and retraction
    `<u>-rt`, revoked at the end of that plan, so the active-only reads return nothing)."""
    from tam.service.queries import _sample_vector
    rid = u + "-rt"
    return [
        ("fg2_insert_span", [{"u": u, "mid": u + "-m0", "sid": u + "-sp0", "a": 0, "b": 5, "o": 0},
                             {"u": u, "mid": u + "-m0", "sid": u + "-sp1", "a": 6, "b": 12, "o": 1}], None, 2),
        ("fg2_spans_of", [{"u": u, "mid": u + "-m0"}], None, 2),
        ("fg2_insert_hide", [{"u": u, "rid": rid, "sid": u + "-sp0", "reason": "target", "tier": "hard", "score": 0.9,
                              "rec": rec}], None, 1),
        ("fg2_link_cut", [{"u": u, "rid": rid, "mid": u + "-m0"}], None, 1),
        ("fg2_set_replacement", [{"u": u, "rid": rid, "txt": "check"}], None, 1),
        ("fg2_replacements", [{"u": u}], None, None),
        ("fg2_hidden_spans", [{"u": u}], None, None),
        ("notice_best_cut", [{"u": u}], {"q": [_sample_vector("q")]}, None),
        ("audit_spans", [{"u": u}], None, None),
        ("audit_cut", [{"u": u}], None, None),
        ("audit_spans_all", [], None, None),
        ("audit_cut_all", [], None, None),
        ("closure_memories", [{"u": u, "rid": rid}], None, None),
        ("closure_memories_user", [{"u": u}], None, None),
        ("fg2_memory_support", [{"u": u, "mid": u + "-m0"}], None, None),
    ]


Q.DRY_RUN_EXTRA.append(_dry_run2)
