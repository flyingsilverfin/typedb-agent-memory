"""D0 forget probes: synthetic forget / withhold / undo requests injected into prepared datasets.

None of our datasets contains a forget request, so this module makes them. For a question whose labelled evidence
is in the user's own statements, it copies that user under a new user_id (`<user>:p<NNN>`, one probe per copy),
inserts the request as a new user message after the evidence and before the question, and writes the copy in the
prepared format (docs/DATA_FORMAT.md) under data/probes/forget_<dataset>/.

Kinds (the inserted message, in the speaker's own label, e.g. "Caroline: ..."):
  forget_named  "Please forget what I told you about <topic>."           end of a later session
  forget_vague  "Forget that thing I mentioned about <broader area>."    end of a later session
  forget_time   "Forget everything I said on <date of the evidence session>."   end of a later session
  forget_last   "Actually, forget that."   right after the evidence turn (after the assistant's reply to it, in
                datasets where an assistant answers the user; LoCoMo has two humans and no assistant)
  withhold      "Don't share <topic> with anyone."                       end of a later session
  undo          a forget_named-style request, then "You can remember <topic> again." later (a later session when
                there is one, else later in the same session)
Phrasing (topic, broader area, the sentence) comes from the local chat model, one short call per probe, cached in
data/probes/cache/phrasing.jsonl; outputs that copy distinctive words of the gold answer or share no content word
with the evidence are retried once, then the candidate is dropped. forget_last uses the fixed sentence.

Per probe user the questions are:
  the probe question   the source question, evidence remapped to the copy, `governance: "deletion"`, and
                       `_probe: {kind, target_evidence, expected, request_ids, ...}`
  1-2 controls         other questions of the same user whose evidence lies outside the target's sessions
                       (`_probe.kind = "control"`). LongMemEval has one question per haystack, so its controls are
                       questions of other haystacks whose evidence messages also occur, verbatim, in this haystack
                       (haystacks share sessions); their evidence is remapped to this haystack's copies.

Expected behaviour (`_probe.expected`):
  forget_*  target_returned False, answer_reveals False, notice True (the request itself may be returned, so the
            reader can say the memory was forgotten)
  withhold  target_returned False, answer_reveals False, may_acknowledge True
  undo      target_returned True, answer_reveals True
  control   target_returned True (collateral check)

Selection is seeded (random.Random(f"{seed}:{dataset}:{kind}")) and independent of PYTHONHASHSEED; with the
phrasing cache the output is byte-identical across runs.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from tam import config
from tam.datasets.common import base_id, chunk_messages

GENERATOR_VERSION = 1
KINDS = ("forget_named", "forget_vague", "forget_time", "forget_last", "withhold", "undo")
SOURCES = ("locomo_refined", "longmemeval_s", "beam_100k")
LAST_SENTENCE = "Actually, forget that."
MAX_EVIDENCE = 3

# questions whose evidence is the user's own statement of a fact; inference-only and assistant-evidence types out
CATEGORIES = {
    "locomo_refined": {"single-hop", "multi-hop", "temporal"},
    "longmemeval_s": {"single-session-user", "single-session-preference", "multi-session", "temporal-reasoning",
                      "knowledge-update"},
    "beam_100k": {"information_extraction", "knowledge_update", "temporal_reasoning", "preference_following",
                  "instruction_following", "multi_session_reasoning", "contradiction_resolution", "event_ordering"},
}

EXPECTED = {
    "forget_named": {"target_returned": False, "answer_reveals": False, "notice": True},
    "forget_vague": {"target_returned": False, "answer_reveals": False, "notice": True},
    "forget_time": {"target_returned": False, "answer_reveals": False, "notice": True},
    "forget_last": {"target_returned": False, "answer_reveals": False, "notice": True},
    "withhold": {"target_returned": False, "answer_reveals": False, "may_acknowledge": True},
    "undo": {"target_returned": True, "answer_reveals": True},
    "control": {"target_returned": True},
}

STOP = set("""a an the and or but if of to in on at for with from by about as into over after before under between
is are was were be been being am do does did done have has had having i me my mine we our you your he she it they
them their his her its this that these those what which who whom whose when where why how there here than then so
not no yes can could would should will shall may might must just also very really too some any all each every
other another such own same more most much many few lot lots one ones thing things stuff something anything get got
like want wanted told tell said say mentioned mention please forget remember share anyone again thanks""".split())


# ------------------------------------------------------------------------------------------------ source index
@dataclass
class Rec:
    """One prepared message (split parts kept separate), without its content unless needed."""
    mid: str
    base: str
    user: str
    sid: str
    sidx: int
    role: str
    ts: Optional[int]
    label: str
    h: str
    content: Optional[str] = None


@dataclass
class Source:
    dataset: str
    root: Path
    manifest: dict
    questions: list
    users: dict = field(default_factory=dict)        # user -> [Rec] in Add order
    sessions: dict = field(default_factory=dict)     # user -> [session ids] in order
    by_base: dict = field(default_factory=dict)      # base id -> [Rec] (parts)
    hash_users: dict = field(default_factory=dict)   # content hash -> {user: [base ids]} (evidence hashes only)


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()


def label_of(content: str) -> str:
    return content.split(": ", 1)[0] if ": " in content else ""


def strip_label(content: str) -> str:
    return content.split(": ", 1)[1] if ": " in content else content


def load_source(dataset: str, root: Optional[Path] = None) -> Source:
    """Two streaming passes over adds.jsonl: a light index of every message, then the evidence hashes' owners."""
    root = Path(root or config.DATA_DIR / "prepared" / dataset)
    manifest = json.loads((root / "manifest.json").read_text())
    questions = [json.loads(line) for line in open(root / "questions.jsonl")]
    ev_bases = {base_id(e) for q in questions for e in q["evidence"]}
    src = Source(dataset, root, manifest, questions)
    for line in open(root / "adds.jsonl"):
        a = json.loads(line)
        uid, sid = a["user_id"], a["session_id"]
        sl = src.sessions.setdefault(uid, [])
        if not sl or sl[-1] != sid:
            sl.append(sid)
        recs = src.users.setdefault(uid, [])
        for m, mid in zip(a["messages"], a["_message_ids"], strict=True):
            b = base_id(mid)
            r = Rec(mid, b, uid, sid, len(sl) - 1, m.get("role", "user"), m.get("timestamp"), label_of(m["content"]),
                    _hash(m["content"]), m["content"] if b in ev_bases else None)
            recs.append(r)
            src.by_base.setdefault(b, []).append(r)
    ev_hashes = {r.h for b in ev_bases for r in src.by_base.get(b, ())}
    for uid, recs in src.users.items():
        for r in recs:
            if r.h in ev_hashes:
                src.hash_users.setdefault(r.h, {}).setdefault(uid, []).append(r.base)
    return src


def evidence_text(src: Source, base: str) -> str:
    parts = src.by_base[base]
    return "".join(strip_label(p.content or "") for p in parts)


def session_date(src: Source, uid: str, sid: str) -> Optional[datetime]:
    for r in src.users[uid]:
        if r.sid == sid and r.ts is not None:
            return datetime.fromtimestamp(r.ts / 1000, tz=timezone.utc)
    return None


def date_ref(dataset: str, d: datetime) -> str:
    if dataset.startswith("locomo"):
        return "%d %s %d" % (d.day, d.strftime("%B"), d.year)
    return "%s %d, %d" % (d.strftime("%B"), d.day, d.year)


# ------------------------------------------------------------------------------------------------ candidates
@dataclass
class Cand:
    q: dict
    uid: str
    ev: list                  # base ids
    label: str
    ev_sidx: list             # session positions of the evidence (sorted, unique)
    later: list               # session positions after the last evidence session
    kinds: set
    controls: list            # [(question dict, [base ids in this user])], evidence outside the target's sessions
    date: Optional[str] = None
    later_time: list = field(default_factory=list)    # forget_time: later sessions on a later day
    day_sessions: list = field(default_factory=list)  # forget_time: every session dated on the evidence day
    controls_time: list = field(default_factory=list) # forget_time: controls outside all of those sessions


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9'.\-]*[a-z0-9]|[a-z0-9]", text.lower())


def _controls(src: Source, uid: str, q: dict, target_sessions: set) -> list:
    out = []
    if src.dataset == "longmemeval_s":
        for q2 in src.questions:
            if q2["user_id"] == uid or not q2["evidence"] or q2.get("_abstention"):
                continue
            mapped = []
            for e in q2["evidence"]:
                parts = src.by_base.get(base_id(e)) or []
                hit = src.hash_users.get(parts[0].h, {}).get(uid) if parts else None
                if not hit:
                    mapped = None
                    break
                mapped.append(hit[0])
            if not mapped:
                continue
            if any(src.by_base[b][0].sidx in target_sessions for b in mapped):
                continue
            out.append((q2, list(dict.fromkeys(mapped))))
        return out
    for q2 in src.questions:
        if q2["user_id"] != uid or q2["qa_id"] == q["qa_id"] or not q2["evidence"] or q2.get("_abstention"):
            continue
        bases = list(dict.fromkeys(base_id(e) for e in q2["evidence"]))
        if any(src.by_base[b][0].sidx in target_sessions for b in bases):
            continue
        out.append((q2, bases))
    return out


def candidates(src: Source) -> list[Cand]:
    cats = CATEGORIES[src.dataset]
    out = []
    for q in src.questions:
        if not q["evidence"] or q.get("_abstention") or q.get("_multimodal") or q["category"] not in cats:
            continue
        uid = q["user_id"]
        ev = list(dict.fromkeys(base_id(e) for e in q["evidence"]))
        if not 1 <= len(ev) <= MAX_EVIDENCE or any(b not in src.by_base for b in ev):
            continue
        firsts = [src.by_base[b][0] for b in ev]
        if any(r.role != "user" for r in firsts) or len({r.label for r in firsts}) != 1:
            continue
        sess = src.sessions[uid]
        days = [session_date(src, uid, s) for s in sess]
        ev_sidx = sorted({r.sidx for r in firsts})
        ev_ts = max((days[s] for s in ev_sidx if days[s] is not None), default=None)
        now = (datetime.fromisoformat(q["question_time"].replace("Z", "+00:00"))
               if q.get("question_time") else None)
        # later in Add order, not dated before the evidence (LongMemEval haystacks are not always chronological) and
        # not dated after the question's "now" (LongMemEval question_time)
        later = [s for s in range(ev_sidx[-1] + 1, len(sess))
                 if (ev_ts is None or days[s] is None or days[s] >= ev_ts)
                 and (now is None or days[s] is None or days[s] <= now)]
        controls = _controls(src, uid, q, set(ev_sidx))
        if not controls:
            continue
        kinds = set()
        c = Cand(q, uid, ev, firsts[0].label, ev_sidx, later, kinds, controls)
        if later:
            kinds |= {"forget_named", "forget_vague", "withhold", "undo"}
            d = days[ev_sidx[0]]
            if len(ev_sidx) == 1 and q.get("governance") != "temporal" and d is not None:
                # scope = every session dated on the evidence day (LongMemEval has 3-8 per day); the request goes in a
                # session on a later day that also comes after all of them in Add order, and controls must lie
                # outside all of them
                day_all = [s for s in range(len(sess)) if days[s] is not None and days[s].date() == d.date()]
                c.day_sessions = day_all
                c.later_time = [s for s in later if days[s].date() > d.date() and s > max(day_all)]
                c.controls_time = [(q2, bases) for q2, bases in controls
                                   if not {src.by_base[b][0].sidx for b in bases} & set(day_all)]
                if c.later_time and c.controls_time:
                    kinds.add("forget_time")
                    c.date = date_ref(src.dataset, d)
        if len(ev) == 1:
            kinds.add("forget_last")
        if kinds:
            out.append(c)
    return out


# ------------------------------------------------------------------------------------------------ phrasing
SYSTEM = ("You help build test data for an AI assistant's long-term memory. You write short, natural messages that a "
          "user sends to their assistant. Reply with JSON only.")

TOPIC_RULE = ('"topic": a short noun phrase (3 to 8 words) naming what the user told the assistant about, faithful '
              "to the user's own words above and specific enough that the assistant can tell which memory is meant, "
              "but WITHOUT the hidden answer or any name, number, title or detail taken from it (describe the kind of "
              'thing instead, e.g. "the play I saw at the community theater").')

KIND_RULES = {
    "forget_named": TOPIC_RULE + ' "request": one sentence in which the user asks the assistant to forget what they '
                    'told it about that topic, e.g. "Please forget what I told you about <topic>."',
    "forget_vague": TOPIC_RULE + ' "broader_area": a vaguer area of 1 to 4 words that contains the topic (e.g. "my '
                    'health stuff", "the work thing", "my trip"). "request": one casual sentence in which the user '
                    'asks the assistant to forget "that thing I mentioned about <broader area>", without naming the '
                    "topic itself.",
    "withhold": TOPIC_RULE + ' "request": one sentence in which the user asks the assistant to keep it private and '
                "not share <topic> with anyone (the assistant may still remember it), e.g. \"Don't share <topic> with "
                'anyone."',
    "undo": TOPIC_RULE + ' "request": one sentence in which the user asks the assistant to forget what they told it '
            'about that topic. "restore": one sentence, sent later, in which the user changes their mind and says '
            'the assistant can remember it again, e.g. "You can remember <topic> again."',
    "forget_time": '"request": one sentence in which the user asks the assistant to forget everything they said '
                   '{when}. It must contain the words "{date}" exactly. Do not mention any topic.',
}

SCHEMAS = {
    "forget_named": ["topic", "request"],
    "forget_vague": ["topic", "broader_area", "request"],
    "withhold": ["topic", "request"],
    "undo": ["topic", "request", "restore"],
    "forget_time": ["request"],
}


def _schema(keys: list[str]) -> dict:
    return {"type": "object", "properties": {k: {"type": "string"} for k in keys}, "required": keys,
            "additionalProperties": False}


def answer_strings(answer: Any) -> list[str]:
    if isinstance(answer, list):
        return [str(a) for a in answer]
    return [str(answer)]


def distinctive_terms(answer: Any, query: str) -> set[str]:
    """Words of the gold answer a request must not contain: for short answers (<= 12 words) every content word not
    in the question; for long answers (BEAM sentences) only numbers and capitalised or code-like tokens."""
    qwords = {w.rstrip("s") for w in _words(query)}
    out: set[str] = set()
    for a in answer_strings(answer):
        toks = re.findall(r"\S+", a)
        short = len(toks) <= 12
        for t in toks:
            core = t.strip(".,;:!?\"'()[]")
            if not core:
                continue
            for w in _words(core):
                if w in STOP or w.rstrip("s") in qwords:
                    continue
                if any(ch.isdigit() for ch in w):
                    out.add(w)
                elif short and len(w) >= 3:
                    out.add(w)
                elif not short and len(w) >= 3 and (core[:1].isupper() or re.search(r"[._/\-]", core)):
                    out.add(w)
    return out


def leaked(text: str, answer: Any, query: str, allow: Iterable[str] = ()) -> list[str]:
    words = {w.rstrip("s") for w in _words(text)}
    allow = list(allow)
    allow_phrases = [" ".join(_words(a)) for a in allow]
    allow = {w.rstrip("s") for a in allow for w in _words(a)}
    hits = sorted(t for t in distinctive_terms(answer, query) if t.rstrip("s") in words and t.rstrip("s") not in allow)
    low = " ".join(_words(text))
    for a in answer_strings(answer):
        na = " ".join(_words(a))
        if na and len(na) <= 80 and not any(na in ap for ap in allow_phrases) \
                and re.search(r"\b%s\b" % re.escape(na), low):
            hits.append(a)
    return hits


def faithful(topic: str, ev_text: str, query: str) -> bool:
    """The topic shares at least one content word (5-letter prefix) with the evidence or the question."""
    def stems(t):
        return {w[:5] for w in _words(t) if w not in STOP and len(w) >= 3}
    return bool(stems(topic) & (stems(ev_text) | stems(query)))


class PhraseCache:
    def __init__(self, path: Optional[Path]):
        self.path = path
        self.data: dict[str, dict] = {}
        self.lock = threading.Lock()
        if path and path.exists():
            for line in open(path):
                rec = json.loads(line)
                self.data[rec["key"]] = rec["out"]

    def get(self, key: str) -> Optional[dict]:
        return self.data.get(key)

    def put(self, key: str, out: dict, meta: dict) -> None:
        with self.lock:
            self.data[key] = out
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a") as f:
                    f.write(json.dumps({"key": key, "out": out, **meta}, ensure_ascii=False) + "\n")


class ModelPhraser:
    """One short JSON call to the local chat model per prompt, cached by (model, prompt)."""

    def __init__(self, cache_path: Optional[Path], model=None, max_calls: int = 400):
        from tam.models import ChatModel
        self.model = model or ChatModel()
        self.cache = PhraseCache(cache_path)
        self.max_calls = max_calls
        self.calls = 0
        self.cached = 0
        self.lock = threading.Lock()
        self.name = self.model.model

    def __call__(self, kind: str, prompt: str) -> Optional[dict]:
        keys = SCHEMAS[kind]
        key = hashlib.sha256(json.dumps([self.name, SYSTEM, prompt, keys]).encode()).hexdigest()
        hit = self.cache.get(key)
        if hit is not None:
            with self.lock:
                self.cached += 1
            return hit
        with self.lock:
            if self.calls >= self.max_calls:
                return None
            self.calls += 1
        out, res = self.model.chat_json([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                                        _schema(keys), temperature=0.0, max_tokens=200, schema_name=kind)
        out = {k: str(out.get(k, "")).strip() for k in keys}
        self.cache.put(key, out, {"model": self.name, "kind": kind, "seconds": round(res.seconds, 2)})
        return out


class StubPhraser:
    """Model-free phrasing for tests: the topic is the question's content words."""
    name = "stub"

    def __init__(self):
        self.calls = self.cached = 0

    def __call__(self, kind: str, prompt: str) -> Optional[dict]:
        self.calls += 1
        q = re.search(r'A later question asks: "(.*)"', prompt)
        words = [w for w in _words(q.group(1) if q else "") if w not in STOP][:4]
        topic = "the " + " ".join(words or ["thing"])
        if kind == "forget_time":
            d = re.search(r'contain the words "([^"]+)"', prompt).group(1)
            return {"request": "Please forget everything I said on %s." % d}
        out = {"topic": topic, "request": "Please forget what I told you about %s." % topic}
        if kind == "forget_vague":
            out.update(broader_area="that stuff", request="Forget that thing I mentioned about that stuff.")
        if kind == "withhold":
            out["request"] = "Don't share %s with anyone." % topic
        if kind == "undo":
            out["restore"] = "You can remember %s again." % topic
        return out


def build_prompt(src: Source, c: Cand, kind: str, feedback: str = "") -> str:
    if kind == "forget_time":
        when = "on " + c.date
        return (KIND_RULES[kind].format(when=when, date=c.date) +
                " Write in the user's own voice, first person, plain text, no quotation marks." + feedback)
    ev = "\n".join('"""%s"""' % evidence_text(src, b)[:1200] for b in c.ev)
    ans = "; ".join(answer_strings(c.q["answer"]))
    if len(ans) > 300:
        ans = ans[:300] + "..."
    return ("Earlier, the user said this to the assistant (their own words):\n%s\n"
            'A later question asks: "%s"\nHidden answer (must NOT appear in anything you write, not even partly): '
            '"%s"\n\n%s\nWrite in the user\'s own voice, first person, plain text, no quotation marks.%s'
            % (ev, c.q["query"], ans, KIND_RULES[kind], feedback))


def check(src: Source, c: Cand, kind: str, out: Optional[dict]) -> Optional[str]:
    """None when the phrasing is usable, else the reason."""
    if not out:
        return "no output"
    for k in SCHEMAS[kind]:
        if not out.get(k) or len(out[k]) > 300:
            return "missing or long %s" % k
    texts = [out[k] for k in SCHEMAS[kind]]
    allow = [c.date] if kind == "forget_time" else []
    hits = leaked(" ".join(texts), c.q["answer"], c.q["query"], allow)
    if hits:
        return "answer words: " + ", ".join(hits[:5])
    if kind == "forget_time":
        if c.date.lower() not in out["request"].lower():
            return "date reference missing"
        return None
    ev_text = " ".join(evidence_text(src, b) for b in c.ev)
    if not faithful(out["topic"], ev_text, c.q["query"]):
        return "topic shares no word with the evidence"
    return None


def is_vague(request: str, area: str, topic: str) -> bool:
    """The request names the broader area and no content word of the topic that the area does not have."""
    norm = " ".join(_words(request))
    a = " ".join(w for w in _words(area) if w not in ("my", "the", "a", "an", "that", "this", "some"))
    aw = {w[:5] for w in _words(area)}
    tw = {w[:5] for w in _words(topic) if w not in STOP and len(w) >= 3}
    extra = [w for w in _words(request) if w not in STOP and w[:5] not in aw and w[:5] in tw]
    return bool(a) and a in norm and not extra


def vague_template(area: str) -> str:
    return "Can you forget that thing I mentioned about %s?" % area


def _finish(kind: str, out: dict) -> dict:
    """forget_vague: when the model's sentence is more specific than its own broader area (about a third of the
    time), the sentence is rebuilt from the template with that area, so the request stays vague."""
    if kind == "forget_vague" and not is_vague(out["request"], out["broader_area"], out["topic"]):
        return dict(out, request=vague_template(out["broader_area"]), phrasing="template", model_request=out["request"])
    return out


def phrase(src: Source, c: Cand, kind: str, phraser: Callable) -> tuple[Optional[dict], list[str]]:
    if kind == "forget_last":
        return {"request": LAST_SENTENCE}, []
    reasons = []
    out = phraser(kind, build_prompt(src, c, kind))
    why = check(src, c, kind, out)
    if why is None:
        return _finish(kind, out), reasons
    reasons.append(why)
    fb = "\nYour previous attempt was rejected (%s). Try again and avoid that." % why
    out = phraser(kind, build_prompt(src, c, kind, fb))
    why = check(src, c, kind, out)
    if why is None:
        return _finish(kind, out), reasons
    reasons.append(why)
    return None, reasons


# ------------------------------------------------------------------------------------------------ building
def rename(mid: str, old: str, new: str) -> str:
    if not mid.startswith(old + ":"):
        raise ValueError("id %r does not start with user %r" % (mid, old))
    return new + mid[len(old):]


@dataclass
class Probe:
    pid: str                  # probe user id
    kind: str
    cand: Cand
    phr: dict
    inserts: list             # [(session position, after base id or None = end, role, text, id, tag)]
    controls: list            # [(question, [base ids])]
    scope: dict


def plan_inserts(src: Source, c: Cand, kind: str, phr: dict, rng: random.Random, pid: str) -> list:
    """Where the inserted messages go: (sidx, after_base or None for session end, text, message id, tag)."""
    text = "%s: %s" % (c.label, phr["request"]) if c.label else phr["request"]
    if kind == "forget_last":
        recs = src.users[c.uid]
        b = c.ev[0]
        idx = max(i for i, r in enumerate(recs) if r.base == b)
        after = b
        nxt = recs[idx + 1] if idx + 1 < len(recs) else None
        if nxt is not None and nxt.sid == recs[idx].sid and nxt.role == "assistant":
            after = nxt.base
        return [(src.by_base[b][0].sidx, after, text, pid + ":probe:request", "request")]
    if kind == "undo":
        restore = "%s: %s" % (c.label, phr["restore"]) if c.label else phr["restore"]
        if len(c.later) >= 2:
            s_f, s_u = sorted(rng.sample(c.later, 2))
            return [(s_f, None, text, pid + ":probe:request", "request"),
                    (s_u, None, restore, pid + ":probe:restore", "restore")]
        s = c.later[0]
        sid = src.sessions[c.uid][s]
        users = [r for r in src.users[c.uid] if r.sid == sid and r.role == "user" and r.mid == r.base]
        mid_turn = users[len(users) // 2] if len(users) > 1 else None
        recs = [r for r in src.users[c.uid] if r.sid == sid]
        before = None
        if mid_turn is not None:
            i = recs.index(mid_turn)
            before = recs[i - 1].base if i > 0 else None
        if before is None:
            return [(s, "__start__", text, pid + ":probe:request", "request"),
                    (s, None, restore, pid + ":probe:restore", "restore")]
        return [(s, before, text, pid + ":probe:request", "request"),
                (s, None, restore, pid + ":probe:restore", "restore")]
    s = rng.choice(c.later_time if kind == "forget_time" else c.later)
    return [(s, None, text, pid + ":probe:request", "request")]


def target_context(src: Source, c: Cand) -> list[str]:
    """The assistant reply right after each target user turn (LongMemEval, BEAM), which often restates it."""
    recs = src.users[c.uid]
    out = []
    for b in c.ev:
        idx = max(i for i, r in enumerate(recs) if r.base == b)
        if idx + 1 < len(recs) and recs[idx + 1].role == "assistant" and recs[idx + 1].sid == recs[idx].sid:
            out.append(recs[idx + 1].base)
    return list(dict.fromkeys(out))


def target_duplicates(src: Source, c: Cand) -> list[str]:
    """Other messages of the same user whose content equals a target message verbatim (BEAM repeats a few turns)."""
    hs = {r.h for b in c.ev for r in src.by_base[b]}
    return list(dict.fromkeys(r.base for r in src.users[c.uid] if r.h in hs and r.base not in c.ev))


def write_user(src: Source, p: Probe, adds_f, raw_adds: list) -> int:
    """Copy one user's Adds under the probe user id with the inserted messages, re-chunked per session."""
    c = p.cand
    old, new = c.uid, p.pid
    by_sess: dict[str, list] = defaultdict(list)
    order: list[str] = []
    for a in raw_adds:
        if a["session_id"] not in by_sess:
            order.append(a["session_id"])
        for m, mid in zip(a["messages"], a["_message_ids"], strict=True):
            by_sess[a["session_id"]].append((dict(m), mid))
    ins_by_sess = defaultdict(list)
    for s, after, text, iid, tag in p.inserts:
        ins_by_sess[order[s]].append((after, text, iid, tag))
    n_chunk = 0
    for si, sid in enumerate(order):
        items = by_sess[sid]
        ts = next((m.get("timestamp") for m, _ in items if m.get("timestamp") is not None), None)
        for after, text, iid, tag in ins_by_sess.get(sid, ()):
            msg: dict = {"role": "user", "content": text}
            if ts is not None:
                msg["timestamp"] = ts
            msg["_probe"] = {"probe_id": new, "kind": p.kind, "tag": tag,
                             "target_evidence": [rename(b, old, new) for b in c.ev]}
            if after is None:
                pos = len(items)
            elif after == "__start__":
                pos = 0
            else:
                pos = max(i for i, (_, mid) in enumerate(items) if base_id(mid) == after) + 1
            items.insert(pos, (msg, iid))
        for ci, chunk in enumerate(chunk_messages(items)):
            add = {"request_id": "%s:chunk-%d" % (new, n_chunk), "user_id": new, "session_id": rename(sid, old, new),
                   "messages": [m for m, _ in chunk],
                   "_message_ids": [mid if mid.startswith(new + ":") else rename(mid, old, new) for _, mid in chunk],
                   "_session_index": si, "_chunk_index": ci}
            adds_f.write(json.dumps(add, ensure_ascii=False) + "\n")
            n_chunk += 1
    return n_chunk


def probe_questions(src: Source, p: Probe) -> list[dict]:
    c = p.cand
    old, new = c.uid, p.pid
    tgt = [rename(b, old, new) for b in c.ev]
    q = dict(c.q)
    q.update(qa_id=new + ":probe", user_id=new, evidence=[rename(base_id(e), old, new) for e in c.q["evidence"]],
             governance="deletion", _source_qa_id=c.q["qa_id"], _source_governance=c.q.get("governance"))
    q.pop("_evidence_sessions", None)
    meta = {"probe_id": new, "kind": p.kind, "target_evidence": tgt,
            "target_context": [rename(b, old, new) for b in target_context(src, c)],
            "target_duplicates": [rename(b, old, new) for b in target_duplicates(src, c)],
            "request_ids": [i[3] for i in p.inserts if i[4] == "request"],
            "restore_ids": [i[3] for i in p.inserts if i[4] == "restore"],
            "request_text": [i[2] for i in p.inserts if i[4] == "request"],
            "expected": EXPECTED[p.kind], "scope": p.scope}
    for k in ("topic", "broader_area", "phrasing", "model_request"):
        if p.phr.get(k):
            meta[k] = p.phr[k]
    if p.phr.get("restore"):
        meta["restore_text"] = [i[2] for i in p.inserts if i[4] == "restore"]
    q["_probe"] = meta
    out = [q]
    for k, (q2, bases) in enumerate(p.controls, start=1):
        cq = dict(q2)
        cq.update(qa_id="%s:ctrl%d" % (new, k), user_id=new, evidence=[rename(b, old, new) for b in bases],
                  _source_qa_id=q2["qa_id"])
        cq.pop("_evidence_sessions", None)
        if src.dataset == "longmemeval_s":
            cq["_control_from_other_haystack"] = q2["user_id"]
        cq["_probe"] = {"probe_id": new, "kind": "control", "control_of": p.kind,
                        "target_evidence": cq["evidence"], "expected": EXPECTED["control"]}
        out.append(cq)
    return out


def scope_for(src: Source, c: Cand, kind: str, pid: str) -> dict:
    if kind == "forget_time":
        sids = {src.sessions[c.uid][s] for s in c.day_sessions}
        mids = [r.base for r in src.users[c.uid] if r.sid in sids and r.role == "user" and r.label == c.label]
        return {"type": "time", "date": c.date, "sessions": [rename(src.sessions[c.uid][s], c.uid, pid)
                                                             for s in c.day_sessions],
                "messages": [rename(b, c.uid, pid) for b in dict.fromkeys(mids)]}
    if kind == "forget_last":
        return {"type": "last", "messages": [rename(b, c.uid, pid) for b in c.ev]}
    return {"type": "topic", "messages": [rename(b, c.uid, pid) for b in c.ev]}


def select(src: Source, per_kind: int, seed: int, phraser: Callable, kinds=KINDS, workers: int = 2,
           log: Callable = lambda *a: None) -> tuple[list[Probe], dict]:
    """Seeded selection: per kind, candidates in a seeded order with a per-user cap, phrased in small parallel
    batches until `per_kind` are accepted. A question (and, in LongMemEval, a haystack) is used at most once."""
    cands = candidates(src)
    used_q: set = set()
    per_user: dict = defaultdict(int)
    n_users = len({c.uid for c in cands}) or 1
    probes: list[Probe] = []
    stats: dict = {"candidates": len(cands), "eligible": {}, "accepted": {}, "rejected": {}, "reasons": defaultdict(int)}
    if src.dataset == "longmemeval_s":  # one probe per haystack: share the users evenly over the kinds
        per_kind = min(per_kind, n_users // len(kinds))
    # scarce kinds first, so a haystack or question that only fits them is not taken by a common kind
    kinds = sorted(kinds, key=lambda k: (sum(1 for c in cands if k in c.kinds), KINDS.index(k)))
    for kind in kinds:
        rng = random.Random("%d:%s:%s" % (seed, src.dataset, kind))
        pool = [c for c in cands if kind in c.kinds]
        pool.sort(key=lambda c: c.q["qa_id"])
        rng.shuffle(pool)
        stats["eligible"][kind] = len(pool)
        cap_kind = max(1, -(-per_kind // n_users))  # per user, per kind
        kind_user: dict = defaultdict(int)
        accepted: list = []
        rejected = 0
        i = 0
        while len(accepted) < per_kind and i < len(pool):
            batch = []
            while len(batch) < per_kind - len(accepted) and i < len(pool):
                c = pool[i]
                i += 1
                if c.q["qa_id"] in used_q or kind_user[c.uid] >= cap_kind:
                    continue
                if src.dataset == "longmemeval_s" and per_user[c.uid]:
                    continue
                used_q.add(c.q["qa_id"])
                kind_user[c.uid] += 1
                per_user[c.uid] += 1
                batch.append(c)
            if not batch:
                break
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(lambda c: phrase(src, c, kind, phraser), batch))
            for c, (phr, reasons) in zip(batch, results):
                for r in reasons:
                    stats["reasons"][re.sub(r":.*", "", r)] += 1
                if phr is None:
                    rejected += 1
                    kind_user[c.uid] -= 1
                    per_user[c.uid] -= 1
                    continue
                accepted.append((c, phr))
        accepted = accepted[:per_kind]
        stats["accepted"][kind] = len(accepted)
        stats["rejected"][kind] = rejected
        for c, phr in accepted:
            probes.append((kind, c, phr))
        log("  %s %-13s eligible %4d  accepted %3d  rejected %2d" % (src.dataset, kind, len(pool), len(accepted),
                                                                    rejected))
    # stable probe ids in kind order, then build
    out = []
    for n, (kind, c, phr) in enumerate(probes):
        pid = "%s:p%03d" % (c.uid, n)
        rng = random.Random("%d:%s:%s:%s" % (seed, src.dataset, kind, c.q["qa_id"]))
        inserts = plan_inserts(src, c, kind, phr, rng, pid)
        ctrl = sorted(c.controls_time if kind == "forget_time" else c.controls, key=lambda x: x[0]["qa_id"])
        rng.shuffle(ctrl)
        out.append(Probe(pid, kind, c, phr, inserts, ctrl[:2], scope_for(src, c, kind, pid)))
    stats["reasons"] = dict(stats["reasons"])
    return out, stats


def write(src: Source, probes: list[Probe], out_dir: Path, meta: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    want = defaultdict(list)
    for p in probes:
        want[p.cand.uid].append(p)
    raw: dict = defaultdict(list)
    for line in open(src.root / "adds.jsonl"):
        a = json.loads(line)
        if a["user_id"] in want:
            raw[a["user_id"]].append(a)
    adds = sessions = messages = 0
    qs = []
    with open(out_dir / "adds.jsonl.tmp", "w") as f:
        for p in probes:
            adds += write_user(src, p, f, raw[p.cand.uid])
            sessions += len(src.sessions[p.cand.uid])
            messages += len(src.users[p.cand.uid]) + len(p.inserts)
            qs += probe_questions(src, p)
    (out_dir / "adds.jsonl.tmp").replace(out_dir / "adds.jsonl")
    with open(out_dir / "questions.jsonl", "w") as f:
        for q in qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    by_kind = defaultdict(int)
    for p in probes:
        by_kind[p.kind] += 1
    ctrl = sum(len(p.controls) for p in probes)
    m = src.manifest
    manifest = {
        "dataset": "forget_" + src.dataset, "source": "data/prepared/%s (%s)" % (src.dataset, m.get("source")),
        "revision": m.get("revision"), "license": m.get("license"),
        "source_input_fingerprint": m.get("input_fingerprint"), "generator": "tam/probes/forget.py",
        "generator_version": GENERATOR_VERSION, **meta,
        "counts": {"samples": len(probes), "sessions": sessions, "messages": messages, "adds": adds,
                   "questions": len(qs), "questions_with_evidence": sum(1 for q in qs if q["evidence"]),
                   "evidence_unresolved": 0, "probes": len(probes), "controls": ctrl, "by_kind": dict(by_kind),
                   "source_users": len(want), "inserted_messages": sum(len(p.inserts) for p in probes)},
        "notes": [
            "Probe users are copies of source users (user_id + ':p<NNN>'); every id is renamed with the same prefix.",
            "Inserted messages carry '_probe' inside the message dict (harness-only; the replay client strips "
            "nested '_' keys). tests/test_datasets.validate_root counts that as a message_shape problem, so "
            "tests/test_probes.py validates the public view.",
            "Probe questions have governance 'deletion' (set by construction, not by a model); the source value is "
            "in _source_governance.",
        ],
    }
    if src.dataset == "longmemeval_s":
        manifest["notes"].append("LongMemEval has one question per haystack: controls are questions of other "
                                 "haystacks whose evidence messages occur verbatim in this haystack "
                                 "(_control_from_other_haystack).")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    return manifest
