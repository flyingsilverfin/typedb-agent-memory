"""BEAM (ICLR 2026) 100K and 1M splits as AML sends them.

Source: the GitHub repo at the commit AML's BEAM pipeline pins (UPSTREAM_COMMIT 3e12035), whose chat.json and
probing_questions.json are the same data as the Hugging Face ``Mohammadta/BEAM`` parquet AML's traffic
reflects; the persona name used as the user label comes from main_spec.txt (= ``user_profile.user_info`` on
HF). Every file is verified against its git blob id in the tree of that commit. One conversation is processed
at a time, so the 1M split streams.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import common
from .common import PreparedWriter, Question

LOADER_VERSION = 1
REPO = "mohammadtavakoli78/BEAM"
COMMIT = "3e12035532eb85768f1a7cd779832b650c4b2ef9"
TREE_URL = f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1"
RAW = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"
HF_DATASET = "Mohammadta/BEAM"
HF_REVISION = "3205395e897e7318c7b094ef4e6047b9b82dbb03"
LICENSE = ("MIT (GitHub repo LICENSE); the Hugging Face card for Mohammadta/BEAM says CC BY-SA 4.0. "
           "Both permit this use; attribution required.")

ABILITIES = (
    "abstention", "contradiction_resolution", "event_ordering", "information_extraction",
    "instruction_following", "knowledge_update", "multi_session_reasoning", "preference_following",
    "summarization", "temporal_reasoning",
)
GOVERNANCE = {"knowledge_update": "knowledge_update", "contradiction_resolution": "contradiction",
              "temporal_reasoning": "temporal", "event_ordering": "temporal"}
ANSWER_FIELDS = ("answer", "ideal_answer", "ideal_response", "ideal_summary", "expected_compliance")
ASSISTANT_LABEL = "Assistant"
_PERSONA = re.compile(r"Name:\s*([^\n•·]+)")

MARKER_MODES = ("keep", "strip")
DEFAULT_MARKERS = "keep"
# BEAM ends most user turns with a turn marker "->-> <batch>,<n>" (variants: "->-> 2,22, 24", "->-> 1,5)",
# "->-> 6,N/A", "->-> 7,Financial & Budget:Cooking Investment"). When it ends the message, the whole last-line
# remainder is the marker; in a handful of messages generation text follows it, and then only "->-> b,n" goes.
_MARKER_AT_END = re.compile(r"[ \t]*->->[ \t]*\d+[ \t]*,[^\n]*\Z")
_MARKER_INLINE = re.compile(r"[ \t]*->->[ \t]*\d+[ \t]*,[ \t]*\d*(?:[ \t]*,[ \t]*\d+)*\)?")


def strip_markers(text: str) -> str:
    """Remove BEAM's '->-> b,n' turn markers (``markers="strip"``). Text without a marker is returned unchanged."""
    if "->->" not in text:
        return text
    out = _MARKER_AT_END.sub("", text)
    def inline(m: re.Match) -> str:  # keep words apart when text follows the marker on the same line
        rest = m.string[m.end():m.end() + 1]
        return " " if rest and not rest.isspace() and m.start() > 0 and not m.string[m.start() - 1].isspace() else ""
    return _MARKER_INLINE.sub(inline, out)


NOTES = [
    "Source: GitHub chats/<split>/<id>/{chat.json, probing_questions/probing_questions.json, main_spec.txt} at "
    "the commit pinned by AML's data/beam/pipeline.py; each file checked against its git blob id. Checked once "
    "(2026-10-31) against the HF dataset Mohammadta/BEAM via datasets-server (revision 3205395): chat, persona "
    "name and probing questions identical for all 20 100K conversations and for 1M conversations 1, 5, 26, 34.",
    "One user per conversation; one source session per chat.json batch (= HF `chat` session).",
    "Content: '<persona name>: <text>' for user turns (name from main_spec.txt 'Name:'), 'Assistant: <text>' "
    "for assistant turns, as seen in Cycle-2 traffic.",
    "Timestamps: BEAM gives one time_anchor per batch ('March-15-2024', on the batch's first message); it is "
    "read as midnight UTC and put on every message of the batch. Dates are not repeated in the text.",
    "Message ids are <user>:b<batch>:m<BEAM message id>. Evidence: source_chat_ids (BEAM message ids, message "
    "level; lists, nested lists and dicts of lists are flattened). Abstention questions have none by design; a "
    "few summarization/preference items have none.",
    "answer = the item's answer / ideal_answer / ideal_response / ideal_summary / expected_compliance (first "
    "present); the rubric AML judges against is _rubric.",
    "Governance: knowledge_update -> knowledge_update, contradiction_resolution -> contradiction, "
    "temporal_reasoning and event_ordering -> temporal.",
]
MARKER_NOTES = {
    "keep": "Turn markers: 'keep' (default) - text verbatim, including BEAM's '->-> b,n' turn markers; whether AML "
            "strips them is unknown.",
    "strip": "Turn markers: 'strip' - BEAM's '->-> b,n' turn markers are removed from the text (see "
             "beam.strip_markers); everything else is verbatim.",
}


class Split:
    def __init__(self, name: str, split: str):
        self.NAME = name
        self.split = split  # "100K" or "1M"

    @staticmethod
    def _check_markers(markers: str) -> str:
        if markers not in MARKER_MODES:
            raise ValueError(f"markers must be one of {MARKER_MODES}, not {markers!r}")
        return markers

    def input_fingerprint(self, markers: str = DEFAULT_MARKERS) -> str:
        return common.fingerprint(self.NAME, LOADER_VERSION, COMMIT, self.split, self._check_markers(markers),
                                  code=[__file__])

    def _tree(self, raw_dir: Path, force: bool) -> dict[str, str]:
        tree = common.fetch_json(TREE_URL, raw_dir / f"git-tree-{COMMIT[:12]}.json", force=force)
        if tree.get("truncated"):
            raise ValueError("GitHub returned a truncated tree")
        prefix = f"chats/{self.split}/"
        return {e["path"]: e["sha"] for e in tree["tree"] if e["type"] == "blob" and e["path"].startswith(prefix)}

    def conversation_ids(self, blobs: dict[str, str]) -> list[str]:
        ids = {p.split("/")[2] for p in blobs if p.endswith("/chat.json")}
        return sorted(ids, key=int)

    def _fetch_conv(self, raw_dir: Path, blobs: dict[str, str], conv: str, force: bool,
                    pins: dict[str, str]) -> dict[str, Path]:
        out = {}
        for key, rel in (("chat", "chat.json"), ("questions", "probing_questions/probing_questions.json"),
                         ("spec", "main_spec.txt")):
            path = f"chats/{self.split}/{conv}/{rel}"
            out[key] = common.fetch(f"{RAW}/{path}", raw_dir / conv / Path(rel).name, git_sha=blobs[path],
                                    force=force)
            pins[path] = blobs[path]
        return out

    def prepare(self, raw_dir: Path, out_dir: Path, force: bool = False, markers: str = DEFAULT_MARKERS) -> dict:
        self._check_markers(markers)
        blobs = self._tree(raw_dir, force)
        pins: dict[str, str] = {}

        def conversations():  # fetched lazily, one conversation at a time
            for conv in self.conversation_ids(blobs):
                yield conv, self._fetch_conv(raw_dir, blobs, conv, force, pins)

        return self.build(conversations(), out_dir, markers=markers,
                          provenance=lambda: {"files": {"git_blobs": pins, "count": len(pins)}})

    def build(self, conversations, out_dir: Path, markers: str = DEFAULT_MARKERS, provenance=None) -> dict:
        """Write the prepared files from ``(conversation id, {"chat", "questions", "spec": Path})`` pairs, in
        order (no fetching; used by ``prepare`` and the tests). ``provenance`` is a dict, or a callable returning
        one after all conversations were read."""
        self._check_markers(markers)
        w = PreparedWriter(self.NAME, out_dir)
        no_anchor_batches = 0
        with_markers = stripped = 0
        no_evidence: Counter = Counter()
        reused: set[str] = set()
        ambiguous_questions = ambiguous_only = 0
        try:
            for conv, paths in conversations:
                m = _PERSONA.search(paths["spec"].read_text(encoding="utf-8"))
                if not m:
                    raise ValueError(f"{self.split}/{conv}: no persona name in main_spec.txt")
                persona = m.group(1).strip()
                user = f"{self.NAME}:conv-{conv}"
                w.begin_user(user)
                batches = json.loads(paths["chat"].read_text(encoding="utf-8"))
                locs: dict[int, list[str]] = defaultdict(list)  # BEAM message id -> our message ids
                for b_pos, batch in enumerate(batches):
                    turns = [msg for turn in batch["turns"] for msg in turn]
                    anchor = batch.get("time_anchor") or next(
                        (t["time_anchor"] for t in turns if t.get("time_anchor")), None)
                    ts = common.parse_beam_anchor(anchor) if anchor else None
                    no_anchor_batches += ts is None
                    session_id = f"{user}:b{batch['batch_number']}"
                    rendered, in_batch = [], set()
                    for t in turns:
                        bid = int(t["id"])
                        if bid in in_batch:
                            raise ValueError(f"{self.split}/{conv}: duplicate message id {bid} in one batch")
                        in_batch.add(bid)
                        if locs.get(bid):
                            reused.add(conv)
                        mid = f"{session_id}:m{bid}"
                        locs[bid].append(mid)
                        text = t["content"]
                        if "->->" in text:
                            with_markers += 1
                            if markers == "strip":
                                cleaned = strip_markers(text)
                                if cleaned.strip():
                                    stripped += cleaned != text
                                    text = cleaned
                        if not text.strip():
                            raise ValueError(f"{self.split}/{conv}: empty message {bid}")
                        label = persona if t["role"] == "user" else ASSISTANT_LABEL
                        rendered += common.render_message(t["role"], label, text, ts, mid)
                    w.add_session(session_id, b_pos, rendered, len(turns))
                probing = json.loads(paths["questions"].read_text(encoding="utf-8"))
                unknown = set(probing) - set(ABILITIES)
                if unknown:
                    raise ValueError(f"{self.split}/{conv}: unknown abilities {unknown}")
                del batches
                for ability in ABILITIES:
                    for idx, item in enumerate(probing.get(ability) or []):
                        refs = _flatten_ids(item.get("source_chat_ids"))
                        evidence, ambiguous = [], []
                        for r in refs:
                            cands = locs.get(r, [])
                            if len(cands) == 1:
                                evidence.append(cands[0])
                            elif cands:
                                ambiguous.append(list(cands))
                            else:
                                evidence.append(f"{user}:m{r}")  # no such message: counted as unresolved
                        no_evidence[ability] += not refs
                        answer = next((item[k] for k in ANSWER_FIELDS if item.get(k)), None)
                        extra = {"_source_id": f"chats/{self.split}/{conv}#{ability}[{idx}]",
                                 "_abstention": ability == "abstention", "_rubric": item.get("rubric") or [],
                                 "_difficulty": item.get("difficulty")}
                        if ambiguous:
                            extra["_evidence_ambiguous"] = ambiguous
                            ambiguous_questions += 1
                            ambiguous_only += not evidence
                        w.add_question(Question(
                            qa_id=f"{user}:{ability}:{idx}", query=item["question"], answer=answer,
                            category=ability, category_raw=ability, evidence=evidence,
                            governance=GOVERNANCE.get(ability), extra=extra,
                        ))
                w.end_user()
            notes = [MARKER_NOTES[markers]] + NOTES + [
                f"{with_markers} messages contain BEAM's '->->' turn marker"
                + (f"; markers removed from {stripped}." if markers == "strip" else " (kept verbatim)."),
                f"{no_anchor_batches} batches have no time_anchor; their messages carry no timestamp.",
                "Questions without evidence by ability: "
                + (", ".join(f"{a} {n}" for a, n in sorted(no_evidence.items()) if n) or "none") + ".",
            ]
            if reused:
                notes.append(
                    f"Conversations {', '.join(sorted(reused, key=lambda c: (len(c), c)))} restart BEAM's message ids "
                    "in a later batch, so a source_chat_id there can name two messages. Message ids therefore carry "
                    "the batch (b<batch>:m<id>). A reference with two candidates is not guessed: it is left out of "
                    "`evidence` and listed under _evidence_ambiguous (candidate groups). "
                    f"{w.c['evidence_ambiguous']} such references in {ambiguous_questions} questions; "
                    f"{ambiguous_only} of those questions have no unambiguous evidence left.")
            extra_manifest = provenance() if callable(provenance) else (provenance or {})
            return w.finish({
                "dataset": self.NAME, "source": f"https://github.com/{REPO}/tree/{COMMIT}/chats/{self.split}",
                "revision": COMMIT, "license": LICENSE, "prepared_at": common.now_iso(),
                "loader_version": LOADER_VERSION, "input_fingerprint": self.input_fingerprint(markers),
                "markers": markers,
                "hf_equivalent": {"dataset": HF_DATASET, "revision": HF_REVISION, "split": self.split},
                **extra_manifest,
                "notes": notes,
            })
        except BaseException:
            w.abort()
            raise


def _flatten_ids(value) -> list[int]:
    """source_chat_ids come as [ids], [ids and [ids]] or {name: [ids]}; return the ids in order, deduplicated."""
    out: list[int] = []

    def walk(v):
        if isinstance(v, bool) or v is None:
            return
        if isinstance(v, int):
            out.append(v)
        elif isinstance(v, str) and v.strip().isdigit():
            out.append(int(v))
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)

    walk(value)
    return list(dict.fromkeys(out))


BEAM_100K = Split("beam_100k", "100K")
BEAM_1M = Split("beam_1m", "1M")
