"""LoCoMo-Refined (mem-eval-suite/LoCoMo_refined v1.0.0) as AML sends it.

One user per conversation (10), one source session per LoCoMo session (272), every question of a conversation
searched under its user. Rendering decisions are listed in ``NOTES`` and docs/DATASETS.md.
"""
from __future__ import annotations

import re
from pathlib import Path

from . import common
from .common import PreparedWriter, Question

NAME = "locomo_refined"
LOADER_VERSION = 1
REPO = "mem-eval-suite/LoCoMo_refined"
COMMIT = "887091190789e8d6760e70b9edd696539923dc4f"
SOURCE = f"https://github.com/{REPO}/tree/{COMMIT}/data/public"
LICENSE = "CC BY-NC 4.0 (LICENSE.txt in the upstream repo; derived from snap-research/locomo, also CC BY-NC 4.0)"
RAW = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"
FILES = {  # published path -> sha256 (checked against the local copies used by the AML study)
    "data/public/conversations.jsonl": "abbe220013815b1761c07d9ab7d6147ee08fb089f1a8a083fd31188cdcd91444",
    "data/public/questions.jsonl": "4dd84cf65a28ece0ed6b2a1b7b2700ea639f4e7b2c5e1afcc511e47e81732790",
}
LOCAL_COPIES = [
    Path("/home/user/research/aml-typedb-memory/b-landscape/repos/LoCoMo_refined"),
    Path("/home/user/research/aml-typedb-memory/a2-repo/local-harness/data/locomo_refined"),
]

CATEGORY = {"1": "multi-hop", "2": "temporal", "3": "open-domain", "4": "single-hop", "5": "adversarial"}
GOVERNANCE = {"2": "temporal"}

NOTES = [
    "Source: data/public/conversations.jsonl and questions.jsonl at the pinned commit; byte-identical (sha256) to "
    "the local copies used in the AML study.",
    "Roles: the dataset's own `role` field (speaker_a -> user, speaker_b -> assistant). A third-party capture of "
    "Cycle-2 traffic saw the scored LoCoMo/ScriptMem users with every message as role user; that may be a "
    "Streaming variant and is not applied here.",
    "Content: '<speaker name>: <text>', text verbatim (no stripping).",
    "Image turns: AML's rendering is unpublished. The BLIP caption is appended as ' [shares a photo: <caption>]' "
    "(as in the AML study's local harness); image URLs and search queries are not sent.",
    "Timestamps: the session date_time ('1:56 pm on 8 May, 2023') read as UTC, the same value on every message of "
    "the session (no synthetic per-message offsets). Dates are not repeated in the text.",
    "Categories keep LoCoMo's codes (1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop); LoCoMo-Refined "
    "dropped category 5 (adversarial). Category 2 is tagged governance 'temporal'.",
]


def _fetch(raw_dir: Path, force: bool) -> dict[str, Path]:
    paths = {}
    for rel, sha in FILES.items():
        name = Path(rel).name
        fallbacks = [c / rel for c in LOCAL_COPIES] + [c / name for c in LOCAL_COPIES]
        paths[name] = common.fetch(f"{RAW}/{rel}", raw_dir / name, sha256=sha, fallbacks=fallbacks, force=force)
    return paths


def local_copy_matches() -> dict[str, bool]:
    """Whether each local copy from the AML study still has the pinned sha256 (the pins were taken from them)."""
    out = {}
    for rel, sha in FILES.items():
        for c in LOCAL_COPIES:
            for p in (c / rel, c / Path(rel).name):
                if p.is_file():
                    out[str(p)] = common.sha256_file(p) == sha
    return out


def input_fingerprint() -> str:
    return common.fingerprint(NAME, LOADER_VERSION, COMMIT, FILES, code=[__file__])


_EVIDENCE = re.compile(r"^D(\d+):(\d+)$")


def normalise_evidence(raw: list[str]) -> tuple[list[str], int]:
    """Split joined references ('D8:6; D9:17', 'D22:1 D22:2') and drop zero padding ('D30:05').

    Returns the dia_ids and the number of raw strings that needed repair. Unparseable pieces are kept as-is so
    they are counted as unresolved.
    """
    out, repaired = [], 0
    for ref in raw:
        parts = [p for p in re.split(r"[;,\s]+", ref.strip()) if p]
        fixed = []
        for p in parts:
            m = _EVIDENCE.match(p)
            fixed.append(f"D{int(m.group(1))}:{int(m.group(2))}" if m else p)
        if fixed != [ref]:
            repaired += 1
        out.extend(fixed)
    return out, repaired


def prepare(raw_dir: Path, out_dir: Path, force: bool = False) -> dict:
    paths = _fetch(raw_dir, force)
    conversations = list(common.read_jsonl(paths["conversations.jsonl"]))
    questions: dict[str, list[dict]] = {}
    for q in common.read_jsonl(paths["questions.jsonl"]):
        questions.setdefault(q["sample_id"], []).append(q)
    unknown = set(questions) - {c["sample_id"] for c in conversations}
    if unknown:
        raise ValueError(f"questions for unknown conversations: {sorted(unknown)}")

    w = PreparedWriter(NAME, out_dir)
    captions = repaired = 0
    try:
        for conv in conversations:
            sample = conv["sample_id"]
            user = f"{NAME}:{sample}"
            w.begin_user(user)
            for s_pos, session in enumerate(conv["sessions"]):
                ts = common.parse_locomo_time(session["date_time"])
                rendered = []
                for m in session["messages"]:
                    text = m["text"]
                    if m.get("blip_caption"):
                        text = f"{text} [shares a photo: {m['blip_caption']}]"
                        captions += 1
                    if not text.strip():
                        raise ValueError(f"{sample} {m['dia_id']}: empty turn")
                    rendered += common.render_message(m["role"], m["speaker"], text, ts,
                                                      f"{user}:{m['dia_id']}")
                w.add_session(f"{user}:s{session['session_index']}", s_pos, rendered, len(session["messages"]))
            for q in sorted(questions.get(sample, []), key=lambda q: int(q["qa_index"])):
                code = str(int(q["category"]))
                refs, fixed = normalise_evidence(list(q.get("evidence") or []))
                repaired += fixed
                w.add_question(Question(
                    qa_id=f"{user}:q{int(q['qa_index'])}", query=q["question"], answer=q["answer"],
                    category=CATEGORY[code], category_raw=code, evidence=[f"{user}:{r}" for r in refs],
                    governance=GOVERNANCE.get(code),
                    extra={"_source_id": q["qa_id"], "_multimodal": bool(q.get("is_multi_modality"))},
                ))
            w.end_user()
        notes = NOTES + [
            f"{captions} turns carry a BLIP caption and were rendered with it.",
            f"{repaired} evidence strings were malformed in the source and repaired mechanically (split on ';'/space, "
            "zero padding removed), e.g. 'D8:6; D9:17' and 'D30:05'.",
        ]
        return w.finish({
            "dataset": NAME, "source": SOURCE, "revision": COMMIT, "license": LICENSE,
            "prepared_at": common.now_iso(), "loader_version": LOADER_VERSION,
            "input_fingerprint": input_fingerprint(),
            "files": {name: {"sha256": common.sha256_file(p), "origin": common.FETCH_LOG.get(str(p), "cache")}
                      for name, p in paths.items()},
            "local_copy_matches": local_copy_matches(),
            "notes": notes,
        })
    except BaseException:
        w.abort()
        raise
