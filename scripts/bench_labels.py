"""E0: build the frozen extraction benchmark's label sets from every blind label on disk.

    .venv/bin/python scripts/bench_labels.py            # -> bench/extraction/*.json (ids, labels, provenance only)

No model call. Reads runs/typed, runs/tags, runs/lex, runs/norm, runs/onto (read-only) and the prepared datasets
(roles of the evidence messages). The files hold message ids, question ids, memory ids and labels; no dataset or
memory text.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tam.bench import labels as L  # noqa: E402

OUT = ROOT / "bench/extraction"


def write(name: str, obj) -> str:
    text = json.dumps(obj, indent=1, sort_keys=False) + "\n"
    (OUT / f"{name}.json").write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rel = L.relation_pairs()
    same, same_stats = L.same_thing_pairs()
    speech, attrib, mem_stats = L.memory_label_sets()
    sums = {
        "relation_pairs": write("relation_pairs", {
            "about": "BEAM 100K knowledge_update / contradiction pairs (source_chat_ids) and LongMemEval-S "
                     "knowledge-update pairs (N1: earlier has_answer session vs later); message ids per side.",
            "pairs": rel}),
        "same_thing": write("same_thing", {
            "about": "Judged memory pairs as user-evidence message pairs; label same / different / related / "
                     "disputed; every judgment's provenance (store set and memory ids = the anchors).",
            "stats": same_stats, "pairs": same}),
        "speech_acts": write("speech_acts", {
            "about": "User messages behind memories labelled request-as-fact or pasted transcript (non-assertion) "
                     "and behind memories labelled correct (assertion); 'heuristic' is tam/bench/speech.py's guess.",
            "messages": speech}),
        "attribution": write("attribution", {
            "about": "Memories labelled assistant-attributed: evidence, the Adds' message ids (window), the anchor.",
            "items": attrib}),
    }
    manifest = {
        "frozen": "2026-11-02",
        "files": sums,
        "counts": {
            "relation_pairs": dict(Counter(f"{p['dataset']}:{p['kind']}" for p in rel)),
            "same_thing": same_stats["labels"], "same_thing_pairs": same_stats["pairs"],
            "same_thing_dropped": same_stats["dropped"],
            "speech_acts": mem_stats["speech_acts"], "speech_subtypes": mem_stats["speech_subtypes"],
            "attribution": mem_stats["attribution"], "memory_label_drops": mem_stats["dropped"],
            "memory_judgments": mem_stats["memory_judgments"], "distinct_memories": mem_stats["distinct_memories"],
        },
        "same_thing_by_source": same_stats["by_source"],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
