"""Time the local model server: embedding throughput and one extraction-shaped JSON call.

Uses synthetic text only, so it is safe against any endpoint. Writes runs/bench_models_<ts>.json.

    python scripts/bench_models.py [--skip-chat]
"""
import argparse
import json
import random
import statistics
import time

from tam import config
from tam.models import ChatModel, Embedder

WORDS = ("berlin munich partner job hiking weekend support group painting camping kids school museum dinner "
         "conference project deadline doctor appointment birthday guitar concert garden recipe train flight "
         "moved started finished visited bought planned cancelled remembered").split()

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {"statements": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["user_memory", "preference_memory", "event_memory", "retraction"]},
            "text": {"type": "string"},
            "fact_key": {"type": "string"},
            "value": {"type": "string"},
            "time_expression": {"type": ["string", "null"]},
            "granularity": {"type": "string", "enum": ["instant", "day", "week", "month", "year", "unknown"]},
            "evidence": {"type": "array", "items": {"type": "integer"}},
            "retract_keys": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["kind", "text", "fact_key", "value", "time_expression", "granularity", "evidence",
                     "retract_keys"],
        "additionalProperties": False}}},
    "required": ["statements"],
    "additionalProperties": False,
}

CHUNK = [
    "[2026-06-09 18:00] User: We relocated to Munich last week for my partner's job.",
    "[2026-06-09 18:01] Assistant: Congratulations! How are you finding Munich so far?",
    "[2026-06-09 18:03] User: Loving it. I still go hiking every weekend, now in the Alps.",
    "[2026-06-09 18:04] User: Oh and I started at Siemens in May, forgot to mention.",
]


def synthetic(n, rng):
    return [" ".join(rng.choice(WORDS) for _ in range(rng.randint(8, 60))) for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-chat", action="store_true")
    ap.add_argument("--n", type=int, default=512)
    args = ap.parse_args()
    rng = random.Random(7)
    out = {"model_url": config.MODEL_URL, "embed_model": config.EMBED_MODEL, "chat_model": config.CHAT_MODEL,
           "when": time.strftime("%Y-%m-%dT%H:%M:%S"), "embed": [], "chat": []}

    for bs in (16, 64, 128):
        emb = Embedder(batch_size=bs, cache_path=None)
        texts = synthetic(args.n, rng)
        emb.embed(texts[:bs])  # warm the model
        t0 = time.time()
        emb.embed(texts)
        dt = time.time() - t0
        row = {"batch": bs, "texts": len(texts), "seconds": round(dt, 2), "texts_per_s": round(len(texts) / dt, 1)}
        print("embed", row, flush=True)
        out["embed"].append(row)

    if not args.skip_chat:
        chat = ChatModel()
        sys_msg = ("Extract durable facts, preferences, events and retraction requests from the numbered messages. "
                   "Use fact keys of the form subject|property (for example user|home_city). Existing keys for "
                   "this user: user|home_city, user|employer, user|likes|hiking. Reuse an existing key when the "
                   "statement is about the same property. Only report what the messages state.")
        user_msg = "\n".join(f"{i}. {m}" for i, m in enumerate(CHUNK))
        for i in range(3):
            parsed, res = chat.chat_json([{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                                         EXTRACTION_SCHEMA)
            row = {"run": i, "seconds": round(res.seconds, 2), "prompt_tokens": res.prompt_tokens,
                   "completion_tokens": res.completion_tokens,
                   "gen_tok_per_s": round(res.completion_tokens / max(res.seconds, 1e-6), 1),
                   "statements": len(parsed.get("statements", []))}
            print("chat", row, flush=True)
            out["chat"].append(row)
        out["chat_sample_output"] = parsed
        out["chat_seconds_median"] = statistics.median(r["seconds"] for r in out["chat"])

    config.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.RUNS_DIR / f"bench_models_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
