import json
from pathlib import Path
from tam.night3.common import ROOT, load_rows, question
from tam.tier1.items import Item


def s0_items(qid: str, src: str) -> list:
    p = ROOT / ("var/dr1/items/S0.jsonl" if src == "dr1" else "var/dt3/items/S0.jsonl")
    for line in open(p):
        if f'"{qid}"' in line[:200]:
            return [Item(**i) for i in json.loads(line)["items"]]
    raise KeyError(qid)


def s0_rows() -> dict:
    out = {}
    for ds in ("locomo_refined", "longmemeval_s", "beam_100k", "beam_1m"):
        out.update(load_rows(ROOT / f"var/dr1/work/answers/{ds}_S0.jsonl"))
    out.update(load_rows(ROOT / "var/dt3/answers/S0.jsonl"))
    return out
