#!/usr/bin/env python
"""DG1 step 3a: sample time expressions from user messages by a broad superset regex (not by what the grammar parses).
Writes var/dg1/expr_sample.jsonl (has dataset sentences; keep in var/)."""
import json, random, re, sys
from datetime import datetime, timezone
sys.path.insert(0, "/home/user/typedb-agent-memory")
from tam.dt1.resolver import anchor_date, date_only_shifted
ROOT = "/home/user/typedb-agent-memory"
MN = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
WDN = r"(?:mon|tues?|wed(?:nes)?|thu(?:rs?)?|fri|sat(?:ur)?|sun)(?:day)?"
NUMW = r"(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d{1,3}|a few|a couple of|several)"
REL = re.compile(r"\b(?:yesterday|tomorrow|tonight|last night|today|the other day|recently|the day (?:before yesterday|after tomorrow)"
                 r"|" + NUMW + r" (?:day|week|month|year)s? (?:ago|from now|later|earlier)"
                 r"|(?:last|next|this past|this|past) (?:week|weekend|month|year|summer|spring|fall|winter|" + MN + r"|" + WDN + r")"
                 r"|in " + NUMW + r" (?:day|week|month|year)s?|on " + WDN + r"|this (?:morning|afternoon|evening)|earlier this \w+)\b", re.I)
EXP = re.compile(r"\b(?:\d{1,2}(?:st|nd|rd|th)? (?:of )?" + MN + r"\.?(?:,? (?:19|20)\d\d)?|" + MN + r"\.? \d{1,2}(?:st|nd|rd|th)?(?!\d|:)(?:,? (?:19|20)\d\d)?|" + MN + r",? (?:19|20)\d\d|(?:19|20)\d\d-\d\d-\d\d|in (?:19|20)\d\d)\b", re.I)
PER = {"locomo_refined": 40, "longmemeval_s": 40, "beam_100k": 35, "beam_1m": 35}
random.seed(20261109)
out = []
for ds, n in PER.items():
    pools = {"rel": [], "exp": []}; seen = {"rel": 0, "exp": 0}
    for l in open(f"{ROOT}/data/prepared/{ds}/adds.jsonl"):
        a = json.loads(l)
        if a.get("_chunk_index", 0) not in (0, 1, 2) and ds != "locomo_refined": 
            if random.random() > 0.3: continue
        tss = [m["timestamp"] for m in a["messages"]]
        shifted = date_only_shifted(tss)
        ids = a.get("_message_ids") or []
        if isinstance(ids, str): ids = eval(ids)
        for i, m in enumerate(a["messages"]):
            if m["role"] != "user": continue
            txt = m["content"]
            for kind, rx in (("rel", REL), ("exp", EXP)):
                ms = list(rx.finditer(txt))
                if not ms: continue
                mm = random.choice(ms)
                seen[kind] += 1
                item = dict(ds=ds, kind=kind, msg_id=ids[i] if i < len(ids) else None, phrase=mm.group(0), start=mm.start(), text=txt, ts=m["timestamp"],
                            anchor=anchor_date(m["timestamp"], shifted=shifted).isoformat())
                pool = pools[kind]
                if len(pool) < 400: pool.append(item)
                else:
                    j = random.randrange(seen[kind])
                    if j < 400: pool[j] = item
    k_rel = int(n * 0.65); k_exp = n - k_rel
    pick = random.sample(pools["rel"], min(k_rel, len(pools["rel"]))) + random.sample(pools["exp"], min(k_exp, len(pools["exp"])))
    print(ds, {k: len(v) for k, v in pools.items()}, len(pick))
    out += pick
random.shuffle(out)
with open(f"{ROOT}/var/dg1/expr_sample.jsonl", "w") as f:
    for i, x in enumerate(out):
        s = max(x["text"].rfind(c, 0, x["start"]) for c in ".!?\n") + 1
        ends = [x["text"].find(c, x["start"]) for c in ".!?\n"]; ends = [e for e in ends if e >= 0]
        e = min(ends) + 1 if ends else len(x["text"])
        x["sentence"] = x["text"][max(s, x["start"] - 250):min(e, x["start"] + 250)].strip(); del x["text"]
        x["id"] = "e%03d" % i
        x["weekday"] = datetime.fromisoformat(x["anchor"]).strftime("%A")
        f.write(json.dumps(x) + "\n")
print(len(out))
