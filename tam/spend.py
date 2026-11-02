"""Spend guard for paid model APIs.

Every response from a paid endpoint is logged with its token usage to var/spend/usage.jsonl (one JSON line per
call, no prompt or completion text), and every request first checks the running total against TAM_SPEND_CAP_USD
(default 0: paid calls are off unless the cap is set explicitly). Reaching the cap raises SpendCapReached, which callers treat as a hard stop.

Prices are USD per million tokens and must be kept in step with the provider's price list.
"""
from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path

from tam import config

PRICES = {  # model prefix -> (input, cached input, output) USD per 1M tokens
    "gpt-4o-mini": (0.15, 0.075, 0.60),
}
PAID_HOSTS = ("api.openai.com",)
LOG = Path(os.environ.get("TAM_SPEND_LOG", config.REPO_ROOT / "var" / "spend" / "usage.jsonl"))


class SpendCapReached(RuntimeError):
    pass


def cap_usd() -> float:
    return float(os.environ.get("TAM_SPEND_CAP_USD", "0"))  # paid calls off by default (owner, 2026-11-02)


def is_paid(url: str) -> bool:
    return any(h in url for h in PAID_HOSTS)


def price(model: str) -> tuple[float, float, float]:
    for prefix, p in PRICES.items():
        if model.startswith(prefix):
            return p
    raise SpendCapReached(f"no price known for model {model!r}; add it to tam/spend.py before spending")


def cost_of(model: str, usage: dict) -> float:
    p_in, p_cached, p_out = price(model)
    prompt = int(usage.get("prompt_tokens", 0))
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    completion = int(usage.get("completion_tokens", 0))
    return ((prompt - cached) * p_in + cached * p_cached + completion * p_out) / 1e6


def total_usd() -> float:
    if not LOG.exists():
        return 0.0
    total = 0.0
    with open(LOG) as f:
        for line in f:
            try:
                total += float(json.loads(line).get("usd", 0.0))
            except (ValueError, TypeError):
                continue
    return total


def check(model: str) -> None:
    """Raise before a paid request if the cap is reached or the model has no known price."""
    price(model)
    spent = total_usd()
    if spent >= cap_usd():
        raise SpendCapReached(f"spend cap reached: ${spent:.2f} of ${cap_usd():.2f} (TAM_SPEND_CAP_USD)")


def record(url: str, body: dict, resp: dict) -> float:
    usage = resp.get("usage") or {}
    model = resp.get("model") or body.get("model", "?")
    usd = cost_of(model, usage)
    row = {"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "url": url.split("?")[0], "model": model,
           "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0),
           "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0), "usd": round(usd, 6),
           "tag": os.environ.get("TAM_SPEND_TAG", "")}
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(row) + "\n")
    return usd


def summary() -> dict:
    by: dict[str, dict] = {}
    if LOG.exists():
        for line in open(LOG):
            r = json.loads(line)
            k = r.get("tag") or "untagged"
            d = by.setdefault(k, {"calls": 0, "usd": 0.0, "prompt_tokens": 0, "completion_tokens": 0})
            d["calls"] += 1
            d["usd"] = round(d["usd"] + r["usd"], 4)
            d["prompt_tokens"] += r["prompt_tokens"]
            d["completion_tokens"] += r["completion_tokens"]
    return {"cap_usd": cap_usd(), "total_usd": round(total_usd(), 4), "by_tag": by}


if __name__ == "__main__":
    print(json.dumps(summary(), indent=1))
