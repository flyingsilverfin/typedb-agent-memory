"""The spend guard records paid usage and stops at the cap (no network)."""
import json

import pytest

from tam import models, spend


def test_cost_and_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(spend, "LOG", tmp_path / "usage.jsonl")
    monkeypatch.setenv("TAM_SPEND_CAP_USD", "0.002")
    usage = {"prompt_tokens": 10_000, "completion_tokens": 1_000, "prompt_tokens_details": {"cached_tokens": 2_000}}
    assert abs(spend.cost_of("gpt-4o-mini-2024-07-18", usage) - (8_000 * 0.15 + 2_000 * 0.075 + 1_000 * 0.6) / 1e6) < 1e-12
    calls = []

    def fake_raw(url, body, key, timeout, attempts=6):
        calls.append(url)
        return {"model": "gpt-4o-mini-2024-07-18", "usage": usage, "choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(models, "_post_raw", fake_raw)
    models._post("https://api.openai.com/v1/chat/completions", {"model": "gpt-4o-mini"}, "k", 10)
    assert spend.total_usd() == pytest.approx(0.00195)
    models._post("http://host.docker.internal:11434/v1/chat/completions", {"model": "qwen3"}, "", 10)  # free: not logged
    assert len(open(tmp_path / "usage.jsonl").read().splitlines()) == 1
    models._post("https://api.openai.com/v1/chat/completions", {"model": "gpt-4o-mini"}, "k", 10)  # 0.0039 > cap after
    with pytest.raises(spend.SpendCapReached):
        models._post("https://api.openai.com/v1/chat/completions", {"model": "gpt-4o-mini"}, "k", 10)
    assert len(calls) == 3


def test_unknown_model_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(spend, "LOG", tmp_path / "usage.jsonl")
    with pytest.raises(spend.SpendCapReached):
        spend.check("gpt-5-pro")
