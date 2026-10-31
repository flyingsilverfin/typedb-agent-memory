"""Stage 0 dataset loaders: public benchmarks -> what AML sends to Add/Search, plus harness-only evidence labels.

Each loader writes ``data/prepared/<name>/{adds.jsonl, questions.jsonl, manifest.json}`` (docs/DATA_FORMAT.md)
from pinned raw downloads in ``data/raw/<name>/``. See docs/DATASETS.md for sources and rendering decisions.
"""
from __future__ import annotations

import json
from pathlib import Path

from .. import config
from . import beam, common, locomo_refined, longmemeval_s

LOADERS = {
    "locomo_refined": locomo_refined,
    "longmemeval_s": longmemeval_s,
    "beam_100k": beam.BEAM_100K,
    "beam_1m": beam.BEAM_1M,
}


def raw_dir(name: str) -> Path:
    return config.DATA_DIR / "raw" / name


def prepared_dir(name: str) -> Path:
    return config.DATA_DIR / "prepared" / name


def prepare(name: str, force: bool = False) -> tuple[dict | None, bool]:
    """Fetch (pinned) and prepare one dataset. Returns (manifest, ran); skips work already done on these inputs."""
    loader = LOADERS[name]
    out = prepared_dir(name)
    if not force and common.already_prepared(out, loader.input_fingerprint()):
        return json.loads((out / "manifest.json").read_text(encoding="utf-8")), False
    return loader.prepare(raw_dir(name), out, force=force), True
