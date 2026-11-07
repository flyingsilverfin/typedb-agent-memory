"""Locate and import the Bemula harness from data/bemula (git-ignored; never vendored into the repo)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from tam import config

HOME = config.DATA_DIR / "bemula"
REPO = HOME / "repo"            # git clone of the harness and its data (no licence file; private evaluation only)
PYDEPS = HOME / "pydeps"        # uv pip install --target: pydantic, pyyaml, python-dotenv, tenacity, rich
DATA = REPO / "data"
SPLITS = ("quick_check", "lite", "full")


class HarnessMissing(RuntimeError):
    pass


def ensure() -> Path:
    """Put the harness clone and its dependency directory on sys.path (idempotent). Returns the clone."""
    if not (REPO / "bemula" / "schemas.py").is_file():
        raise HarnessMissing("Bemula harness not found at %s (see docs/BEMULA.md, 'Setup')" % REPO)
    for p in (str(PYDEPS), str(REPO)):
        if Path(p).is_dir() and p not in sys.path:
            sys.path.insert(0, p)
    try:
        import pydantic  # noqa: F401
        import yaml  # noqa: F401
        import dotenv  # noqa: F401
        import tenacity  # noqa: F401
    except ImportError as e:
        raise HarnessMissing("harness dependency missing (%s); install with: uv pip install --python .venv/bin/python "
                             "--target data/bemula/pydeps pydantic pyyaml python-dotenv tenacity rich" % e) from None
    return REPO


def run_eval_module():
    """The harness's scripts/run_eval.py loaded by path (its package name `scripts` would clash with ours)."""
    ensure()
    spec = importlib.util.spec_from_file_location("bemula_run_eval", REPO / "scripts" / "run_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bemula_run_eval"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_split(split: str):
    """(dialogues, questions) of a split as the harness's own pydantic models."""
    ensure()
    from bemula.schemas import DialogueInstance, TestItem, load_jsonl
    if split not in SPLITS:
        raise ValueError("split must be one of %s" % (SPLITS,))
    return (load_jsonl(DATA / split / "dialogues.jsonl", DialogueInstance),
            load_jsonl(DATA / split / "questions.jsonl", TestItem))
