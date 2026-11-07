#!/usr/bin/env python
"""R2: the cache-only service of S0 (scripts/s0_service.py) with the R2 tail pack available behind TAM_R2_TAIL_PACK=1
(default off: then it is the shipped service). Takes run_service.py's arguments (--recall-n, --answer-budget, --db ...).

    TAM_R2_TAIL_PACK=1 TAM_VAR_DIR=... .venv/bin/python scripts/r2_service.py --port 8307 --admin --db r2 --recall-n 300
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import s0_service  # noqa: E402
from tam.r2 import service as R2S  # noqa: E402

if __name__ == "__main__":
    print("R2 service wrapper:", R2S.install_from_env(), file=sys.stderr, flush=True)
    sys.exit(s0_service.main())
