"""Stage 1 soak against a running memory service. See tam/replay/soak.py and docs/REPLAY.md.

    python scripts/soak.py --url http://127.0.0.1:8090 --hours 12 \
        --restart-cmd '.venv/bin/python -m server.ctl restart' --restart-every 60 \
        --watch-pid-file var/typedb/server.pid
    python scripts/soak.py --plan-only          # print the workload size and exit

Exit code 0 = gate PASS, 1 = gate FAIL, 2 = setup error (service not ready, admin endpoints off).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam.replay.soak import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
