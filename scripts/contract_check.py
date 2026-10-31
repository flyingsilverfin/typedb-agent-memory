"""Stage 1 contract check against a running memory service (docs/SERVICE.md, docs/REPLAY.md).

    python scripts/contract_check.py --url http://127.0.0.1:8090 [--token SECRET --auth bearer]
    python scripts/contract_check.py --url ... --only add_echo_odd_ids,user_isolation

Runs 25 named checks with fresh ids, prints a summary table and writes runs/contract/<timestamp>.json.
Exit code 0 iff no check FAILs (WARN and SKIP allowed). The admin endpoints (TAM_ADMIN=1) are needed for the
checks that prove what was stored.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam import config  # noqa: E402
from tam.replay.client import AUTH_SCHEMES, AMLClient, RetryPolicy  # noqa: E402
from tam.replay.contract import ContractCheck, summary_table  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=os.environ.get("TAM_SERVICE_URL", "http://127.0.0.1:8090"))
    p.add_argument("--auth", choices=AUTH_SCHEMES, default="bearer")
    p.add_argument("--token", default=os.environ.get("TAM_SERVICE_TOKEN"), help="default $TAM_SERVICE_TOKEN")
    p.add_argument("--time-scale", type=float, default=1.0, help="multiply AML retry waits (tests: 0.01)")
    p.add_argument("--request-timeout", type=float, default=1800.0, help="per-attempt timeout (AML: 1,800 s)")
    p.add_argument("--query-tokens", type=int, default=32_000, help="size of the long-query check")
    p.add_argument("--only", default="", help="comma-separated check names to run")
    p.add_argument("--skip", default="", help="comma-separated check names to skip")
    p.add_argument("--run-tag", default=None, help="id prefix (default cc-<random>)")
    p.add_argument("--out", default=None, help="JSON report path (default runs/contract/<timestamp>.json)")
    args = p.parse_args()
    only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    skip = {s.strip() for s in args.skip.split(",") if s.strip()} or None
    started = datetime.now(timezone.utc)

    async def go():
        async with AMLClient(args.url, auth_scheme=args.auth, token=args.token,
                             policy=RetryPolicy(time_scale=args.time_scale,
                                                 request_timeout=args.request_timeout)) as client:
            cc = ContractCheck(client, token=args.token, auth_scheme=args.auth, run_tag=args.run_tag,
                               query_tokens=args.query_tokens)
            print(f"contract check of {args.url} (run tag {cc.tag})", flush=True)
            return cc.tag, await cc.run(only, skip)

    run_tag, results = asyncio.run(go())
    print()
    print(summary_table(results))
    fails = [r for r in results if r.status == "FAIL"]
    out = Path(args.out) if args.out else config.RUNS_DIR / "contract" / f"{started.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "url": args.url, "run_tag": run_tag, "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "auth": args.auth if args.token else "none", "results": [asdict(r) for r in results],
        "summary": {s: sum(1 for r in results if r.status == s) for s in ("PASS", "FAIL", "WARN", "SKIP")},
        "pass": not fails}, indent=2, ensure_ascii=False))
    print(f"\n{'PASS' if not fails else 'FAIL'}: report {out}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
