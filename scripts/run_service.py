"""Run the Stage 1 memory service (docs/SERVICE.md).

    python scripts/run_service.py --port 8090 [--embedder ollama|hash] [--admin] [--db tam]
    python scripts/run_service.py --rebuild-keywords [--user USER_ID]     # rebuild the BM25 sidecar, then exit

Environment: TAM_DB (database, default tam), TAM_EMBEDDER (ollama|hash, default ollama), TAM_ADMIN=1,
TAM_SERVICE_TOKEN (require this token), TAM_WRITE_SLOTS / TAM_READ_SLOTS (concurrent TypeDB writes / reads),
TAM_TYPEDB_HTTP (TypeDB endpoint). Search: TAM_ASSEMBLY (fit|msg, default fit), TAM_KEYWORD_WEIGHT (default 0 under
fit, 1 under msg), TAM_RECALL_N / TAM_KEYWORD_N (candidate caps, 200), TAM_ANSWER_BUDGET (117760). The Stage 1 soak's
Search is TAM_ASSEMBLY=msg. Needs the pinned TypeDB running: python -m server.ctl start.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tam.service.app import make_server  # noqa: E402
from tam.service.core import MemoryService, ServiceConfig  # noqa: E402
from tam.service.queries import TemplateError  # noqa: E402


def make_embedder(kind: str):
    if kind == "hash":
        from tam.models import HashEmbedder
        return HashEmbedder()
    if kind == "ollama":
        from tam.models import Embedder
        return Embedder()
    raise SystemExit("unknown embedder %r (ollama or hash)" % kind)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=os.environ.get("TAM_SERVICE_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("TAM_SERVICE_PORT", "8090")))
    ap.add_argument("--embedder", default=os.environ.get("TAM_EMBEDDER", "ollama"), choices=["ollama", "hash"])
    ap.add_argument("--admin", action="store_true", help="enable /admin/* (also TAM_ADMIN=1)")
    ap.add_argument("--db", default=None, help="TypeDB database (default TAM_DB or tam)")
    ap.add_argument("--write-slots", type=int, default=None)
    ap.add_argument("--read-slots", type=int, default=None)
    ap.add_argument("--search-slots", type=int, default=None)
    ap.add_argument("--assembly", choices=["fit", "msg"], default=None, help="Search items (TAM_ASSEMBLY)")
    ap.add_argument("--keyword-weight", type=float, default=None, help="BM25 weight in the fusion (TAM_KEYWORD_WEIGHT)")
    ap.add_argument("--recall-n", type=int, default=None, help="vector candidates (TAM_RECALL_N)")
    ap.add_argument("--keyword-n", type=int, default=None, help="BM25 candidates (TAM_KEYWORD_N)")
    ap.add_argument("--answer-budget", type=int, default=None, help="fit: reader token budget (TAM_ANSWER_BUDGET)")
    ap.add_argument("--switch-interval", type=float, default=None,
                    help="sys.setswitchinterval in seconds (CPython default 0.005)")
    ap.add_argument("--no-dry-run", action="store_true", help="startup check: analyze only, no template dry run")
    ap.add_argument("--no-rebuild", action="store_true",
                    help="do not rebuild the sidecar at startup when its row count differs from TypeDB")
    ap.add_argument("--rebuild-keywords", action="store_true", help="rebuild the BM25 sidecar from TypeDB and exit")
    ap.add_argument("--user", default=None, help="with --rebuild-keywords: only this user_id")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = ServiceConfig()
    if args.db:
        cfg.database = args.db
    if args.admin:
        cfg.admin = True
    if args.write_slots:
        cfg.write_slots = args.write_slots
    if args.read_slots:
        cfg.read_slots = args.read_slots
    if args.search_slots:
        cfg.search_slots = args.search_slots
    for name in ("assembly", "keyword_weight", "recall_n", "answer_budget"):
        if getattr(args, name) is not None:
            setattr(cfg, name, getattr(args, name))
    if args.keyword_n is not None:
        cfg.bm25_n = args.keyword_n
    if args.switch_interval:
        sys.setswitchinterval(args.switch_interval)
    cfg.check_dry_run = not args.no_dry_run
    if args.no_rebuild or args.rebuild_keywords:
        cfg.rebuild_on_mismatch = False

    svc = MemoryService(cfg, embedder=make_embedder(args.embedder))
    try:
        info = svc.start()
    except TemplateError as e:
        logging.error("query library check failed: %s", e)
        return 2
    except ValueError as e:
        logging.error("bad configuration: %s", e)
        return 2
    logging.info("startup: %s", json.dumps(info))

    if args.rebuild_keywords:
        out = svc.rebuild_keywords(args.user)
        print(json.dumps(out))
        svc.close()
        return 0

    server = make_server(svc, args.host, args.port, admin=cfg.admin,
                         request_log=Path(cfg.log_dir) / "requests.log")
    logging.info("serving on http://%s:%d (db %s, embedder %s, admin %s, auth %s, write/read/search slots %d/%d/%d, "
                 "search %s)", args.host, server.server_address[1], cfg.database, args.embedder, cfg.admin,
                 "on" if server.token else "off", cfg.write_slots, cfg.read_slots, cfg.search_slots,
                 json.dumps(cfg.search_config()))

    def stop(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
        server.request_log.close()
        svc.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
