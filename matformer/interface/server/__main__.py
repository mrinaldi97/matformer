# matformer/interface/server/__main__.py
import argparse
import asyncio
import os
import signal

from matformer.interface.server import _amain, config, jobs


def main(argv=None):
    argp = argparse.ArgumentParser(prog="python -m matformer.interface.server")
    argp.add_argument("--host", default=None)
    argp.add_argument("--port", type=int, default=None)
    argp.add_argument("--name", default=None)
    argp.add_argument("--root", action="append", default=None, help="extra allowed filesystem root (repeatable)")
    args = argp.parse_args(argv)
    cfg = config()
    cfg.update({k: v for k, v in (("host", args.host), ("port", args.port), ("name", args.name)) if v is not None})
    os.environ["MATFORMER_SERVER"] = "1"
    if args.root:
        cfg["roots"] = list(dict.fromkeys(cfg["roots"] + [os.path.abspath(r) for r in args.root]))

    def _on_term(signum, _frame):
        jobs.shutdown_all()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_term)
    try:
        asyncio.run(_amain(cfg))
    except KeyboardInterrupt:
        jobs.shutdown_all()


if __name__ == "__main__":
    main()
