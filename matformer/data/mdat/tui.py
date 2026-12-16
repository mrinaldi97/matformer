#!/usr/bin/env python3
"""MDat interactive shell (cmd2) built from :class:`MDatCommands`.

Kept as a thin module entry point for ``python -m matformer.data.mdat.tui [PATH]``
and queued job references (``matformer.data.mdat.tui:execute``).
"""
from __future__ import annotations

import argparse
import os
from typing import Optional

from matformer.interface.commands.mdat import MDatCommands, execute
from matformer.interface.commands.base import NamespaceShell, format_result

__all__ = ["MDatCommands", "MDatShell", "execute", "main"]


class MDatShell(NamespaceShell):
    """Interactive mdat shell (cmd2): auto-generated from MDatCommands."""
    intro = ("MDat shell - type `help` for the command list, `help <cmd>` for usage. "
             "Start with: open PATH | create PATH | new PATH")
    prompt = '(mdat) '

    def __init__(self, path: Optional[str] = None, readonly: bool = False,
                 cmds: Optional[MDatCommands] = None):
        self.cmds = cmds or MDatCommands()
        super().__init__(MDatCommands, lambda: self.cmds, prompt=self.prompt, intro=self.intro,
                         skip=("history",))
        if path:
            try:
                self.poutput(format_result(self.cmds.open(path, readonly=readonly)))
            except Exception as exc:
                self.poutput(f"ERROR ({type(exc).__name__}): {exc}")


def main(argv=None):
    os.environ.setdefault("MATFORMER_SERVER", "0")
    ap = argparse.ArgumentParser(description="MDat interactive shell")
    ap.add_argument('path', nargs='?', help="Container or standalone dataset to open")
    ap.add_argument('--ro', action='store_true', help="open read-only")
    ap.add_argument('--command', '-c', help="run a single command non-interactively and exit")
    args = ap.parse_args(argv)
    shell = MDatShell(path=args.path, readonly=args.ro)
    if args.command:
        shell.onecmd_plus_hooks(args.command)
        return
    shell.cmdloop()


if __name__ == '__main__':
    main()
