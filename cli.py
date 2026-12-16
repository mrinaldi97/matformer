#!/usr/bin/env python3
"""The unified Matformer command line: one shell over every registered command namespace.

    python cli.py                       interactive (matformer) > prompt
    python cli.py task load --model m   run one command and exit
    python cli.py mdat open /data/x     ... or `mdat` with no subcommand to enter the mdat shell
    python cli.py rpc runs.list project=sae    raw RPC against a connected server

Everything works in-process by default (no port is opened). `serve` starts the NDJSON-RPC server,
`connect HOST:PORT` points every command at a running one, and `disconnect` comes back home.
"""
import os

os.environ.setdefault("MATFORMER_SERVER", "0")      # importing matformer must not open a port here

import shlex
import sys

import cmd2

from matformer.matformer_registry import registry
from matformer.interface.commands.base import ServerControls, mount_namespace_command
from matformer.interface.server.client import remote_call, remote_commands

HISTORY = os.path.expanduser("~/.matformer_cli_history")
CATEGORY = "Commands"        # every namespace lives in one help category, so `help` stays compact


class MatformerCLI(ServerControls, cmd2.Cmd):
    """Mounts every `@registry.register_commands` namespace; runs locally or against a server."""

    def __init__(self) -> None:
        super().__init__(allow_cli_args=False, include_ipy=True, persistent_history_file=HISTORY,
                         auto_suggest=True, suggest_similar_command=True)
        self.url = os.environ.get("MATFORMER_SERVER_ADDRESS") if os.environ.get("MATFORMER_REMOTE") else None
        self.key = os.environ.get("MATFORMER_API_KEY")
        self._instances: dict = {}
        self.hidden_commands.extend(["edit", "shell"])
        self._instance("task")           # one session for the process: model.* and task.* share it
        for namespace in sorted(registry.list_commands()):
            self._mount(namespace)
        self.refresh_prompt()
        self.intro = self.banner()

    # ── wiring: one instance per namespace, shared so the model/plugins/store see the same state ──
    def _instance(self, namespace: str):
        if namespace not in self._instances:
            self._instances[namespace] = registry.create_commands(namespace)
        return self._instances[namespace]

    def local_machine_info(self) -> dict:
        return self._instance("sys").info()

    def _caller(self, namespace: str):
        def call(method, params, on_event=None):
            if self.url:
                return remote_call(method, params, url=self.url, key=self.key, on_event=on_event)
            return self._instance(namespace).call(method.split(".", 1)[1], params,
                                                  on_event=on_event)
        return call

    def _mount(self, namespace: str) -> None:
        cmd_cls = registry.get_commands(namespace)
        enter = {"task": self._enter_task, "mdat": self._enter_mdat,
                 "wizard": self._enter_wizard}.get(namespace)
        mount_namespace_command(self, cmd_cls, lambda: self._instance(namespace),
                                enter_shell=enter, remote_caller=self._caller(namespace),
                                category=CATEGORY)

    def _enter_task(self) -> None:
        from matformer.tasks.console import TaskConsole
        commands = remote_commands("task", self.url, key=self.key) if self.url else self._instance("task")
        try:
            state = commands.call("state")
        except RuntimeError as problem:
            self.perror(f"task state: {problem}")
            return
        if not state.get("loaded"):
            self.poutput("no model loaded: 'task load --model PATH', then 'task' for the console")
            return
        where = f" (server {self.url})" if self.url else ""
        TaskConsole(commands).cmdloop(
            f"'{state.get('task')}' on {state.get('source')}{where}: type a text to run it, "
            f"'help -v' for the commands, 'model' to see what is loaded.")

    def _enter_mdat(self) -> None:
        from matformer.data.mdat.tui import MDatShell
        MDatShell(cmds=self._instance("mdat")).cmdloop()

    def _enter_wizard(self) -> None:
        from matformer.wizards.cli_runner import run_wizard_interactive
        result = run_wizard_interactive(self._caller("wizard"), output_fn=self.poutput)
        if result is not None:
            self.poutput(f"submitted: {result.get('kind', 'job')} ({result.get('run', '')})")


def main(argv=None) -> int:
    app = MatformerCLI()
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv:
        return 1 if app.onecmd_plus_hooks(shlex.join(argv)) else 0
    return app.cmdloop()


if __name__ == "__main__":
    raise SystemExit(main())
