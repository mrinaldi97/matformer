"""The interactive task shell run_task.py and cli.py open: a plain '>>>' prompt where typing a
text runs the current task on it. It is a NamespaceShell over TaskCommands (local or remote), so
every verb is the same generated command the CLI and the server expose -- no second implementation."""
import os
import sys

from matformer.interface.commands.tasks import TaskCommands
from matformer.tasks.session import format_summary
from matformer.interface.commands.base import NamespaceShell, emit_result, show_traceback


def stream_token(message):
    """Write a token event where a terminal can see it; the final answer still arrives as text."""
    if message.get('event') == 'token':
        sys.stdout.write((message.get('data') or {}).get('t') or '')
        sys.stdout.flush()


class TaskConsole(NamespaceShell):
    """The '>>>' prompt: generated task commands, a few familiar aliases, and plain text routed
    to `feed`, which is the only thing this shell adds to the namespace."""

    def __init__(self, commands, **kwargs):
        super().__init__(TaskCommands, lambda: commands, prompt=">>> ",
                         on_event=stream_token, result_handler=self._emit, skip=("set",),
                         persistent_history_file=os.path.expanduser('~/.matformer_history'),
                         terminators=[], **kwargs)
        self.commands = commands
        self.aliases.update({"model": "info", "stats": "status", "say": "feed"})

    def do_set(self, line):
        """Task setting, taking the name cmd2 reserves for its own `set`."""
        path, _, value = line.partition(' ')
        if not path:
            return self.onecmd_plus_hooks("show")
        try:
            result = self.commands.call("set", {"path": path, "value": value.strip()})
        except Exception as problem:
            self.poutput(f"set failed: {problem}")
            show_traceback(self, problem)
            return
        self._emit(self, result)

    def complete_set(self, text, line, begidx, endidx):
        fields = self.commands.call("fields") or {}
        return [entry["name"] for entry in fields.get("fields", []) if entry["name"].startswith(text)]

    def do_tasks(self, _):
        state = self.commands.call("state") or {}
        for entry in state.get("configured", []):
            marker = '*' if entry["name"] == state.get("task") else ' '
            self.poutput(f" {marker} {entry['name']:<16} {entry['variant'] or '':<14} "
                         f"data={entry['data']}")
        self.poutput(f"\n  available types: {', '.join(state.get('types', []))}   "
                     f"(use <type> to add one)")

    def default(self, statement):
        self.run_text(getattr(statement, 'raw', statement))

    def run_text(self, text):
        text = (text or '').strip()
        if not text:
            return
        try:
            result = self.commands.call("feed", {"text": text}, on_event=stream_token)
        except Exception as problem:
            self.poutput(f"task failed: {problem}")
            show_traceback(self, problem)
            return
        self._emit(self, result)

    def _emit(self, cmd, result):
        """The console's reading of a result: rendered predictions, a summary, or the plain text
        most commands already carry; everything else keeps the shared formatting."""
        if isinstance(result, dict):
            if "rendered" in result:
                if result.get("streamed"):
                    print()
                if result.get("rendered"):
                    self.poutput(result["rendered"])
                if result.get("status"):
                    self.poutput(f"({result['status']})")
                return
            if {"rows", "output"} <= set(result):
                self.poutput(f"{result.get('rows')} rows -> {result.get('output')}")
                self.poutput(format_summary(result.get("summary") or {}))
                return
            if set(result) == {"presentation"}:
                self.poutput(f"presentation: {result['presentation']}")
                return
            if set(result) == {"task"}:
                self.poutput(f"task: {result['task']}")
                return
            if "text" in result:
                self.poutput(result["text"])
                return
        emit_result(self, result)
