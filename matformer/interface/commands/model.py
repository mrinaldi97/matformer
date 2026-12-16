# matformer/interface/commands/model.py
"""Thin command facade over the process's loaded TaskSession model."""
from __future__ import annotations

from matformer.interface.commands.base import MatformerCommands
from matformer.interface.commands.command_utils import (
    active_model,
    active_session_states as states,
    active_task_commands as commands,
    parse_bool,
    resolve_path_str,
)
from matformer.matformer_registry import registry


@registry.register_commands("model", description="The model loaded in this process")
class ModelCommands(MatformerCommands):
    namespace = "model"

    def loaded(self) -> dict:
        """Whether a model is loaded, and where it runs."""
        found = commands(create=False)
        if found is None:
            return {"loaded": False}
        state = found.state()
        return {key: state[key] for key in ("loaded", "source", "device", "task", "job")}

    def state(self) -> dict:
        """Everything about the loaded session: task, tasks, sweep, device, lease, chat template."""
        found = commands(create=False)
        return found.state() if found else {"loaded": False, "source": None, "device": None}

    def status(self) -> dict:
        """What the model is doing right now: busy state, task status, and last stats."""
        found = commands(create=False)
        if found is None or found._state.get("session") is None:
            return {"loaded": False, "working": None}
        session = found.session()
        return {**found.state(), "working": found.busy or None,
                "task_status": session.task.status, "stats": session.stats.report()}

    def instances(self) -> dict:
        """Every loaded session in this process, as the queue sees live models."""
        return {"models": states()}

    def load(self, model: str = None, cfg: list = None, overrides: list = None,
             device: str = None, attention: str = None, tokenizer: str = None, task: str = None,
             presentation: str = None, force: bool = False, virtual: dict = None,
             sweep: str = None) -> dict:
        """Load a model, reusing the task loader, GPU booking, and session."""
        return commands().load(model=model, cfg=cfg, overrides=overrides, device=device,
                               attention=attention, tokenizer=tokenizer, task=task,
                               presentation=presentation, force=force, virtual=virtual,
                               sweep=sweep)

    def unload(self) -> dict:
        """Drop the loaded model and give its GPU lease back."""
        return commands().unload()

    def forward(self, text: str = None, ids: list = None) -> dict:
        """Run one raw forward pass on `text` or `ids` and return an output summary."""
        found = commands(create=False)
        if found is None or found._state.get("session") is None:
            raise RuntimeError("No model loaded: use model.load first.")
        with found._busy("forward"):
            return found.session().forward(text=text, ids=ids)

    def save(self, path: str, merge_parametrizations: bool = False) -> dict:
        """Save the loaded model as a standalone `.ckpt` (optionally merging active parametrizations)."""
        out = active_model().save_checkpoint(
            resolve_path_str(self, path, write=True),
            merge_parametrizations=parse_bool(merge_parametrizations),
        )
        return {"path": out, "merged": parse_bool(merge_parametrizations), "msg": f"saved model -> {out}"}
