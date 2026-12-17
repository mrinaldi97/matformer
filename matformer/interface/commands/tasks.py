"""TaskCommands: one loaded model, driven from the CLI, the GUI, or a script."""
from __future__ import annotations

from contextlib import contextmanager
import gc
import json
from pathlib import Path
import sys
import threading
from typing import Any, Dict

from matformer.interface.commands.base import MatformerCommands, internal
from matformer.interface.commands.command_utils import opt_int, sweep_points_payload
from matformer.matformer_registry import registry
from matformer.utils.presentations.table import Table

ACTIVE: list = []  # every TaskCommands ever built, newest answers active_session()
CANCEL = threading.Event()
PAUSE = threading.Event()


class TaskStopped(Exception):
    """Raised inside the streamer to unwind a running generation."""


class TaskPaused(Exception):
    """Raised inside the streamer to pause a running generation while keeping KV state."""


def active_session():
    """Return the TaskSession of the most recent TaskCommands holding one."""
    for commands in reversed(ACTIVE):
        if commands._state.get("session") is not None:
            return commands._state["session"]
    raise RuntimeError("No model loaded: use task.load first.")


class ServerTaskHost:
    """Books and releases GPU leases for a loaded TaskSession on the server job queue."""

    def book(self, device, request: dict, force: bool = False):
        from matformer.interface.server import jobs
        from matformer.interface.server.jobs import Resources
        from matformer.utils.gpu import accelerator
        if not accelerator.is_accelerator_device(device):
            return None
        wanted = Resources(gpus=1, devices=(getattr(device, "index", None) or 0,))
        label = request.get("model") or Path(str((request.get("cfg") or ["session"])[-1])).stem or "session"
        return jobs.hold(wanted, str(label), "session", force=force)

    def release(self, lease):
        from matformer.interface.server import jobs
        jobs.unhold(lease)


def _make_streamer(
    s,
    ctx,
    *,
    base_ids=None,
    check_signals: bool = True,
    include_meta: bool = False,
    stdout_fallback: bool = False,
):
    if ctx is None and not stdout_fallback:
        return None
    dec = None
    if base_ids is not None:
        from matformer.tasks.session import StreamDecoder
        dec = StreamDecoder(s.tokenizer, base_ids, getattr(s.tokenizer.config, "eos_token_id", None))

    def _emit(next_tokens, step_idx):
        if check_signals:
            if CANCEL.is_set() or (ctx and ctx.is_cancelled()):
                raise TaskStopped()
            if PAUSE.is_set():
                raise TaskPaused()
        tok_id = int(next_tokens[0].item())
        if dec is not None:
            delta = dec.push(tok_id)
            if not delta:
                return
        else:
            try:
                delta = s.tokenizer.decode([tok_id])
            except Exception:
                delta = str(tok_id)
        if ctx is not None:
            payload = {"t": delta, "task": s.task_name}
            if include_meta:
                payload.update(token_id=tok_id, step=int(step_idx))
            ctx.emit("token", payload)
        elif stdout_fallback:
            sys.stdout.write(delta)
            sys.stdout.flush()

    return _emit


@registry.register_commands("task", description="A loaded model and its tasks")
class TaskCommands(MatformerCommands):
    namespace = "task"
    rpc_aliases = {"model.internals": "internals"}
    skip_methods = ("state_dict",)
    positionals = {
        "use": ("name",), "set": ("path", "value"), "feed": ("text",),
        "annotate": ("input",), "sweep": ("point",), "clear": (),
        "system": (), "template": (),
    }

    def __init__(self, host=None) -> None:
        super().__init__()
        self.host = host
        self._state: Dict[str, Any] = {"session": None, "configs": None, "source": None, "lease": None}
        self.last: Dict[str, Any] = {"rows": None, "task": None}
        self.busy: str = ""
        ACTIVE.append(self)

    @contextmanager
    def _busy(self, name: str):
        self.busy = name
        try:
            with self._lock:
                yield
        finally:
            self.busy = ""

    def _attach_step_candidates(self, s, out: dict) -> dict:
        cand_rows = s.task.step_candidates_rows() if hasattr(s.task, "step_candidates_rows") else None
        if cand_rows:
            self.last["rows"], self.last["task"] = cand_rows, s.task_name
            if hasattr(s, "cells"):
                out["cells"] = s.cells(cand_rows)
            else:
                from matformer.tasks.task import prediction_cells
                out["cells"] = prediction_cells(
                    cand_rows,
                    id2label=getattr(s.task, "id2label", None),
                    tokenizer=getattr(s.model, "tokenizer", None),
                )
            tcfg = getattr(s, "task_config", None) or getattr(s.task, "config", None)
            out["presentation"] = getattr(tcfg, "presentation", "probs")
        return out

    # ── the session ────────────────────────────────────────────────────────────────────────────
    @internal
    def session(self):
        if self._state["session"] is None:
            raise RuntimeError("No model loaded: use task.load first.")
        return self._state["session"]

    def types(self) -> list:
        """The task types registered in the framework (generation, evaluation, masking, ...)."""
        from matformer.tasks.session import TaskSession
        return TaskSession.task_types()

    def load(self, model: str = None, cfg: list = None, overrides: list = None,
             device: str = None, attention: str = None, tokenizer: str = None, task: str = None,
             presentation: str = None, force: bool = False, virtual: dict = None,
             sweep: str = None) -> dict:
        """Build a TaskSession from a model path, YAML configs, overrides, or virtual activation store."""
        import torch
        from matformer.tasks.session import TaskSession
        configs = TaskSession.resolve_configs(cfg, attention=attention, tokenizer=tokenizer,
                                              sweep=sweep, virtual=virtual)
        if virtual:
            model = None
        from matformer.utils.gpu import accelerator
        wanted = torch.device(device or accelerator.detect_device())
        with self._lock:
            self._release()
            self._state["lease"] = (
                self.host.book(wanted, {"model": model, "cfg": cfg or [], **(virtual or {})}, force=force)
                if self.host else None
            )
            try:
                with self._busy("load"):
                    session = TaskSession.load(
                        model=model, configs=configs, overrides=overrides,
                        device=wanted, task=task, presentation=presentation,
                    )
                    self._state.update(session=session, configs=session.configs, source=model)
            except Exception:
                if self.host:
                    self.host.release(self._state.pop("lease", None))
                raise
        self._announce()
        return self.state_dict()

    def unload(self) -> dict:
        """Drop the model: release the session, collect, and give the GPU memory back."""
        with self._lock:
            self._release()
        self._announce()
        return {"msg": "model unloaded"}

    @internal
    def attach(self, session, source: str = None) -> dict:
        """Adopt a session built elsewhere (run_task, a script) so the same commands drive it."""
        with self._lock:
            self._state.update(session=session, configs=session.configs, source=source or session.source)
        self._announce()
        return self.state_dict()

    def show(self, section: str = None) -> dict:
        """A readable description of the active task config, or of any config section."""
        return {"text": self.session().describe(section)}

    def reset(self) -> dict:
        """Reset the active task's in-memory state (the conversation, the accumulated run)."""
        s = self.session()
        s.task.reset()
        return {"text": f"{s.task_name} reset"}

    def state(self) -> dict:
        """What is loaded and which task is active, plus the configured task names."""
        return self.state_dict()

    @internal
    def state_dict(self) -> dict:
        s = self._state["session"]
        base = s.state_dict(base_configs=self._state["configs"]) if s is not None else {
            "loaded": False, "source": None, "task": None, "task_type": None,
            "tasks": [], "configured": [], "types": self.types(), "sweep": None,
            "sweeps": 0, "device": None, "edited_params": [],
            "chat_template": False, "chat_features": [],
        }
        base.update(
            source=self._state["source"],
            job=self._state["lease"].id if self._state.get("lease") else None,
            working=self.busy or None,
        )
        return base

    def _announce(self):
        if self.ctx:
            self.ctx.broadcast("task_state", self.state_dict())

    def _release(self):
        """Drop the loaded session, its GPU included. Caller holds the lock."""
        session = self._state["session"]
        if self.host:
            self.host.release(self._state.pop("lease", None))
        self._state["session"] = self._state["configs"] = self._state["source"] = None
        if session is not None and callable(getattr(session, "close", None)):
            session.close()
        del session
        gc.collect()
        if "torch" in sys.modules:
            sys.modules["torch"].cuda.empty_cache()

    # ── sweeps and tasks ───────────────────────────────────────────────────────────────────────
    def sweeps(self) -> dict:
        """The sweep the loaded configs declare: its points, their names, what each one changes."""
        with self._lock:
            base = self._state["configs"] or self.session().configs
            return sweep_points_payload(
                base.sweep_points(), compact=True,
                crosses_model=base.crosses_model(),
                active=base.active_sweep.name if base.active_sweep else None,
            )

    def sweep(self, point: str = None) -> dict:
        """Switch the session onto one point of its sweep, or back onto the plain configs."""
        with self._lock:
            result = self.session().apply_sweep(point, base_configs=self._state["configs"])
        self._announce()
        return result

    def use(self, name: str) -> dict:
        """Switch to a configured task or instantiate a new one from a task type."""
        with self._lock:
            result = {"task": self.session().use(name)}
        self._announce()
        return result

    def fields(self) -> dict:
        """Schema of the active task's config, values included."""
        return self.session().fields_schema()

    def present(self, mode: str = None) -> dict:
        """How predictions are shown: read it, or set probs/argmax/full."""
        from matformer.tasks.task import PRESENTATIONS
        if mode is None:
            return {"presentation": getattr(self.session().task_config, "presentation", None)}
        if mode not in PRESENTATIONS:
            raise ValueError(f"presentation must be one of {', '.join(PRESENTATIONS)}")
        with self._lock:
            self.session().configure("presentation", mode)
        return {"presentation": mode}

    def set(self, path: str, value=None) -> dict:
        """Change one parameter on the active task or config path."""
        value = "null" if value is None else (value if isinstance(value, str) else json.dumps(value))
        with self._lock:
            self.session().configure(path, value)
        return {"msg": f"{path} = {value}"}

    # ── running ─────────────────────────────────────────────────────────────────────────────────
    def feed(self, text: str, stream: bool = None, save: bool = False,
             all_token_probs: bool = None, start_paused: bool = False) -> dict:
        """Run one text through the active task (streaming tokens or returning prediction cells)."""
        s = self.session()
        if start_paused:
            return {
                **self.step(prompt=text, n_tokens=0),
                "rendered": "",
                "status": "paused at step 0 (ready for Step +1 / Step +5 / Resume)",
                "reason": "paused",
                "streamed": False,
                "presentation": getattr(s.task_config, "presentation", "probs"),
                "used_chat_template": bool(getattr(s.task, "chat_mode", False)),
                "chat_prompt": getattr(s.task, "rendered_prompt", None),
            }
        if all_token_probs is not None and hasattr(s.task_config, "all_token_probs"):
            if bool(all_token_probs) != bool(s.task_config.all_token_probs):
                with self._lock:
                    s.configure("all_token_probs", "true" if all_token_probs else "false")
        stream = bool(stream) if stream is not None else s.wants_stream
        CANCEL.clear()
        PAUSE.clear()
        batch = s.batch_for(text)
        streamer = (
            _make_streamer(s, self.ctx, base_ids=batch.pad().pad_right().tensor[0].tolist(), stdout_fallback=True)
            if stream else None
        )
        try:
            with self._busy("feed"):
                rows = s.feed(text, stream=stream, save=save, streamer=streamer, batch=batch)
        except TaskPaused:
            PAUSE.clear()
            st = s.generation_state()
            return {
                **st, "reason": "paused", "paused": True, "streamed": bool(stream),
                "status": f"paused at step {st.get('step', 0)} (use Step +1 or Resume)",
            }
        except TaskStopped:
            return {"reason": "stopped", "status": s.status()}
        self.last["rows"], self.last["task"] = rows, s.task_name
        return s.present_rows(rows, stream=bool(stream))

    def stop(self) -> dict:
        """Interrupt the running generation at the next token."""
        CANCEL.set()
        if self.ctx:
            self.ctx.stop()
        return {"msg": "stop requested"}

    def step(self, prompt: str = None, n_tokens: int = 1, max_new_tokens: int = None,
             temperature: float = None, top_k: int = None, top_p: float = None,
             do_sample: bool = None, stream: bool = False, start_paused: bool = False) -> dict:
        """Start a step-by-step generation (if prompt is given) or advance the active one by n_tokens."""
        s = self.session()
        prompt_arg = prompt if (prompt is not None and str(prompt) != "") else None
        steps = 0 if start_paused else int(n_tokens)
        overrides = {
            k: v for k, v in (
                ("max_new_tokens", max_new_tokens), ("temperature", temperature),
                ("top_k", top_k), ("top_p", top_p), ("do_sample", do_sample),
            ) if v is not None
        }
        streamer = _make_streamer(s, self.ctx, check_signals=False, include_meta=True) if stream else None
        with self._busy("step"):
            out = s.step(prompt=prompt_arg, n_tokens=steps, stream=bool(stream), streamer=streamer, **overrides)
            return self._attach_step_candidates(s, out)

    def start_paused(self, prompt: str, **overrides) -> dict:
        """Start a step-by-step generation paused at step 0 without emitting tokens."""
        return self.step(prompt=prompt, n_tokens=0, **overrides)

    def pause(self) -> dict:
        """Pause the active generation without discarding KV state so Resume / Step can continue."""
        PAUSE.set()
        with self._lock:
            PAUSE.clear()
            return self.session().pause()

    def resume(self, n_tokens: int = None, stream: bool = False) -> dict:
        """Resume a paused generation until finished (or for n_tokens steps)."""
        s = self.session()
        CANCEL.clear()
        PAUSE.clear()
        gen_st = getattr(s.task, "gen_state", None)
        base_ids = gen_st.current_ids[0].tolist() if (gen_st is not None and gen_st.current_ids.numel()) else []
        streamer = _make_streamer(s, self.ctx, base_ids=base_ids, include_meta=True) if stream else None
        try:
            with self._busy("resume"):
                out = s.resume(n_tokens=n_tokens, stream=bool(stream), streamer=streamer)
                out["streamed"] = bool(stream)
                out["reason"] = "done" if out.get("finished") else "paused"
                return self._attach_step_candidates(s, out)
        except TaskPaused:
            PAUSE.clear()
            return {**s.pause(), "reason": "paused", "streamed": bool(stream)}
        except TaskStopped:
            st = s.stop_generation() if hasattr(s, "stop_generation") else s.generation_state()
            return {**st, "reason": "stopped", "streamed": bool(stream)}

    def generation_state(self) -> dict:
        """Inspect the active step-by-step generation state (step, tokens, paused, finished, top-k)."""
        with self._lock:
            return self.session().generation_state()

    def run(self) -> dict:
        """Run the whole task over its dataset (batch mode) and return the summary."""
        from matformer.tasks.session import _json_safe_summary, format_summary
        with self._busy("run"):
            s = self.session()
            summary = _json_safe_summary(s.run(), getattr(s.model, "tokenizer", None))
        return {"summary": summary, "text": format_summary(summary)}

    def run_dataset(self, input: str = None, column: str = "text", label: str = None,
                    limit: int = None, batch_size: int = None, dataset: str = None,
                    per_token_stats: bool = False) -> dict:
        """Run the active task over an input file/MDAT and return only the summary (with progress)."""
        from matformer.tasks.session import format_summary
        if not input:
            return self.run()
        s = self.session()
        CANCEL.clear()
        ctx = self.ctx

        def on_progress(done, total, rows):
            if ctx:
                pct = (100.0 * done / total) if (total and total > 0) else None
                ctx.emit("task_progress", {"task": s.task_name, "done": done, "total": total,
                                           "rows": rows, "percent": pct, "finished": False})

        def cancelled():
            return CANCEL.is_set() or bool(ctx and ctx.is_cancelled())

        try:
            with self._busy("run_dataset"):
                res = s.run_dataset(
                    input, column=column or "text", label=label or None,
                    limit=opt_int(limit), batch_size=opt_int(batch_size),
                    mdat_dataset=dataset or None, per_token_stats=bool(per_token_stats),
                    progress_cb=on_progress, cancel_check=cancelled,
                )
        finally:
            if ctx:
                ctx.emit("task_progress", {"task": s.task_name, "finished": True})
        summary = res.get("summary") or {}
        return {
            "rows": res.get("rows", 0), "batches": res.get("batches", 0),
            "cancelled": bool(res.get("cancelled", False)),
            "summary": summary, "text": format_summary(summary),
        }

    def annotate(self, input: str, output: str = None, column: str = "text", label: str = None,
                 limit: int = None, batch_size: int = None, format: str = None,
                 keys_only: bool = False, dataset: str = None, chat: dict = None) -> dict:
        """Annotate a jsonl/csv file or mdat with the active task (see the console's annotate)."""
        with self._busy("annotate"):
            summary = self.session().annotate(
                input, output_path=output, column=column, label=label, limit=limit,
                batch_size=batch_size, output_format=format, keys_only=keys_only,
                mdat_dataset=dataset, chat=chat,
            )
        return {"output": summary.pop("output", None), "rows": summary.pop("rows", None), "summary": summary}

    def probs(self, index: int = 0, top: int = 50) -> dict:
        """Full probability distribution and stats for one predicted position."""
        res = self.session().probs(index=index, top=top, rows=self.last.get("rows"))
        return {"distribution": Table(["class", "prob"], res["distribution"]), "stats": res["stats"]}

    def details(self) -> Table:
        """Per-position table of tokens, predictions, probabilities, and runner-up candidates."""
        rows = self.session().details(rows=self.last.get("rows"))
        return Table(["position", "token", "prediction", "probability", "candidates"], rows)

    def info(self) -> dict:
        """The console's model info: model, tokenizer, memory and stats, as text."""
        return {"text": self.session().model_info()}

    def status(self) -> dict:
        """Current session status text and task stats report."""
        s = self.session()
        return {"text": s.status(), "stats": s.stats.report()}

    def internals(self) -> Table:
        """Loaded model internals: runtime, backbone, plugins, cache, and attention backend."""
        return Table(["what", "name", "detail"], self.session().internals())

    def chat(self, use: bool = None, system: str = None, options: dict = None) -> dict:
        """Read or update the active task's chat template state (use, system, options)."""
        return self.session().chat(use=use, system=system, options=options)

    def clear(self) -> dict:
        """Clear the active task's conversation or generation context."""
        task = self.session().task
        if hasattr(task, "ensure_began"):
            task.ensure_began()
        return {"text": getattr(task, "clear", lambda: "")() or ""}

    def context(self) -> dict:
        """Show the active task's current conversation or generation context."""
        return {"text": self._for_task("show_context", "the '{}' task has no context")}

    def system(self, text: str = "") -> dict:
        """Set the system prompt on the active task."""
        with self._lock:
            return {"text": self._for_task("set_system_prompt", "the '{}' task takes no system prompt", (text,))}

    def template(self, text: str = "") -> dict:
        """Set the chat template on the active task."""
        with self._lock:
            return {"text": self._for_task("set_chat_template", "the '{}' task takes no chat template", (text,))}

    @internal
    def _for_task(self, method: str, missing: str, args=()) -> str:
        task = self.session().task
        handler = getattr(task, method, None)
        if handler is None:
            return missing.format(self.session().task_name)
        if hasattr(task, "ensure_began"):
            task.ensure_began()
        return handler(*args) or ""

    # ── queueing ────────────────────────────────────────────────────────────────────────────────
    def enqueue(self, mode: str = "annotate", name: str = None, project: str = None, **spec) -> dict:
        """Queue a standalone task job (modes: run, annotate, text) tracked via jobs.log."""
        from matformer.interface.server import jobs
        job = jobs.submit_task({**spec, "mode": mode}, name=name, project=project)
        return {"job": job.id, "name": job.name, "mode": mode}
