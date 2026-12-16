# matformer/interface/commands/wizard.py
"""Wizard commands: definitions are TOML files, execution is the framework's own job queue.

The GUI (or any other renderer) asks for a schema, sends answers, sees a summary and submits.
Nothing about training, MDAT or annotation is reimplemented here: config-producing wizards write
the YAML assembled by the engine and dispatch to the framework's job queue.
"""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from pathlib import Path

from matformer import wizards
from matformer.interface.commands.base import MatformerCommands
from matformer.interface.commands.command_utils import (
    active_model,
    active_task_commands,
    config_home_dir,
    is_server_mode,
    opt_int,
    resolve_path,
    resolve_path_str,
    write_text_file,
)
from matformer.matformer_registry import registry
from matformer.wizards.engine import (
    check_resolved,
    materialize_files,
    parse_string_list,
    write_wizard_yaml,
)

_DATA_VARIANT_LABELS = {
    "lazy": ("Files (lazy)", "JSONL, CSV, CoNLL, or HuggingFace stream."),
    "mdat": ("MDAT container", "Pretokenized view of an MDAT container."),
    "generative": ("Generative rules", "Prolog or Python rule-based dataset generator."),
}
_DATA_VARIANT_ORDER = ("lazy", "mdat", "generative")

_MDAT_QUERIES = {
    "mdat.datasets": lambda ds: list(ds.list_submdat()),
    "mdat.strategies": lambda ds: list(ds.list_strategies()),
    "mdat.views": lambda ds: list(ds.list_views()),
    "mdat.transforms": lambda ds: [t["name"] for t in ds.list_transform_fns()],
}


@contextmanager
def _open_mdat_ro(path: str, *, catalog_only: bool = True):
    from matformer.data.mdat.container import MDatContainer
    ds = None
    if catalog_only:
        try:
            ds = MDatContainer.load_catalog(str(path), readonly=True)
        except Exception:
            pass
    if ds is None:
        ds = MDatContainer.load_dataset(str(path), readonly=True)
    try:
        yield ds
    finally:
        try:
            ds.close()
        except Exception:
            pass


def _query_mdat(path: str, source: str) -> list:
    with _open_mdat_ro(path, catalog_only=True) as ds:
        return _MDAT_QUERIES[source](ds)


def _row_columns(rows) -> list[str]:
    return list(dict.fromkeys(
        str(k).strip() for r in rows if isinstance(r, dict) for k in r if str(k).strip()
    ))


def _generative_var_fields(values: dict) -> list[dict]:
    from matformer.data.generative_dataset import inspect_generative_script
    raw_prog = str(values.get("data.program") or "").strip()
    raw_path = str(values.get("data.gen_example") or values.get("data.data_root") or "").strip()
    if not raw_prog and not raw_path:
        return []
    try:
        info = inspect_generative_script(program=raw_prog or None, path=raw_path or None)
    except (FileNotFoundError, OSError, ValueError):
        return []
    return [
        {**f, "name": f"data.variables.{f['name']}", "when": {"field": "data_kind", "is": "generative"},
         "advanced": False, "section": f.get("section") or "Generator options (@var)"}
        for f in (info.get("fields") or [])
    ]


# ── Runtime options & dynamic field provider ──────────────────────────────────────────────────
def _provider(source: str, answers: dict, field: dict):
    if source == "generative.vars":
        return _generative_var_fields(answers)
    if source in _MDAT_QUERIES:
        container = answers.get("container") or answers.get("path") or answers.get("data.data_root")
        if not container:
            return []
        try:
            return _query_mdat(str(container), source)
        except Exception:
            return []
    if source == "generative.examples":
        from matformer.data.generative_dataset import list_generative_examples
        return [{"value": "", "label": "(custom path or inline program)", "doc": ""}] + [
            {"value": ex["path"], "label": f"{ex['name']} - {ex['title']}",
             "doc": ex.get("description") or ""}
            for ex in list_generative_examples()
        ]
    if source == "model.sockets":
        model = active_model(required=False)
        return sorted(model.find_socket("*").keys()) if model is not None else []
    if source.startswith("registry."):
        category = source.split(".", 1)[1]
        info = registry.get_registry_info(include_implementations=False).get(category, {})
        variants = sorted((info.get("variants") or {}).keys())
        if category == "data":
            ordered = ([v for v in _DATA_VARIANT_ORDER if v in variants]
                       + [v for v in variants if v not in _DATA_VARIANT_ORDER])
            return ([{"value": v, "label": _DATA_VARIANT_LABELS[v][0], "doc": _DATA_VARIANT_LABELS[v][1]}
                     if v in _DATA_VARIANT_LABELS else {"value": v, "label": v}
                     for v in ordered])
        return variants
    return []


def _schema(wizard, answers):
    return wizards.schema(wizard, answers, provider=_provider)


def _wizard_config_dir() -> Path:
    folder = config_home_dir() / "wizards"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


@registry.register_commands("wizard", description="Guided config and job builders")
class WizardCommands(MatformerCommands):
    namespace = "wizard"
    views = {
        "list": {"columns": ["id", "category", "title", "steps"], "empty": "no wizards"},
        "categories": {
            "columns": ["category", "count",
                        ("wizards", lambda r: ", ".join(w["id"] for w in (r.get("wizards") or [])))],
            "empty": "no wizard categories",
        },
    }

    def list(self, category: str = None) -> list:
        """Every wizard definition: id, title, description, category and step count."""
        return wizards.catalog(category=category)

    def categories(self) -> list:
        """Wizard definitions grouped by category in display order."""
        return wizards.categories()

    def context(self) -> dict:
        """What a wizard may prefill: the model currently loaded on this server, when there is one."""
        tc = active_task_commands(create=False)
        session = tc._state.get("session") if tc is not None else None
        if session is not None:
            return {"model": tc._state["source"], "loaded": True,
                    "task": session.task_name, "tasks": list(session.configs.task.list_configs())}
        return {"model": None, "loaded": False, "task": None, "tasks": []}

    def schema(self, id: str, answers: dict = None) -> dict:
        """Visible steps and fields for the current answers."""
        return _schema(wizards.load(id), answers or {})

    def plan(self, id: str, answers: dict = None) -> dict:
        """Validate answers and describe the work without queuing anything."""
        return wizards.plan(wizards.load(id), answers or {})

    def next(self, id: str, step_id: str = None, answers: dict = None) -> dict:
        """Validate the current step (including required_when rules) before advancing."""
        answers = dict(answers or {})
        wizard = wizards.load(id)
        errors = (wizards.validate_step(wizard, step_id, answers)
                  if step_id else wizards.validate(wizard, answers))
        if errors:
            raise ValueError("; ".join(errors))
        sch = _schema(wizard, answers)
        step_ids = [s["id"] for s in sch.get("steps") or []]
        next_step = None
        if step_id and step_id in step_ids:
            idx = step_ids.index(step_id) + 1
            if idx < len(step_ids):
                next_step = step_ids[idx]
        return {"ok": True, "next_step": next_step, "done": next_step is None, "schema": sch}

    def mdat_strategies(self, path: str) -> dict:
        """Open an MDAT or container read-only and list its registered pretokenization strategies."""
        resolved = resolve_path_str(self, path)
        if not resolved:
            raise ValueError("wizard.mdat_strategies needs a container or MDAT path")
        strategies = _query_mdat(resolved, "mdat.strategies")
        return {"options": strategies, "has_tokens": bool(strategies)}

    def mdat_transforms(self, path: str) -> dict:
        """Open an MDAT or container read-only and list its registered transform functions."""
        resolved = resolve_path_str(self, path)
        if not resolved:
            raise ValueError("wizard.mdat_transforms needs a container or MDAT path")
        return {"options": _query_mdat(resolved, "mdat.transforms")}

    def _sample_generative(self, *, example: str = "", path: str = "", program: str = "",
                           engine: str = "", entry: str = "", variables=None, n: int = 16):
        from matformer.data.generative_dataset import GenerativeDataset, inspect_generative_script
        from matformer.dataclasses.data_dataclasses import GenerativeDataModuleConfig

        raw_prog = str(program or "").strip()
        chosen_path = str(example or path or "").strip()
        if not raw_prog and not chosen_path:
            raise ValueError("Pick an example, enter a .pl/.py path, or supply an inline program first.")
        cand = resolve_path_str(self, chosen_path) if (not raw_prog and chosen_path) else None
        isolated = is_server_mode(self)
        info = inspect_generative_script(
            engine=engine or "prolog", program=raw_prog or None, path=chosen_path or None,
            isolated=isolated, candidate_path=cand,
        )
        eff_entry = str(entry or "").strip() or info.get("entry") or "generate"
        parsed_vars = dict(info.get("defaults") or {})
        if isinstance(variables, str) and variables.strip():
            try:
                extra_v = json.loads(variables)
                if isinstance(extra_v, dict):
                    parsed_vars.update(extra_v)
            except json.JSONDecodeError:
                pass
        elif isinstance(variables, dict):
            parsed_vars.update(variables)
        cfg = GenerativeDataModuleConfig(
            data_root=info["path"] if not raw_prog else "", program=raw_prog or None,
            engine=info["engine"], entry=eff_entry, num_samples=max(1, int(n)),
            seed=42, variables=parsed_vars, tokenize=False,
        )
        rows = GenerativeDataset(cfg).sample(max(1, int(n)), isolated=isolated)
        return info["path"], info["engine"], eff_entry, info, parsed_vars, info, rows

    def generative_inspect(self, example: str = "", path: str = "", program: str = "",
                           engine: str = "", entry: str = "", variables=None) -> dict:
        """Inspect a generative script/program: discover @var defaults, columns, labels, and pack/env warnings."""
        resolved_path, eng, eff_entry, schema, _parsed_vars, deps, rows = self._sample_generative(
            example=example, path=path, program=program, engine=engine, entry=entry,
            variables=variables, n=16,
        )
        cols = _row_columns(rows)
        values: dict = {"data.engine": eng, "data.entry": eff_entry}
        if resolved_path:
            values["data.data_root"] = resolved_path
        for k, v in (schema.get("defaults") or {}).items():
            values[f"data.variables.{k}"] = v
        label_info = ""
        if "label" in cols:
            values["data.label_column"] = "label"
            labels = [r.get("label") for r in rows if isinstance(r, dict) and r.get("label") is not None]
            uniq = sorted({str(x) for x in labels})
            if uniq and all(isinstance(x, (int, str)) and not isinstance(x, bool) for x in labels) and len(uniq) <= 32:
                values["num_classes"] = values["model.num_classes"] = len(uniq)
                label_info = f", detected {len(uniq)} label class(es)"
        n_vars = len(schema.get("fields") or [])
        msg = f"Discovered {n_vars} @var control(s), columns={cols}{label_info}"
        warnings = deps.get("warnings") or []
        if warnings:
            msg += f" ({len(warnings)} dependency warning(s))"
        return {"values": values, "options": cols, "refresh_schema": True, "msg": msg, "warnings": warnings}

    def dataset_columns(self, path: str = "", data_type: str = "lazy", dataset: str = None,
                        example: str = "", program: str = "", engine: str = "",
                        entry: str = "", variables=None) -> dict:
        """Inspect header/first rows of a lazy file, MDAT, or generative script to list available columns."""
        dtype = str(data_type or "lazy").strip().lower()
        if dtype == "generative" or str(path or "").lower().endswith((".pl", ".py")):
            rows = self._sample_generative(
                example=example, path=path, program=program, engine=engine, entry=entry,
                variables=variables, n=8,
            )[-1]
            return {"options": _row_columns(rows)}
        resolved = resolve_path_str(self, path)
        if not resolved:
            raise ValueError("wizard.dataset_columns needs a dataset path")
        target = Path(resolved)
        if dtype == "mdat" or (target.is_dir() and ((target / "mdat.db").is_file() or (target / "metadata.db").is_file())):
            with _open_mdat_ro(resolved, catalog_only=False) as ds:
                return {"options": ds.inspect_columns(dataset=dataset)}
        from matformer.data.lazy_dataset import LazyIterableDataset
        return {"options": LazyIterableDataset.inspect_file_columns(target)}

    def save_yaml(self, id: str, answers: dict = None, path: str = None) -> dict:
        """Write the YAML generated by a config-based wizard to disk and return its path."""
        plan = wizards.plan(wizards.load(id), dict(answers or {}))
        text = plan.get("yaml")
        if not text:
            raise ValueError(f"wizard '{id}' does not generate a YAML config")
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", (plan.get("name") or id).strip()).strip("-") or id
        target = (resolve_path(self, path, write=True) if (path and str(path).strip())
                  else _wizard_config_dir() / f"{stem}.yaml")
        write_text_file(target, text)
        return {"path": str(target)}

    def submit(self, id: str, answers: dict = None) -> dict:
        """Execute the wizard and attach wizard_id/wizard_answers to the queued job request."""
        answers = dict(answers or {})
        wizard = wizards.load(id)
        errors = wizards.validate(wizard, answers)
        if errors:
            raise ValueError("; ".join(errors))
        action = wizards.action(wizard, answers)
        check_resolved(action)
        kind = action.get("kind")
        handlers = {
            "train": self._submit_train,
            "mdat": self._submit_mdat,
            "annotate": self._submit_annotate,
            "collect": self._submit_collect,
            "contrastive": self._submit_contrastive,
            "word_embeddings": self._submit_word_embeddings,
            "eval": self._submit_eval,
            "batch_project": self._submit_batch_project,
            "top_activating": self._submit_top_activating,
        }
        if kind not in handlers:
            raise ValueError(f"unknown wizard action '{kind}'")
        return handlers[kind](wizard, answers, action)

    def _submit_config_task(self, wizard, answers, action, *, kind: str, name: str, fallback: str,
                            task: str, project: str, document: dict | None = None,
                            spec_extra: dict | None = None, result_extra: dict | None = None) -> dict:
        from matformer.interface.server import jobs
        doc = wizards.config_document(wizard, answers) if document is None else document
        path = write_wizard_yaml(name, fallback, doc, _wizard_config_dir())
        extra_cfg = action.get("cfg") or []
        extra_cfg = [extra_cfg] if isinstance(extra_cfg, str) else list(extra_cfg)
        spec = {
            "mode": "run", "cfg": [str(path), *extra_cfg],
            "model": action.get("model") or None, "device": action.get("device") or None,
            "task": task, **(spec_extra or {}),
        }
        job = jobs.submit_task(spec, name=name, project=project,
                               wizard_id=wizard["id"], wizard_answers=dict(answers))
        return {"kind": kind, "run": job.id, "config": str(path), **(result_extra or {})}

    def _submit_train(self, wizard, answers, action):
        from matformer.interface.server import jobs
        plan = wizards.plan(wizard, answers)
        name = str(action.get("name") or plan.get("name") or "training")
        path = write_wizard_yaml(name, "training", plan["config"], _wizard_config_dir())
        options = {k: v for k, v in (action.get("options") or {}).items() if v not in (None, "", [], {})}
        if options.get("device") == "auto":
            options.pop("device", None)
        params = {
            "config": [str(path)], "name": name,
            "project": action.get("project") or plan.get("project") or "wizard",
            "options": {}, "wizard_id": wizard["id"], "wizard_answers": dict(answers),
            **{k: options[k] for k in ("device", "gpus", "save_model", "save_plugins") if k in options},
        }
        queued = jobs.submit_training(params)
        return {"kind": "train", "run": queued["run"], "jobs": queued["jobs"], "config": str(path),
                "name": name, "project": params["project"]}

    def _submit_mdat(self, wizard, answers, action):
        from matformer.interface.server import jobs
        files = materialize_files(action)
        action = wizards.substitute(action, {"files": files}) if files else action
        check_resolved(action)
        commands = [{"cmd": one["cmd"], "args": {k: v for k, v in (one.get("args") or {}).items() if v not in (None, "", [], {})}}
                    for one in action.get("commands") or [] if one.get("cmd")]
        if not commands:
            raise ValueError("this wizard produced no MDAT operation")
        container = action.get("container")
        req = {**action, "wizard_id": wizard["id"], "wizard_answers": dict(answers)}
        job = jobs.enqueue("mdat", action.get("name") or commands[0]["cmd"], "mdat",
                           {"container": container, "readonly": False,
                            "open": bool(action.get("open", True)), "commands": commands},
                           "matformer.interface.commands.mdat:execute", request=req)
        return {"kind": "mdat", "run": job.id, "container": container,
                "files": {k: str(v) for k, v in files.items()}}

    def _submit_collect(self, wizard, answers, action):
        output_mode = str(action.get("output_mode") or "both").strip().lower()
        if output_mode not in ("activations", "both", "vectors"):
            raise ValueError(f"unknown collect output_mode '{output_mode}'")
        save_activations = output_mode in ("activations", "both")
        save_vectors = output_mode in ("vectors", "both")
        store = dict(action.get("store") or {})
        vectorize = {k: v for k, v in (action.get("vectorize") or {}).items() if v not in (None, "", [], {})}
        vectorize["enabled"] = save_vectors
        if save_activations and not store.get("filename"):
            raise ValueError("collect needs an activation store filename")
        if save_vectors and not vectorize.get("filename"):
            raise ValueError("collect needs a vector store filename")
        spec_extra = {"label_key": action.get("label_key") or "label", "vectorize": vectorize}
        if save_activations:
            spec_extra["collect_store"] = store
        return self._submit_config_task(
            wizard, answers, action, kind="collect", name=str(action.get("name") or "collect"),
            fallback="collect", task="forward", project="collect", spec_extra=spec_extra,
            result_extra={"output_mode": output_mode, "store": store if save_activations else None,
                          "vectorize": vectorize},
        )

    def _submit_annotate(self, wizard, answers, action):
        from matformer.interface.server import jobs
        allowed = {
            "model", "cfg", "device", "task", "input", "output", "format",
            "keys_only", "limit", "batch_size", "dataset", "column", "label",
            "max_new_tokens", "temperature", "use_chat_template", "chat_column",
            "role_column", "system_prompt", "prompt_prefix", "add_generation_prompt",
            "continue_final_message", "chat_options", "store_template_in_input_ids",
        }
        spec = {k: v for k, v in action.items() if k in allowed and v not in (None, "", 0, False)}
        spec.setdefault("format", "jsonl")
        spec.setdefault("mode", "annotate")
        name = Path(str(action.get("input") or "annotation")).stem or "annotation"
        job = jobs.submit_task(spec, name=name, project="annotate",
                               wizard_id=wizard["id"], wizard_answers=dict(answers))
        return {"kind": "annotate", "run": job.id, "spec": spec}

    def _submit_contrastive(self, _wizard, _answers, action):
        from matformer.interface.commands.vectors import VectorCommands
        mode = action.get("mode") or "prompts"
        kwargs = {
            "name": action.get("name"), "address": action.get("address"),
            "pool": action.get("pool") or "mean",
            "alpha": float(action.get("alpha") if action.get("alpha") not in (None, "") else 1.0),
            "normalize": bool(action.get("normalize", True)),
            "description": action.get("description") or "",
            "apply": bool(action.get("apply", False)),
            "store": dict(action.get("store") or {}),
        }
        if mode == "store":
            kwargs.update(source_store=dict(action.get("source_store") or {}),
                          positive_label=action.get("positive_label"),
                          negative_label=action.get("negative_label"),
                          label_key=action.get("label_key") or "label")
            if opt_int(action.get("limit")) is not None:
                kwargs["limit"] = int(action["limit"])
        elif mode == "dataset":
            kwargs["dataset_path"] = action.get("dataset_path")
            if (action.get("dataset_layout") or "paired") == "labelled":
                kwargs.update(text_column=action.get("text_column") or "text",
                              label_column=action.get("label_column") or "label",
                              positive_label=action.get("dataset_positive_label"),
                              negative_label=action.get("dataset_negative_label"))
            else:
                kwargs.update(positive_column=action.get("positive_column") or "positive",
                              negative_column=action.get("negative_column") or "negative")
            if opt_int(action.get("dataset_limit")) is not None:
                kwargs["limit"] = int(action["dataset_limit"])
        else:
            kwargs.update(positive_texts=action.get("positive_texts"),
                          negative_texts=action.get("negative_texts"))
        vc = VectorCommands()
        with vc.use_context(self.ctx):
            return {"kind": "contrastive", **vc.contrastive(**kwargs)}

    def _submit_word_embeddings(self, wizard, answers, action):
        vector_file = str(action.get("vector_file") or "").strip()
        if not vector_file:
            raise ValueError("word_embeddings needs a vector store path")
        vectorize = {k: v for k, v in {
            "enabled": True, "filename": vector_file,
            "backend": action.get("vector_backend") or "lmdb",
            "databank": action.get("vector_databank") or "vectors",
            "kind": "embedding", "pool": "in_context",
            "sub_pool": action.get("pool") or "mean",
            "case_sensitive": bool(action.get("case_sensitive", False)),
            "normalize": bool(action.get("normalize", True)),
            "limit": action.get("limit"),
        }.items() if v not in (None, "", [], {})}
        if (action.get("extraction_mode") or "columns") == "dictionary":
            vectorize["target_words"] = parse_string_list(action.get("target_words"))
        else:
            for col_key in ("pooling_column", "lemma_column"):
                if action.get(col_key):
                    vectorize[col_key] = action[col_key]
        return self._submit_config_task(
            wizard, answers, action, kind="word_embeddings",
            name=str(action.get("name") or "word-embeddings"), fallback="word-embeddings",
            task="forward", project="word_embeddings",
            spec_extra={"label_key": action.get("lemma_column") or action.get("pooling_column") or "label",
                        "vectorize": vectorize},
            result_extra={"vectorize": vectorize},
        )

    def _submit_eval(self, wizard, answers, action):
        document = wizards.config_document(wizard, answers)
        for p in document.get("plugin") or []:
            if isinstance(p, dict) and p.get("name") == "probe_classifier" and p.get("path"):
                p["path"] = resolve_path_str(self, p["path"]) or p["path"]
        task_type = action.get("task_type") or "evaluation"
        return self._submit_config_task(
            wizard, answers, action, kind="eval",
            name=str(action.get("name") or f"eval-{task_type}"), fallback="eval",
            task=task_type, project="eval", document=document,
            result_extra={"task": task_type},
        )

    def _submit_batch_project(self, _wizard, _answers, action):
        from matformer.interface.commands.vectors import StoreCommands
        sc = StoreCommands()
        with sc.use_context(self.ctx):
            result = sc.batch_project(
                path=action.get("store_path") or "", backend=action.get("backend") or "lmdb",
                databank=action.get("databank") or "activations", addresses=action.get("addresses") or "*",
                methods=action.get("methods") or "pca", dims=action.get("dims") or "2",
                poolings=action.get("poolings") or "mean", output_dir=action.get("output_dir") or "",
                export_mode=action.get("export_mode") or "both", fmt=action.get("fmt") or "png",
                dpi=int(action.get("dpi") or 200), width_cm=float(action.get("width_cm") or 19.0),
                height_cm=float(action.get("height_cm") or 11.5), color_by=action.get("color_by") or None,
                normalize=bool(action.get("normalize", False)), limit=opt_int(action.get("limit")),
                as_job=True,
            )
        return {"kind": "batch_project", "run": result.get("id"), **result}

    def _submit_top_activating(self, _wizard, _answers, action):
        from matformer.interface.commands.vectors import StoreCommands
        tmode = action.get("target_mode") or "channel"
        common = {
            "score_mode": action.get("score_mode") or "max",
            "k": int(action.get("k") or 20), "bottom_k": int(action.get("bottom_k") or 0),
        }
        if tmode == "vector":
            common.update(vector_store=action.get("vector_store") or "", vector_name=action.get("vector_name"))
        elif tmode == "sae":
            common["latent"] = int(action.get("latent") or 0)
            if action.get("sae_path"):
                common["sae_path"] = action["sae_path"]
        else:
            common["channel"] = int(action.get("channel") or 0)
        sc = StoreCommands()
        with sc.use_context(self.ctx):
            if (action.get("source_mode") or "store") == "live":
                res = sc.top_activating_live(texts=action.get("texts") or "", socket=action.get("address"), **common)
            else:
                res = sc.top_activating(
                    path=action.get("store_path") or "", backend=action.get("backend") or "lmdb",
                    databank=action.get("databank") or "activations", address=action.get("address") or None,
                    label_filter=action.get("label_filter") or None, search=action.get("search") or "",
                    limit_scan=opt_int(action.get("limit_scan")), **common,
                )
        return {"kind": "top_activating", **res}
