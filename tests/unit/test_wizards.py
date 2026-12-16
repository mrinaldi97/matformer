"""CPU unit tests for matformer.wizards (engine, commands, definitions, and interactive CLI runner)."""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from matformer import wizards
from matformer.interface.commands.mdat import MDatCommands
from matformer.matformer_configs import MatformerConfigs
from matformer.wizards.cli_runner import run_wizard_interactive
from matformer.interface.commands.wizard import WizardCommands
from matformer.wizards.engine import CATEGORY_ORDER, SECTIONS

VALID_CATEGORIES = set(CATEGORY_ORDER)


# ── 1. Catalog, Categories, and Engine Contracts ────────────────────────────────────────────────

def test_sections_and_catalog_categories_ordering():
    assert "saver" not in SECTIONS
    assert {"plugin", "activation_store", "virtual_model"} <= set(SECTIONS)

    rows = wizards.catalog()
    expected_ids = {
        "train", "train_sae", "train_multiprobe", "annotate", "collect", "steering_contrastive",
        "mdat_create", "mdat_dataset", "mdat_ingest", "mdat_link",
        "mdat_pretokenize", "mdat_pretokenize_lazy", "mdat_view",
        "mdat_prepare", "mdat_manage",
    }
    assert expected_ids <= {r["id"] for r in rows}

    # Verify wire contract keys on WizardCommands.list()
    cmds = WizardCommands()
    wire = cmds.list()
    assert wire == rows
    for row in wire:
        assert set(row.keys()) == {"id", "title", "description", "category", "steps", "order"}

    # Verify category filter (case-insensitive)
    mdat_only = cmds.list(category="mdat")
    assert mdat_only and all(r["category"] == "MDAT" for r in mdat_only)
    assert mdat_only == wizards.catalog(category="MDAT")

    # Verify logical ordering of categories()
    cats = cmds.categories()
    assert cats == wizards.categories()
    cat_names = [c["category"] for c in cats]
    assert cat_names == ["Training", "MDAT", "Interpretability", "Tasks"]
    for entry in cats:
        assert entry["count"] == len(entry["wizards"])
        assert all(w["category"] == entry["category"] for w in entry["wizards"])


# ── 2. Exhaustive TOML & MDatCommands Signature Verification ────────────────────────────────────

def test_all_wizard_definitions_valid_and_mdat_signatures_match():
    from matformer.wizards.engine import _test

    paths = wizards.definitions()
    assert len(paths) >= 15
    cmds = WizardCommands()

    for path in paths:
        raw_text = path.read_text("utf-8")
        assert "\u2014" not in raw_text and "\u2013" not in raw_text, f"{path.name} contains em/en dash"
        w = wizards.load(path.stem)
        assert w["id"] == path.stem
        assert w["category"] in VALID_CATEGORIES, f"{w['id']} has unexpected category {w.get('category')!r}"

        sch = cmds.schema(w["id"], {})
        assert sch["id"] == w["id"]
        assert sch["steps"], f"{w['id']} produced no visible steps"
        for step in sch["steps"]:
            vis_focus = [
                f["name"] for f in step["fields"]
                if not f.get("advanced") and _test(f.get("when"), sch["values"])
            ]
            assert len(vis_focus) <= 7, f"{w['id']}.{step['id']} has {len(vis_focus)} focused fields: {vis_focus}"

        act = w.get("action") or {}
        if act.get("kind") == "mdat":
            raw_cmds = act.get("commands") or []
            assert raw_cmds, f"{w['id']} declares no MDAT commands"
            if raw_cmds[0]["cmd"] == "open":
                assert act.get("open") is False, f"{w['id']} starts with open but did not set open = false"
            for entry in raw_cmds:
                cmd_name = entry["cmd"]
                fn = getattr(MDatCommands, cmd_name, None)
                assert callable(fn), f"{w['id']}: unknown MDatCommands method {cmd_name!r}"
                sig = inspect.signature(fn)
                valid_params = set(sig.parameters.keys()) - {"self"}
                for arg_key in (entry.get("args") or {}):
                    assert arg_key in valid_params, (
                        f"{w['id']}: command {cmd_name!r} passes invalid arg {arg_key!r} "
                        f"(valid: {sorted(valid_params)})"
                    )


# ── 3. MDAT Wizard Regressions & New Wizards ────────────────────────────────────────────────────

def test_mdat_link_emits_link_when_alias_empty_or_omitted():
    w = wizards.load("mdat_link")

    # Empty string alias (regression test: previously dropped link command completely!)
    cmds_empty = wizards.action(w, {"container": "/tmp/c", "dataset_path": "/tmp/d", "alias": "", "repair": True})["commands"]
    assert [c["cmd"] for c in cmds_empty] == ["open", "link", "repair", "close"]
    assert cmds_empty[1]["args"] == {"path": "/tmp/d"}

    # Omitted alias
    cmds_none = wizards.action(w, {"container": "/tmp/c", "dataset_path": "/tmp/d", "repair": False})["commands"]
    assert [c["cmd"] for c in cmds_none] == ["open", "link", "close"]
    assert cmds_none[1]["args"] == {"path": "/tmp/d"}

    # Non-empty alias
    cmds_alias = wizards.action(w, {"container": "/tmp/c", "dataset_path": "/tmp/d", "alias": "wiki", "repair": False})["commands"]
    assert [c["cmd"] for c in cmds_alias] == ["open", "link", "close"]
    assert cmds_alias[1]["args"] == {"path": "/tmp/d", "alias": "wiki"}


def test_mdat_ingest_modes_including_batch_import():
    w = wizards.load("mdat_ingest")

    # batch_import mode should not require `source` or `container`
    answers = {
        "dataset_path": "/tmp/container",
        "mode": "batch_import",
        "folder": "/tmp/raw_jsonl",
        "pattern": "*.jsonl",
        "data_key": "content",
        "recursive": True,
        "compression": 3,
    }
    assert wizards.validate(w, answers) == []
    act = wizards.action(w, answers)
    assert [c["cmd"] for c in act["commands"]] == ["open", "batch_import", "close"]
    assert act["commands"][1]["args"] == {
        "folder": "/tmp/raw_jsonl",
        "data_key": "content",
        "pattern": "*.jsonl",
        "recursive": True,
        "compression": 3,
    }

    # ingest mode with container repair
    ingest_answers = {
        "dataset_path": "/tmp/ds",
        "mode": "ingest",
        "type": "jsonl",
        "source": "/tmp/in.jsonl",
        "data_key": "text",
        "resume": False,
        "repair_container": True,
        "container": "/tmp/cont",
    }
    assert wizards.validate(w, ingest_answers) == []
    assert [c["cmd"] for c in wizards.action(w, ingest_answers)["commands"]] == [
        "open", "ingest", "close", "open", "repair", "close",
    ]


def test_mdat_prepare_export_wanted_and_limit():
    w = wizards.load("mdat_prepare")
    base = {"container": "/tmp/c", "strategy": "s1", "seq_len": 512, "view": "default", "num_workers": 4}

    # Export with limit=0 omits limit (so all docs are exported) and includes wanted
    a0 = {**base, "export": True, "output": "/tmp/out.jsonl", "wanted": "tokens", "limit": 0}
    assert wizards.validate(w, a0) == []
    export_cmds = [c for c in wizards.action(w, a0)["commands"] if c["cmd"] == "export"]
    assert len(export_cmds) == 1
    assert export_cmds[0]["args"] == {"view": "default", "output": "/tmp/out.jsonl", "wanted": "tokens"}

    # Export with positive limit passes limit
    a50 = {**a0, "limit": 50}
    export_cmds_50 = [c for c in wizards.action(w, a50)["commands"] if c["cmd"] == "export"]
    assert len(export_cmds_50) == 1
    assert export_cmds_50[0]["args"] == {"view": "default", "output": "/tmp/out.jsonl", "wanted": "tokens", "limit": 50}


def test_mdat_manage_all_operations():
    w = wizards.load("mdat_manage")

    assert [c["cmd"] for c in wizards.action(w, {"container": "/tmp/c", "operation": "inspect"})["commands"]] == [
        "open", "status", "ls_datasets", "stats", "views", "check", "close",
    ]

    desync_all = wizards.action(w, {"container": "/tmp/c", "operation": "desync", "dataset": ""})["commands"]
    assert [c["cmd"] for c in desync_all] == ["open", "desync", "close"]
    assert desync_all[0]["args"]["readonly"] is True
    assert not desync_all[1].get("args")

    desync_one = wizards.action(w, {"container": "/tmp/c", "operation": "desync", "dataset": "ds1"})["commands"]
    assert desync_one[1]["args"] == {"dataset": "ds1"}

    sync_cmds = wizards.action(w, {
        "container": "/tmp/c", "operation": "sync", "strategy": "tok", "dataset": "", "parallel": True,
    })["commands"]
    assert [c["cmd"] for c in sync_cmds] == ["open", "sync", "close"]
    assert "dataset" not in sync_cmds[1]["args"]
    assert sync_cmds[1]["args"]["strategy"] == "tok"

    assert [c["cmd"] for c in wizards.action(w, {"container": "/tmp/c", "operation": "repair"})["commands"]] == [
        "open", "repair", "close",
    ]

    unlink_cmds = wizards.action(w, {
        "container": "/tmp/c", "operation": "unlink", "alias": "old_ds", "repair_after": True,
    })["commands"]
    assert [c["cmd"] for c in unlink_cmds] == ["open", "unlink", "repair", "close"]
    assert unlink_cmds[1]["args"] == {"alias": "old_ds"}


def test_mdat_pretokenize_lazy_wizard():
    w = wizards.load("mdat_pretokenize_lazy")
    answers = {
        "file_format": "jsonl",
        "source": "/tmp/raw.jsonl",
        "tokenizer": "gpt2",
        "output_format": "mdat",
        "output": "/tmp/pretok_mdat",
        "pack_seq_len": 1024,
        "limit": 500,
        "keep_text": True,
    }
    assert wizards.validate(w, answers) == []
    act = wizards.action(w, answers)
    assert act["open"] is False
    assert [c["cmd"] for c in act["commands"]] == ["pretokenize_lazy"]
    args = act["commands"][0]["args"]
    assert args["source"] == "/tmp/raw.jsonl"
    assert args["output"] == "/tmp/pretok_mdat"
    assert args["output_format"] == "mdat"
    assert args["pack_seq_len"] == 1024
    assert args["limit"] == 500
    assert args["keep_text"] is True


def test_submit_mdat_entrypoint_and_modalities_split(monkeypatch):
    captured = {}

    def fake_enqueue(kind, name, project, spec, entrypoint, request=None):
        captured["spec"] = spec
        captured["entrypoint"] = entrypoint
        return SimpleNamespace(id="job-42")

    import matformer.interface.server.jobs as jobs_mod
    monkeypatch.setattr(jobs_mod, "enqueue", fake_enqueue)

    res = WizardCommands().submit("mdat_create", {
        "container": "/tmp/new_c",
        "dsmap_bits": 8,
        "modalities": "text, audio, image",
    })
    assert res["run"] == "job-42"
    assert captured["entrypoint"] == "matformer.interface.commands.mdat:execute"
    assert captured["spec"]["open"] is False
    assert captured["spec"]["commands"] == [{
        "cmd": "create",
        "args": {"path": "/tmp/new_c", "dsmap_bits": 8, "modalities": ["text", "audio", "image"]},
    }]


# ── 4. Train & Collect Plans ────────────────────────────────────────────────────────────────────

def test_train_wizard_config_and_data_kind_visibility():
    w = wizards.load("train")
    sch = wizards.schema(w, {"mode": "scratch", "model_kind": "autoregressive"})
    steps = {s["id"]: s for s in sch["steps"]}
    data_field_names = [f["name"] for f in steps["data"]["fields"]]
    assert "data_kind" in data_field_names
    assert "data.data_root" in data_field_names

    plan = wizards.plan(w, {
        "mode": "scratch", "model_kind": "autoregressive", "data_kind": "lazy",
        "tokenizer.pretrained_name": "gpt2", "data.data_root": "/tmp/data.jsonl",
        "training.run_name": "demo", "training.project_name": "proj",
    })
    assert plan["errors"] == []
    cfg = MatformerConfigs.create_configs(stdin=plan["config"])
    cfg.resolve_references()
    assert cfg.model.hidden_size == 512
    assert cfg.training.logger == ["sqlite", "tqdm"]
    assert cfg.training.learning_signals == ["autoregressive"]


def test_collect_wizard_plan_lines():
    w = wizards.load("collect")
    plan = wizards.plan(w, {
        "model": "hf://org/model",
        "data.data_root": "/tmp/prompts.jsonl",
        "addresses": "*layer_output",
        "output_mode": "both",
        "store_file": "/tmp/acts.lmdb",
        "store_backend": "lmdb",
        "store_databank": "activations",
        "vector_file": "/tmp/vecs.lmdb",
        "vector_kind": "prototype",
        "pool": "mean",
    })
    assert plan["errors"] == []
    joined = "\n".join(plan["lines"])
    assert "No action declared" not in joined
    assert "hf://org/model" in joined
    assert "*layer_output" in joined
    assert "/tmp/acts.lmdb" in joined
    assert "prototype (mean)" in joined

    plan_no_vec = wizards.plan(w, {
        "model": "",
        "data.data_root": "/tmp/prompts.jsonl",
        "addresses": "*post_attn",
        "output_mode": "activations",
        "store_file": "/tmp/acts.lmdb",
    })
    assert any("Vectorize: disabled" in line for line in plan_no_vec["lines"])


# ── 5. Interactive CLI Wizard Runner ────────────────────────────────────────────────────────────

def _make_stub_caller(submitted: list, context: dict | None = None):
    cmds = WizardCommands()

    def call(method: str, params: dict):
        if method == "wizard.list":
            return cmds.list(**(params or {}))
        if method == "wizard.context":
            return context or {"model": None, "loaded": False, "task": None, "tasks": []}
        if method == "wizard.schema":
            return cmds.schema(params["id"], params.get("answers"))
        if method == "wizard.plan":
            return cmds.plan(params["id"], params.get("answers"))
        if method == "wizard.submit":
            w = wizards.load(params["id"])
            errors = wizards.validate(w, params.get("answers") or {})
            if errors:
                raise ValueError("; ".join(errors))
            record = {"id": params["id"], "answers": dict(params.get("answers") or {})}
            submitted.append(record)
            return {"kind": w["action"]["kind"], "run": "stub-job-1", **record}
        raise ValueError(f"unexpected RPC {method}")

    return call


def test_cli_runner_menu_and_submit():
    submitted = []
    call = _make_stub_caller(submitted)
    # Find menu index for mdat_link
    catalog = wizards.catalog()
    link_idx = next(i for i, r in enumerate(catalog, 1) if r["id"] == "mdat_link")

    inputs = iter([
        str(link_idx),       # pick mdat_link from menu
        "/tmp/my_cont",      # container
        "/tmp/my_ds",        # dataset_path
        "",                  # alias (empty default)
        "y",                 # repair
        "y",                 # submit
    ])
    outputs = []
    res = run_wizard_interactive(call, input_fn=lambda _: next(inputs), output_fn=outputs.append)

    assert res is not None and res["run"] == "stub-job-1"
    assert submitted[0]["id"] == "mdat_link"
    assert submitted[0]["answers"]["container"] == "/tmp/my_cont"
    assert submitted[0]["answers"]["dataset_path"] == "/tmp/my_ds"
    assert submitted[0]["answers"]["alias"] == ""
    assert any("[MDAT]" in line for line in outputs)


def test_cli_runner_quit_from_menu_and_mid_wizard():
    submitted = []
    call = _make_stub_caller(submitted)

    # Quit from menu
    assert run_wizard_interactive(call, input_fn=lambda _: "q", output_fn=lambda _: None) is None
    assert submitted == []

    # Quit mid-wizard
    inputs = iter(["/tmp/cont", ":quit"])
    assert run_wizard_interactive(call, "mdat_link", input_fn=lambda _: next(inputs), output_fn=lambda _: None) is None
    assert submitted == []


def test_cli_runner_back_navigation_and_validation_error_recovery():
    submitted = []
    call = _make_stub_caller(submitted)

    # mdat_dataset has 2 steps:
    # Step 1: dataset_path (required), dataset_name (default "dataset"), compression (default 0)
    # Step 2: link (default True), container (required when link=True)
    inputs = iter([
        "/tmp/ds_first",   # step 1: dataset_path
        "ds_v1",           # step 1: dataset_name
        "",                # step 1: compression (0)
        ":back",           # step 2: go back to step 1!
        "/tmp/ds_fixed",   # step 1: change dataset_path
        "ds_v2",           # step 1: change dataset_name
        "",                # step 1: compression (0)
        "y",               # step 2: link = True
        ":skip",           # step 2: skip required `container` -> triggers validation error at plan!
        ":back",           # plan validation loop: go back to step 2 to fix
        "y",               # step 2: link = True
        "/tmp/target_c",   # step 2: fill container
        "y",               # plan: submit!
    ])
    outputs = []
    res = run_wizard_interactive(call, "mdat_dataset", input_fn=lambda _: next(inputs), output_fn=outputs.append)

    assert res is not None and res["run"] == "stub-job-1"
    assert submitted[0]["answers"]["dataset_path"] == "/tmp/ds_fixed"
    assert submitted[0]["answers"]["dataset_name"] == "ds_v2"
    assert submitted[0]["answers"]["container"] == "/tmp/target_c"
    assert any("Validation errors:" in line for line in outputs)


def test_cli_runner_advanced_fields_and_context_prefill():
    submitted = []
    call = _make_stub_caller(submitted, context={"model": "/models/loaded-qwen", "loaded": True})

    # 1. Context prefill on annotate (model prefilled, press enter to accept)
    inputs_ann = iter([
        "",                 # model -> accepts prefilled "/models/loaded-qwen"
        "",                 # cfg
        "",                 # task -> default "evaluation"
        "",                 # device -> default "auto"
        "/tmp/in.jsonl",    # input (required)
        ":skip",            # keep defaults for rest of step 2
        "y",                # submit
    ])
    res_ann = run_wizard_interactive(call, "annotate", input_fn=lambda _: next(inputs_ann), output_fn=lambda _: None)
    assert res_ann is not None
    assert submitted[0]["answers"]["model"] == "/models/loaded-qwen"

    # 2. :adv reveals advanced fields on mdat_pretokenize_lazy step 2 (add_bos)
    inputs_lazy = iter([
        "1",                  # step 1: file_format -> jsonl
        "/tmp/data.jsonl",    # step 1: source
        "",                   # step 1: text_column -> text
        ":adv",               # step 2: request advanced fields
        "gpt2",               # step 2: tokenizer
        "512",                # step 2: max_seq_len
        "",                   # step 2: pack_seq_len (None)
        "",                   # step 2 adv: pack_separator_id (None)
        "y",                  # step 2 adv: add_bos = True
        "n",                  # step 2 adv: add_eos = False
        "1",                  # step 3: output_format -> jsonl
        "/tmp/out.jsonl",     # step 3: output
        "",                   # step 3: keep_text (False)
        "",                   # step 3: limit (None)
        "y",                  # submit
    ])
    res_lazy = run_wizard_interactive(
        call, "mdat_pretokenize_lazy", input_fn=lambda _: next(inputs_lazy), output_fn=lambda _: None,
    )
    assert res_lazy is not None
    ans = submitted[1]["answers"]
    assert ans["tokenizer"] == "gpt2"
    assert ans["max_seq_len"] == 512
    assert ans["add_bos"] is True
    assert ans["add_eos"] is False
    assert "pack_seq_len" not in ans


def test_cli_runner_train_yaml_preview_and_submit():
    submitted = []
    call = _make_stub_caller(submitted)
    # Drive train wizard: scratch + autoregressive, fill required fields via step prompts & :skip
    inputs = iter([
        "1",                  # step 1 (mode): scratch
        "1",                  # step 2 (kind): autoregressive
        # step 3 (model): hidden_size..max_position_embeddings keep defaults, fill tokenizer.pretrained_name
        "", "", "", "", "", "",
        "gpt2",               # tokenizer.pretrained_name (required)
        "1",                  # step 4 (data): data_kind = lazy
        "/tmp/train.jsonl",   # data.data_root (FIRST, required!)
        ":skip",              # keep remaining data defaults
        ":skip",              # step 5 (training): keep preset defaults
        ":skip",              # step 6 (validation): disabled
        ":skip",              # step 7 (launch): keep defaults
        "p",                  # plan: preview YAML
        "y",                  # plan: submit
    ])
    outputs = []
    res = run_wizard_interactive(call, "train", input_fn=lambda _: next(inputs), output_fn=outputs.append)

    assert res is not None and res["kind"] == "train"
    assert submitted[0]["answers"]["tokenizer.pretrained_name"] == "gpt2"
    assert submitted[0]["answers"]["data.data_root"] == "/tmp/train.jsonl"
    assert any("hidden_size: 512" in line for line in outputs)


# ── 6. Fine-tune UX, Freezing, VirtualModel, Field Order, Validation, Logger Safety ─────────────

def test_train_finetune_ux_freezing_and_classification():
    w = wizards.load("train")
    cmds = WizardCommands()

    # Fine-tune asks for base_model FIRST (in step 1) and hides pretraining dimensions
    sch = cmds.schema("train", {"mode": "finetune", "model_kind": "sequence_classification"})
    steps = {s["id"]: s for s in sch["steps"]}
    mode_fields = [f["name"] for f in steps["mode"]["fields"] if not f.get("advanced")]
    assert mode_fields[:2] == ["mode", "base_model"]
    base_field = next(f for f in steps["mode"]["fields"] if f["name"] == "base_model")
    assert base_field["required"] is True

    model_focused = [f["name"] for f in steps["model"]["fields"] if not f.get("advanced")]
    for pretrain_dim in ("model.hidden_size", "model.num_hidden_layers", "model.vocab_size",
                         "model.ffn_factor", "tokenizer.pretrained_name"):
        assert pretrain_dim not in model_focused
    assert {"freeze_preset", "model.num_classes", "model.pooling_type"} <= set(model_focused)

    # Sequence classification fine-tune with backbone freezing
    plan_seq = wizards.plan(w, {
        "mode": "finetune",
        "base_model": "hf://Qwen/Qwen3-0.6B",
        "model_kind": "sequence_classification",
        "model.num_classes": 4,
        "freeze_preset": "backbone",
        "data_kind": "lazy",
        "data.data_root": "/tmp/cls.jsonl",
        "data.label_column": "sentiment",
        "training.run_name": "ft-seq",
        "training.project_name": "proj",
    })
    assert plan_seq["errors"] == []
    doc = plan_seq["config"]
    assert "hidden_size" not in doc["model"]
    assert "num_hidden_layers" not in doc["model"]
    assert "tokenizer" not in doc
    assert doc["model"]["base_model"] == "hf://Qwen/Qwen3-0.6B"
    assert doc["model"]["base_model_hf"] is True
    assert doc["model"]["num_classes"] == 4
    assert doc["data"][0]["task"] == "sentence-level"
    assert doc["data"][0]["label_column"] == "sentiment"
    assert doc["training"]["learning_signals"] == ["sequence_classification"]
    assert doc["training"]["freeze_config"] == {"freeze": ["backbone"]}
    cfg = MatformerConfigs.create_configs(stdin=doc)
    cfg.resolve_references()
    assert cfg.training.effective_freeze().freeze == ["backbone"]

    # Token classification fine-tune with custom freeze patterns
    plan_tok = wizards.plan(w, {
        "mode": "finetune",
        "base_model": "/tmp/base.ckpt",
        "model_kind": "token_classification",
        "model.num_classes": 9,
        "freeze_preset": "custom",
        "freeze_patterns": "layer:0_4, param:*embed*",
        "unfreeze_patterns": "plugin:classification",
        "data_kind": "lazy",
        "data.data_root": "/tmp/ner.conllu",
        "data.label_column": "ner_tags",
        "training.run_name": "ft-ner",
        "training.project_name": "proj",
    })
    assert plan_tok["errors"] == []
    doc_tok = plan_tok["config"]
    assert doc_tok["model"]["scope"] == "token"
    assert doc_tok["data"][0]["task"] == "token-level"
    assert doc_tok["training"]["learning_signals"] == ["token_classification"]
    assert doc_tok["training"]["freeze_config"] == {
        "freeze": ["layer:0_4", "param:*embed*"],
        "unfreeze": ["plugin:classification"],
    }
    cfg_tok = MatformerConfigs.create_configs(stdin=doc_tok)
    cfg_tok.resolve_references()

    # Autoregressive fine-tune uses checkpoint section & embeddings freeze preset
    plan_ar = wizards.plan(w, {
        "mode": "finetune",
        "base_model": "hf://Qwen/Qwen3-0.6B",
        "model_kind": "autoregressive",
        "freeze_preset": "embeddings",
        "data_kind": "lazy",
        "data.data_root": "/tmp/lm.jsonl",
        "training.run_name": "ft-ar",
        "training.project_name": "proj",
    })
    assert plan_ar["errors"] == []
    assert plan_ar["config"]["checkpoint"] == [{"name": "base", "path": "hf://Qwen/Qwen3-0.6B"}]
    assert "model" not in plan_ar["config"]
    assert plan_ar["config"]["training"]["freeze_config"] == {"freeze": ["param:*embed*"]}
    cfg_ar = MatformerConfigs.create_configs(stdin=plan_ar["config"])
    cfg_ar.resolve_references()
    assert cfg_ar.checkpoint_path() == "hf://Qwen/Qwen3-0.6B"


def test_train_field_order_virtual_model_validation_and_logger_safety():
    w = wizards.load("train")
    sch = WizardCommands().schema("train", {"mode": "scratch", "model_kind": "autoregressive"})
    data_step = next(s for s in sch["steps"] if s["id"] == "data")
    names = [f["name"] for f in data_step["fields"]]
    assert names.index("data.data_root") < names.index("test_data_root")
    data_kind_field = next(f for f in data_step["fields"] if f["name"] == "data_kind")
    opt_vals = {o["value"] if isinstance(o, dict) else o for o in data_kind_field["options"]}
    assert {"lazy", "mdat"} <= opt_vals

    # VirtualModel mode
    plan_v = wizards.plan(w, {
        "mode": "virtual",
        "store_file": "/tmp/acts.lmdb",
        "store_backend": "lmdb",
        "store_databank": "activations",
        "model_kind": "sequence_classification",
        "model.num_classes": 3,
        "freeze_preset": "backbone",
        "data_kind": "lazy",
        "data.data_root": "/tmp/labels.jsonl",
        "data.label_column": "label",
        "training.run_name": "virt-cls",
        "training.project_name": "proj",
    })
    assert plan_v["errors"] == []
    doc_v = plan_v["config"]
    assert doc_v["training"]["virtual_only"] is True
    assert doc_v["activation_store"][0]["type"] == "lmdb"
    assert doc_v["activation_store"][0]["filename"] == "/tmp/acts.lmdb"
    assert doc_v["virtual_model"]["check_input"] is False
    cfg_v = MatformerConfigs.create_configs(stdin=doc_v)
    cfg_v.resolve_references()

    # Guided validation step + stringified logger safety
    plan_val = wizards.plan(w, {
        "mode": "scratch",
        "model_kind": "autoregressive",
        "tokenizer.pretrained_name": "gpt2",
        "data_kind": "lazy",
        "data.data_root": "/tmp/train.jsonl",
        "test_data_root": "/tmp/val.jsonl",
        "test_file_format": "jsonl",
        "training.logger": "['sqlite', 'tqdm']",
        "training.run_name": "val-demo",
        "training.project_name": "proj",
        "validation_enabled": True,
        "validation_every_n_epochs": 2,
        "validation_every_n_steps": 250,
        "val_eval": True,
        "val_eval_confusion": True,
        "val_masking": True,
        "val_masking_ratio": 0.2,
        "val_masking_mode": "auto",
        "val_activation_analysis": True,
        "val_static_analysis": True,
    })
    assert plan_val["errors"] == []
    doc_val = plan_val["config"]
    assert doc_val["training"]["logger"] == ["sqlite", "tqdm"]
    assert "logger:\n  - sqlite\n  - tqdm" in plan_val["yaml"] or "logger:\n- sqlite\n- tqdm" in plan_val["yaml"]
    task_types = {t["type"]: t for t in doc_val["task"]}
    assert set(task_types.keys()) == {"evaluation", "masking", "activation_analysis", "static_model_analysis"}
    assert task_types["evaluation"]["ref_data"] == "test"
    assert task_types["evaluation"]["compute_confusion_matrix"] is True
    assert task_types["masking"]["masking_ratio"] == 0.2
    assert task_types["masking"]["mode"] == "auto"
    assert len(doc_val["validation"]) == 4
    assert all(v["every_n_epochs"] == 2 and v["every_n_steps"] == 250 for v in doc_val["validation"])
    cfg_val = MatformerConfigs.create_configs(stdin=doc_val)
    cfg_val.resolve_references()
    assert cfg_val.training.logger == ["sqlite", "tqdm"]


# ── 7. Strict MDAT vs Lazy Dataset Variant Isolation (Regression) ───────────────────────────────

def test_mdat_vs_lazy_strict_variant_isolation_in_train_and_collect():
    lazy_only = {"file_format", "text_column", "tokenize", "add_bos", "input_ids_column"}
    mdat_only = {"mdat_view", "mdat_strategy", "iteration_modality"}

    # train.toml with data_kind=mdat (even with stale lazy answers!)
    w_train = wizards.load("train")
    plan_mdat = wizards.plan(w_train, {
        "mode": "scratch",
        "model_kind": "autoregressive",
        "tokenizer.pretrained_name": "gpt2",
        "data_kind": "mdat",
        "data.data_root": "/tmp/my_container",
        "data.mdat_strategy": "tok1024",
        "data.mdat_view": "default",
        "data.file_format": "jsonl",
        "data.text_column": "text",
        "training.run_name": "mdat-run",
        "training.project_name": "proj",
    })
    assert plan_mdat["errors"] == []
    d_mdat = plan_mdat["config"]["data"][0]
    assert d_mdat["type"] == "mdat"
    assert d_mdat["mdat_strategy"] == "tok1024"
    assert d_mdat["mdat_view"] == "default"
    assert not (lazy_only & set(d_mdat.keys()))
    cfg_m = MatformerConfigs.create_configs(stdin=plan_mdat["config"])
    cfg_m.resolve_references()

    # train.toml with data_kind=lazy (even with stale mdat answers!)
    plan_lazy = wizards.plan(w_train, {
        "mode": "scratch",
        "model_kind": "autoregressive",
        "tokenizer.pretrained_name": "gpt2",
        "data_kind": "lazy",
        "data.data_root": "/tmp/raw.jsonl",
        "data.file_format": "jsonl",
        "data.text_column": "content",
        "data.mdat_view": "stale_view",
        "data.mdat_strategy": "stale_strat",
        "training.run_name": "lazy-run",
        "training.project_name": "proj",
    })
    assert plan_lazy["errors"] == []
    d_lazy = plan_lazy["config"]["data"][0]
    assert d_lazy["type"] == "lazy"
    assert d_lazy["file_format"] == "jsonl"
    assert d_lazy["text_column"] == "content"
    assert not (mdat_only & set(d_lazy.keys()))
    cfg_l = MatformerConfigs.create_configs(stdin=plan_lazy["config"])
    cfg_l.resolve_references()

    # collect.toml with data_kind=mdat vs data_kind=lazy
    w_collect = wizards.load("collect")
    doc_cm = wizards.config_document(w_collect, {
        "data_kind": "mdat",
        "data.data_root": "/tmp/container",
        "data.mdat_strategy": "s1",
        "data.mdat_view": "small",
        "data.file_format": "jsonl",
    })
    assert doc_cm["data"][0]["type"] == "mdat"
    assert doc_cm["data"][0]["mdat_strategy"] == "s1"
    assert doc_cm["data"][0]["mdat_view"] == "small"
    assert not (lazy_only & set(doc_cm["data"][0].keys()))

    doc_cl = wizards.config_document(w_collect, {
        "data_kind": "lazy",
        "data.data_root": "/tmp/prompts.jsonl",
        "data.file_format": "jsonl",
        "data.mdat_view": "stale",
    })
    assert doc_cl["data"][0]["type"] == "lazy"
    assert doc_cl["data"][0]["file_format"] == "jsonl"
    assert not (mdat_only & set(doc_cl["data"][0].keys()))


# ── 8. Interpretability Wizards: train_sae & train_multiprobe ───────────────────────────────────

def test_train_sae_live_and_virtual_variants():
    w = wizards.load("train_sae")

    # Live TopK SAE
    p_live = wizards.plan(w, {
        "source_mode": "live",
        "base_model": "hf://Qwen/Qwen3-0.6B",
        "sae_target": "*.layers.6.layer_output",
        "sae_variant": "topk",
        "expansion_factor": 16,
        "k": 48,
        "data_kind": "lazy",
        "data.data_root": "/tmp/corpus.jsonl",
        "training.lr": 0.001,
        "training.max_steps": 2000,
        "training.batch_size": 16,
        "training.run_name": "sae-topk",
        "training.project_name": "interp",
    })
    assert p_live["errors"] == []
    d_live = p_live["config"]
    assert d_live["checkpoint"] == [{"name": "base", "path": "hf://Qwen/Qwen3-0.6B"}]
    assert d_live["plugin"][0]["type"] == "topk_sae"
    assert d_live["plugin"][0]["k"] == 48
    assert d_live["plugin"][0]["dtype"] == "float32"
    assert d_live["training"]["learning_signals"] == ["sae_training"]
    assert d_live["training"]["freeze_config"] == {"freeze": ["backbone"]}
    cfg_live = MatformerConfigs.create_configs(stdin=d_live)
    cfg_live.resolve_references()

    # Virtual Standard SAE with explicit latent_dim
    p_virt = wizards.plan(w, {
        "source_mode": "virtual",
        "store_file": "/tmp/acts.lmdb",
        "store_backend": "lmdb",
        "store_databank": "activations",
        "sae_target": "*.layers.6.layer_output",
        "sae_variant": "standard",
        "latent_dim": 4096,
        "l1_coeff": 0.002,
        "training.run_name": "sae-std-v",
        "training.project_name": "interp",
    })
    assert p_virt["errors"] == []
    d_virt = p_virt["config"]
    assert d_virt["training"]["virtual_only"] is True
    assert d_virt["activation_store"][0]["filename"] == "/tmp/acts.lmdb"
    assert d_virt["plugin"][0]["type"] == "standard_sae"
    assert d_virt["plugin"][0]["d_sae"] == 4096
    assert d_virt["plugin"][0]["l1_coefficient"] == 0.002
    cfg_virt = MatformerConfigs.create_configs(stdin=d_virt)
    cfg_virt.resolve_references()

    # BatchTopK and JumpReLU variants
    for variant, expected_type in (("batch_topk", "batchtopk_sae"), ("jumprelu", "jumprelu_sae")):
        p = wizards.plan(w, {
            "source_mode": "virtual",
            "store_file": "/tmp/acts.lmdb",
            "sae_target": "*layer_output",
            "sae_variant": variant,
            "training.run_name": f"sae-{variant}",
            "training.project_name": "interp",
        })
        assert p["errors"] == []
        assert p["config"]["plugin"][0]["type"] == expected_type
        cfg = MatformerConfigs.create_configs(stdin=p["config"])
        cfg.resolve_references()


def test_train_multiprobe_live_and_virtual():
    w = wizards.load("train_multiprobe")

    # Live classification multiprobe
    p_live = wizards.plan(w, {
        "source_mode": "live",
        "base_model": "hf://Qwen/Qwen3-0.6B",
        "probe_targets": "*.layers.*.layer_output, *final_norm",
        "probe_task": "classification",
        "probe_scope": "sequence",
        "num_classes": 3,
        "pooling_type": "mean",
        "data_kind": "lazy",
        "data.data_root": "/tmp/probes.jsonl",
        "data.label_column": "topic",
        "training.run_name": "mp-live",
        "training.project_name": "interp",
    })
    assert p_live["errors"] == []
    d_live = p_live["config"]
    assert d_live["model"]["type"] == "multiprobe"
    assert d_live["model"]["base_model"] == "hf://Qwen/Qwen3-0.6B"
    assert d_live["model"]["probe_targets"] == ["*.layers.*.layer_output", "*final_norm"]
    assert d_live["model"]["num_classes"] == 3
    assert d_live["data"][0]["task"] == "sentence-level"
    assert d_live["training"]["learning_signals"] == ["multiprobe_ls"]
    assert d_live["training"]["freeze_config"] == {"freeze": ["backbone"]}
    cfg_live = MatformerConfigs.create_configs(stdin=d_live)
    cfg_live.resolve_references()

    # Virtual regression multiprobe
    p_virt = wizards.plan(w, {
        "source_mode": "virtual",
        "store_file": "/tmp/acts.duckdb",
        "store_backend": "duckdb",
        "store_databank": "activations",
        "probe_targets": "*.layers.*.layer_output",
        "probe_task": "regression",
        "training.run_name": "mp-reg",
        "training.project_name": "interp",
    })
    assert p_virt["errors"] == []
    d_virt = p_virt["config"]
    assert d_virt["training"]["virtual_only"] is True
    assert d_virt["virtual_model"]["return_multiprobe"] is True
    assert d_virt["activation_store"][0]["type"] == "duckdb"
    assert d_virt["model"]["num_classes"] == 1
    cfg_virt = MatformerConfigs.create_configs(stdin=d_virt)
    cfg_virt.resolve_references()


# ── 9. save_yaml RPC & Wizard Answers Persistence on Jobs ───────────────────────────────────────

def test_save_yaml_rpc_default_explicit_and_server_jail(tmp_path, monkeypatch):
    from matformer.interface.commands.base import CommandContext
    import matformer.interface.commands.fs as fs_mod

    cmds = WizardCommands()
    answers = {
        "mode": "scratch", "model_kind": "autoregressive",
        "tokenizer.pretrained_name": "gpt2", "data.data_root": "/tmp/d.jsonl",
        "training.run_name": "saved-demo", "training.project_name": "proj",
    }

    # Explicit path (local mode)
    out_file = tmp_path / "custom.yaml"
    res = cmds.save_yaml("train", answers, path=str(out_file))
    assert res["path"] == str(out_file)
    assert out_file.is_file()
    assert "run_name: saved-demo" in out_file.read_text("utf-8")

    # Default path goes to configs/wizards/<name>.yaml
    monkeypatch.setattr("matformer.interface.commands.wizard._wizard_config_dir", lambda: tmp_path / "wizards")
    res_def = cmds.save_yaml("train", answers)
    assert res_def["path"] == str(tmp_path / "wizards" / "saved-demo.yaml")
    assert (tmp_path / "wizards" / "saved-demo.yaml").is_file()

    # Server mode jails path via fs.resolve(path, write=True)
    monkeypatch.setattr(fs_mod, "config", lambda: {"roots": [str(tmp_path)]})
    with cmds.use_context(CommandContext(server_mode=True)):
        ok = cmds.save_yaml("train", answers, path=str(tmp_path / "jailed.yaml"))
        assert ok["path"] == str((tmp_path / "jailed.yaml").resolve())
        with pytest.raises(PermissionError):
            cmds.save_yaml("train", answers, path="/etc/should_not_write.yaml")

    # Non-YAML wizard rejects save_yaml cleanly
    with pytest.raises(ValueError, match="does not generate a YAML"):
        cmds.save_yaml("mdat_link", {"container": "/tmp/c", "dataset_path": "/tmp/d"})


def test_submit_persists_wizard_id_and_answers_across_all_kinds(tmp_path, monkeypatch):
    import matformer.interface.server.jobs as jobs_mod

    captured = {}

    def fake_submit_training(params):
        captured["train"] = dict(params)
        return {"run": "train-1", "jobs": ["train-1"]}

    def fake_enqueue(kind, name, project, spec, entrypoint, request=None):
        captured["mdat"] = dict(request or {})
        return SimpleNamespace(id="mdat-1")

    def fake_submit_task(spec, name=None, project=None, **request):
        captured[project or "task"] = dict(request)
        return SimpleNamespace(id=f"{project}-1")

    monkeypatch.setattr(jobs_mod, "submit_training", fake_submit_training)
    monkeypatch.setattr(jobs_mod, "enqueue", fake_enqueue)
    monkeypatch.setattr(jobs_mod, "submit_task", fake_submit_task)
    monkeypatch.setattr("matformer.interface.commands.wizard._wizard_config_dir", lambda: tmp_path)

    cmds = WizardCommands()

    # 1. train
    train_ans = {
        "mode": "scratch", "model_kind": "autoregressive",
        "tokenizer.pretrained_name": "gpt2", "data.data_root": "/tmp/d.jsonl",
        "training.run_name": "r1", "training.project_name": "p1",
    }
    cmds.submit("train", train_ans)
    assert captured["train"]["wizard_id"] == "train"
    assert captured["train"]["wizard_answers"] == train_ans

    # 2. train_sae (submits via _submit_train)
    sae_ans = {
        "source_mode": "virtual", "store_file": "/tmp/a.lmdb",
        "sae_target": "*layer_output", "sae_variant": "topk",
        "training.run_name": "sae1", "training.project_name": "interp",
    }
    cmds.submit("train_sae", sae_ans)
    assert captured["train"]["wizard_id"] == "train_sae"
    assert captured["train"]["wizard_answers"] == sae_ans

    # 3. mdat
    mdat_ans = {"container": "/tmp/c", "dsmap_bits": 8, "modalities": "text"}
    cmds.submit("mdat_create", mdat_ans)
    assert captured["mdat"]["wizard_id"] == "mdat_create"
    assert captured["mdat"]["wizard_answers"] == mdat_ans

    # 4. annotate
    ann_ans = {"model": "hf://org/m", "task": "evaluation", "input": "/tmp/in.jsonl"}
    cmds.submit("annotate", ann_ans)
    assert captured["annotate"]["wizard_id"] == "annotate"
    assert captured["annotate"]["wizard_answers"] == ann_ans

    # 5. collect
    col_ans = {
        "model": "hf://org/m", "data_kind": "mdat", "data.data_root": "/tmp/c",
        "data.mdat_strategy": "s1",
        "output_mode": "activations", "addresses": "*layer_output",
        "store_file": "/tmp/acts.lmdb",
    }
    cmds.submit("collect", col_ans)
    assert captured["collect"]["wizard_id"] == "collect"
    assert captured["collect"]["wizard_answers"] == col_ans


