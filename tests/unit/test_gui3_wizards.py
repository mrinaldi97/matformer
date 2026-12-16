"""Unit tests for gui3 Wizards Engine & Definitions track (fragments, visibility, ranges, lookups, $STORE_ASSETS, new wizards)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from matformer import wizards
from matformer.matformer_configs import MatformerConfigs
from matformer.wizards.cli_runner import run_wizard_interactive
from matformer.interface.commands.wizard import WizardCommands
from matformer.wizards.engine import CATEGORY_ORDER, _test


# ── 1. Fragment Inclusion & Strict MDAT vs Lazy Field Visibility ────────────────────────────────

@pytest.mark.parametrize("wizard_id,base_answers", [
    ("train", {"mode": "scratch", "model_kind": "autoregressive"}),
    ("train_sae", {"source_mode": "live"}),
    ("train_multiprobe", {"source_mode": "live"}),
    ("collect", {}),
    ("eval_benchmark", {}),
    ("word_embeddings", {}),
])
def test_shared_data_fragment_visibility_mdat_vs_lazy(wizard_id, base_answers):
    lazy_only = {
        "data.file_format", "data.text_column", "data.split", "data.hf_config",
        "data.prompt_prefix", "data.system_prompt", "data.tokenize", "data.add_bos",
    }
    mdat_only = {"data.mdat_strategy", "data.mdat_view", "data.iteration_modality"}

    w = wizards.load(wizard_id)
    data_step_id = "corpus" if wizard_id == "word_embeddings" else "data"

    # MDAT selected -> lazy fields strictly hidden, mdat_strategy shown & annotated with lookup
    sch_mdat = wizards.schema(w, {**base_answers, "data_kind": "mdat"})
    step_mdat = next(s for s in sch_mdat["steps"] if s["id"] == data_step_id)
    vis_mdat = {f["name"]: f for f in step_mdat["fields"] if _test(f.get("when"), sch_mdat["values"])}
    assert mdat_only <= set(vis_mdat.keys()), f"{wizard_id} missing MDAT fields: {mdat_only - set(vis_mdat)}"
    assert not (lazy_only & set(vis_mdat.keys())), f"{wizard_id} leaked lazy fields on MDAT: {lazy_only & set(vis_mdat)}"
    assert vis_mdat["data.mdat_strategy"].get("lookup", {}).get("rpc") == "wizard.mdat_strategies"
    assert vis_mdat["data.mdat_strategy"].get("required_when") == {"field": "data_kind", "is": "mdat"}

    # Lazy selected -> mdat fields strictly hidden, lazy fields shown with column lookup
    sch_lazy = wizards.schema(w, {**base_answers, "data_kind": "lazy"})
    step_lazy = next(s for s in sch_lazy["steps"] if s["id"] == data_step_id)
    vis_lazy = {f["name"]: f for f in step_lazy["fields"] if _test(f.get("when"), sch_lazy["values"])}
    assert {"data.file_format", "data.text_column"} <= set(vis_lazy.keys())
    assert not (mdat_only & set(vis_lazy.keys())), f"{wizard_id} leaked MDAT fields on lazy: {mdat_only & set(vis_lazy)}"
    assert vis_lazy["data.text_column"].get("lookup", {}).get("rpc") == "wizard.dataset_columns"
    assert vis_lazy["data.label_column"].get("lookup", {}).get("rpc") == "wizard.dataset_columns"


def test_annotate_hides_lazy_options_when_mdat_and_has_column_lookups():
    w = wizards.load("annotate")
    sch_mdat = wizards.schema(w, {"data_kind": "mdat"})
    step_mdat = next(s for s in sch_mdat["steps"] if s["id"] == "input")
    vis_mdat = {f["name"]: f for f in step_mdat["fields"] if _test(f.get("when"), sch_mdat["values"])}
    assert "dataset" in vis_mdat
    assert "column" not in vis_mdat
    assert "prompt_prefix" not in vis_mdat
    assert "use_chat_template" not in vis_mdat
    assert vis_mdat["label"]["lookup"]["rpc"] == "wizard.dataset_columns"

    sch_lazy = wizards.schema(w, {"data_kind": "lazy", "use_chat_template": True})
    step_lazy = next(s for s in sch_lazy["steps"] if s["id"] == "input")
    vis_lazy = {f["name"]: f for f in step_lazy["fields"] if _test(f.get("when"), sch_lazy["values"])}
    assert "dataset" not in vis_lazy
    assert "column" in vis_lazy and vis_lazy["column"]["lookup"]["rpc"] == "wizard.dataset_columns"
    assert "prompt_prefix" in vis_lazy
    assert vis_lazy["limit"]["default"] == ""


# ── 2. No Bad 0 Defaults & Empty Range Omission ─────────────────────────────────────────────────

def test_optional_range_and_limit_defaults_are_blank_and_omitted():
    # Default values in schema must be "" (never 0) for optional ranges/limits
    train_sch = wizards.schema(wizards.load("train"), {"mode": "scratch", "model_kind": "autoregressive"})
    data_fields = {f["name"]: f for f in next(s for s in train_sch["steps"] if s["id"] == "data")["fields"]}
    for key in ("data.head_samples", "data.partition_start", "data.partition_end"):
        assert data_fields[key]["default"] == "", f"{key} should default to empty string"
        assert data_fields[key].get("optional") is True

    # Blank OR legacy 0 values must NEVER be emitted into YAML (preventing Empty range [0, 0))
    for bad_inputs in (
        {"data.head_samples": "", "data.partition_start": "", "data.partition_end": ""},
        {"data.head_samples": 0, "data.partition_start": 0, "data.partition_end": 0},
        {"data.head_samples": "0", "data.partition_start": "0", "data.partition_end": "0"},
    ):
        plan = wizards.plan(wizards.load("train"), {
            "mode": "scratch", "model_kind": "autoregressive",
            "tokenizer.pretrained_name": "gpt2",
            "data_kind": "mdat", "data.data_root": "/tmp/cont", "data.mdat_strategy": "tok",
            "training.run_name": "r", "training.project_name": "p",
            "training.max_steps": 0,
            **bad_inputs,
        })
        assert plan["errors"] == []
        d0 = plan["config"]["data"][0]
        assert "head_samples" not in d0
        assert "partition_start" not in d0
        assert "partition_end" not in d0
        assert "max_steps" not in plan["config"]["training"]
        cfg = MatformerConfigs.create_configs(stdin=plan["config"])
        cfg.resolve_references()

    # Valid explicit ranges & string integers ARE emitted cleanly as ints
    plan_ok = wizards.plan(wizards.load("train"), {
        "mode": "scratch", "model_kind": "autoregressive",
        "tokenizer.pretrained_name": "gpt2",
        "data_kind": "mdat", "data.data_root": "/tmp/cont", "data.mdat_strategy": "tok",
        "data.head_samples": "250",
        "data.partition_start": "0",
        "data.partition_end": "1000",
        "training.run_name": "r2", "training.project_name": "p",
    })
    assert plan_ok["errors"] == []
    d_ok = plan_ok["config"]["data"][0]
    assert d_ok["head_samples"] == 250
    assert d_ok["partition_start"] == 0
    assert d_ok["partition_end"] == 1000

    # mdat_pretokenize_lazy omits empty/0 partition_start, partition_end, limit
    act_lazy = wizards.action(wizards.load("mdat_pretokenize_lazy"), {
        "file_format": "jsonl", "source": "/tmp/in.jsonl", "tokenizer": "gpt2",
        "output_format": "jsonl", "output": "/tmp/out.jsonl",
        "limit": 0, "partition_start": 0, "partition_end": 0,
    })
    args = act_lazy["commands"][0]["args"]
    assert "limit" not in args and "partition_start" not in args and "partition_end" not in args


# ── 3. Conditional required_when Blocks wizard.next & wizard.submit ─────────────────────────────

def test_conditional_required_when_blocks_next_and_submit():
    cmds = WizardCommands()

    # MDAT without mdat_strategy blocked on both next() and submit()
    mdat_missing = {
        "source_mode": "live", "base_model": "hf://org/m",
        "sae_target": "*layer_output", "sae_variant": "topk",
        "data_kind": "mdat", "data.data_root": "/tmp/c",
        "training.run_name": "sae", "training.project_name": "interp",
    }
    with pytest.raises(ValueError, match="MDAT strategy"):
        cmds.next("train_sae", step_id="data", answers=mdat_missing)
    with pytest.raises(ValueError, match="MDAT strategy"):
        cmds.submit("train_sae", mdat_missing)

    # Providing mdat_strategy unblocks next()
    ok = cmds.next("train_sae", step_id="data", answers={**mdat_missing, "data.mdat_strategy": "tok512"})
    assert ok["ok"] is True
    assert ok["next_step"] == "training"

    # Switching to lazy does NOT require mdat_strategy
    lazy_ok = cmds.next("train_sae", step_id="data", answers={**mdat_missing, "data_kind": "lazy"})
    assert lazy_ok["ok"] is True

    # word_embeddings required_when switches cleanly between columns and dictionary modes
    we_base = {"data_kind": "lazy", "data.data_root": "/tmp/corpus.jsonl", "addresses": "*layer_output"}
    with pytest.raises(ValueError, match="Target words"):
        cmds.next("word_embeddings", step_id="pooling", answers={**we_base, "extraction_mode": "dictionary", "target_words": ""})
    with pytest.raises(ValueError, match="Pooling column"):
        cmds.next("word_embeddings", step_id="pooling", answers={**we_base, "extraction_mode": "columns", "pooling_column": ""})
    assert cmds.next("word_embeddings", step_id="pooling", answers={**we_base, "extraction_mode": "dictionary", "target_words": "cat\ndog"})["ok"] is True


# ── 4. Dynamic Lookups: wizard.mdat_strategies & wizard.dataset_columns ─────────────────────────

def test_dynamic_lookup_mdat_strategies_and_dataset_columns(tmp_path):
    from matformer.data.mdat.container import MDatContainer
    from matformer.data.mdat.mdat import MDat

    cmds = WizardCommands()

    # 1. JSONL columns lookup
    jsonl_file = tmp_path / "sample.jsonl"
    jsonl_file.write_text(
        json.dumps({"text": "the cat sat on the mat", "pooling": "cat", "lemma": "cat"}) + "\n"
        + json.dumps({"text": "I love sweet cats very much!", "pooling": "cats", "label": 1}) + "\n",
        encoding="utf-8",
    )
    res_jsonl = cmds.dataset_columns(str(jsonl_file), data_type="lazy")
    assert res_jsonl["options"] == ["text", "pooling", "lemma", "label"]

    # 2. CSV columns lookup
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("sentence,gold_label,domain\nhello world,pos,news\n", encoding="utf-8")
    res_csv = cmds.dataset_columns(str(csv_file), data_type="lazy")
    assert res_csv["options"] == ["sentence", "gold_label", "domain"]

    # 3. Real temporary MDAT container (empty strategies -> has_tokens False, then with strategy -> True)
    cont_path = tmp_path / "mini_container"
    ds_path = tmp_path / "mini_ds"
    sub = MDat.create_standalone(str(ds_path), name="docs")
    try:
        sub.ingest("jsonl", str(jsonl_file), data_key="text")
    finally:
        sub.container.close()

    cont = MDatContainer.create_new(str(cont_path))
    try:
        cont.link_dataset(str(ds_path), alias="docs")
    finally:
        cont.close()

    # Before adding strategy
    empty_strats = cmds.mdat_strategies(str(cont_path))
    assert empty_strats == {"options": [], "has_tokens": False}

    # Reopen writable (proves mdat_strategies closed cleanly!) and add a strategy row
    cont2 = MDatContainer.load_catalog(str(cont_path), readonly=False)
    try:
        cont2.db.upsert_strategy_row({"strategy_name": "tok1024", "chunk_size": 1024})
    finally:
        cont2.close()

    loaded_strats = cmds.mdat_strategies(str(cont_path))
    assert loaded_strats == {"options": ["tok1024"], "has_tokens": True}

    # MDAT columns lookup (read-only + closed cleanly)
    mdat_cols = cmds.dataset_columns(str(cont_path), data_type="mdat")
    assert "text" in mdat_cols["options"]
    assert "label" in mdat_cols["options"]
    assert "lemma" in mdat_cols["options"]


# ── 5. $STORE_ASSETS Defaults & New Wizards ─────────────────────────────────────────────────────

def test_store_assets_defaults_across_store_wizards():
    checks = [
        ("collect", "collection", "store_file", "$STORE_ASSETS/"),
        ("collect", "vectors", "vector_file", "$STORE_ASSETS/"),
        ("steering_contrastive", "contrast", "source_file", "$STORE_ASSETS/"),
        ("steering_contrastive", "output", "store_file", "$STORE_ASSETS/"),
        ("train", "mode", "store_file", "$STORE_ASSETS/"),
        ("train_sae", "source", "store_file", "$STORE_ASSETS/"),
        ("train_multiprobe", "source", "store_file", "$STORE_ASSETS/"),
        ("word_embeddings", "pooling", "vector_file", "$STORE_ASSETS/"),
    ]
    for wid, step_id, field_name, prefix in checks:
        w = wizards.load(wid)
        step = next(s for s in w["steps"] if s["id"] == step_id)
        field = next(f for f in step["fields"] if f["name"] == field_name)
        assert str(field.get("default") or "").startswith(prefix), (
            f"{wid}.{step_id}.{field_name} default is {field.get('default')!r}, expected {prefix}..."
        )

    # Plan using default $STORE_ASSETS works cleanly with MatformerConfigs
    p_virt = wizards.plan(wizards.load("train_sae"), {
        "source_mode": "virtual",
        "sae_target": "*layer_output",
        "sae_variant": "topk",
        "training.run_name": "sae-store-def",
        "training.project_name": "interp",
    })
    assert p_virt["errors"] == []
    cfg = MatformerConfigs.create_configs(stdin=p_virt["config"])
    cfg.resolve_references()


def test_new_wizards_word_embeddings_and_eval_benchmark(tmp_path, monkeypatch):
    import matformer.interface.server.jobs as jobs_mod

    submitted = []

    def fake_submit_task(spec, name=None, project=None, **request):
        submitted.append({"spec": spec, "name": name, "project": project, **request})
        return SimpleNamespace(id=f"{project}-1")

    monkeypatch.setattr(jobs_mod, "submit_task", fake_submit_task)
    monkeypatch.setattr("matformer.interface.commands.wizard._wizard_config_dir", lambda: tmp_path)

    cmds = WizardCommands()

    # 1. word_embeddings (column spans mode)
    we_ans = {
        "model": "hf://org/model",
        "data_kind": "lazy",
        "data.data_root": "/tmp/wsd.jsonl",
        "extraction_mode": "columns",
        "pooling_column": "target_word",
        "lemma_column": "lemma",
        "addresses": "*.layers.6.layer_output",
    }
    we_plan = cmds.plan("word_embeddings", we_ans)
    assert we_plan["errors"] == []
    assert any("pooling=target_word" in ln and "lemma=lemma" in ln for ln in we_plan["lines"])
    we_res = cmds.submit("word_embeddings", we_ans)
    assert we_res["kind"] == "word_embeddings"
    assert submitted[-1]["spec"]["vectorize"]["pool"] == "in_context"
    assert submitted[-1]["spec"]["vectorize"]["pooling_column"] == "target_word"
    assert submitted[-1]["spec"]["vectorize"]["lemma_column"] == "lemma"

    # 2. eval_benchmark (evaluation + masking)
    ev_ans = {
        "model": "hf://org/model",
        "task_type": "masking",
        "data_kind": "mdat",
        "data.data_root": "/tmp/cont",
        "data.mdat_strategy": "tok1024",
        "masking_mode": "maskerator",
        "masking_ratio": 0.2,
    }
    ev_plan = cmds.plan("eval_benchmark", ev_ans)
    assert ev_plan["errors"] == []
    assert ev_plan["config"]["task"][0]["type"] == "masking"
    assert ev_plan["config"]["task"][0]["masking_ratio"] == 0.2
    assert ev_plan["config"]["data"][0]["type"] == "mdat"
    assert ev_plan["config"]["data"][0]["mdat_strategy"] == "tok1024"
    cfg = MatformerConfigs.create_configs(stdin=ev_plan["config"])
    cfg.resolve_references()
    ev_res = cmds.submit("eval_benchmark", ev_ans)
    assert ev_res["kind"] == "eval" and ev_res["task"] == "masking"


# ── 6. CLI Runner :load Lookup Integration & Full Catalog Integrity ─────────────────────────────

def test_cli_runner_lookup_load_command(tmp_path):
    jsonl = tmp_path / "data.jsonl"
    jsonl.write_text(json.dumps({"body": "hello", "tag": "greet"}) + "\n", encoding="utf-8")

    cmds = WizardCommands()
    submitted = []

    def call(method, params):
        if method == "wizard.context":
            return {"model": None, "loaded": False, "task": None, "tasks": []}
        if method == "wizard.schema":
            return cmds.schema(params["id"], params.get("answers"))
        if method == "wizard.plan":
            return cmds.plan(params["id"], params.get("answers"))
        if method == "wizard.dataset_columns":
            return cmds.dataset_columns(**params)
        if method == "wizard.submit":
            submitted.append(dict(params.get("answers") or {}))
            return {"kind": "eval", "run": "eval-1"}
        raise AssertionError(f"unexpected RPC {method}")

    inputs = iter([
        "hf://org/m",   # step 1: model
        "1",            # step 1: task_type = evaluation
        "",             # step 1: probe_plugin = ""
        "",             # step 1: device = auto
        "1",            # step 2: data_kind = lazy
        str(jsonl),     # step 2: data.data_root
        "",             # step 2: data.file_format = jsonl
        ":load",        # step 2: data.text_column -> run wizard.dataset_columns!
        "1",            # pick option 1 ("body")
        ":skip",        # rest of data step
        ":skip",        # step 3: options
        "y",            # submit
    ])
    outputs = []
    res = run_wizard_interactive(call, "eval_benchmark", input_fn=lambda _: next(inputs), output_fn=outputs.append)
    assert res is not None and res["run"] == "eval-1"
    assert submitted[0]["data.text_column"] == "body"
    assert any("Loaded 2 option(s)." in line for line in outputs)


def test_all_wizard_definitions_categories_steps_and_no_fragments_listed():
    paths = wizards.definitions()
    assert len(paths) >= 17
    assert all(not p.stem.startswith("_") for p in paths)

    cmds = WizardCommands()
    valid_cats = set(CATEGORY_ORDER)
    for path in paths:
        raw = path.read_text("utf-8")
        assert "\u2014" not in raw and "\u2013" not in raw
        w = wizards.load(path.stem)
        assert w["id"] == path.stem
        assert w["category"] in valid_cats
        sch = cmds.schema(w["id"], {})
        assert sch["steps"]
        for step in sch["steps"]:
            vis_focus = [
                f["name"] for f in step["fields"]
                if not f.get("advanced") and _test(f.get("when"), sch["values"])
            ]
            assert len(vis_focus) <= 7, f"{w['id']}.{step['id']} has {len(vis_focus)} focused fields"
