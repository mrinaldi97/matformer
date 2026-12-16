"""Unit tests for the redesigned Data & MDAT GUI workbench and backend ergonomics (CPU, no Tk)."""
from __future__ import annotations

import inspect
import json
import os
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from matformer.interface.commands.mdat import MDatCommands, _resolve_lazy_source
from matformer.data.mdat.mdat import mdat_writer
from matformer.interface.gui.core import mdat as core_mdat
from matformer.interface.gui.core import page as core_page
from matformer.utils.presentations.table import Table

REPO = Path(__file__).resolve().parents[2]
MDAT_TOML = REPO / "matformer" / "interface" / "gui" / "toml" / "pages" / "mdat.toml"
WIZARDS_DIR = REPO / "matformer" / "wizards" / "definitions"


def _load_mdat_spec() -> dict:
    return tomllib.loads(MDAT_TOML.read_text(encoding="utf-8"))


# ── 1. Deep TOML spec & architectural invariants ─────────────────────────────

def test_core_mdat_has_no_tkinter_imports():
    src = (REPO / "matformer" / "interface" / "gui" / "core" / "mdat.py").read_text(encoding="utf-8")
    assert "tkinter" not in src
    assert "ttk" not in src


def test_mdat_toml_deep_spec_validity():
    from matformer.interface.gui.tk import render

    spec = _load_mdat_spec()
    assert spec["page"]["id"] == "mdat"
    assert spec["page"]["title"] == "Data & MDAT"
    assert "open" in spec.get("action", {})

    sources = set(spec.get("source", {}))
    dialogs = set(spec.get("dialog", {}))
    available_wizards = {p.stem for p in WIZARDS_DIR.glob("*.toml")}

    # Ensure both tabs exist and no legacy command_menus remain
    tabs = [n for n in spec["view"] if n.get("type") == "tabs"]
    assert len(tabs) == 1
    tab_names = [c.get("tab") for c in tabs[0]["children"]]
    assert tab_names == ["MDAT Corpus", "Lazy Dataset Explorer"]

    widget_ids = set()

    def collect_ids(node):
        if isinstance(node, dict):
            if node.get("id"):
                widget_ids.add(node["id"])
            for v in node.values():
                collect_ids(v)
        elif isinstance(node, list):
            for v in node:
                collect_ids(v)

    collect_ids(spec["view"])

    def check_cmd_signature(cmd_name: str, args: dict):
        fn = getattr(MDatCommands, cmd_name, None)
        assert callable(fn), f"Unknown MDatCommands method: {cmd_name!r}"
        sig = inspect.signature(fn)
        has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if not has_kwargs:
            valid = set(sig.parameters) - {"self"}
            unknown = set(args) - valid
            assert not unknown, f"mdat.{cmd_name} got unknown args {unknown}; valid={valid}"

    def check_steps(steps):
        for step in steps or []:
            assert isinstance(step, dict)
            if step.get("sep"):
                continue
            if "do" in step and "confirm" not in step and "label" in step:
                check_steps(step["do"])
                continue
            primary = set(step) & set(core_page.PRIMARY)
            assert primary, f"Step lacks valid PRIMARY verb: {step}"
            assert "step" not in step, "Legacy broken `step` verb must not be used"
            assert not str(step.get("call", "")).startswith("do_wizard_"), f"Broken call: {step}"
            if "dialog" in step and isinstance(step["dialog"], str):
                assert step["dialog"] in dialogs, f"Undeclared dialog: {step['dialog']}"
            if "wizard" in step:
                wid = step["wizard"]["id"] if isinstance(step["wizard"], dict) else step["wizard"]
                assert wid in available_wizards, f"Unknown wizard: {wid}"
            if "cmd" in step:
                check_cmd_signature(step["cmd"], step.get("args") or {})
            if step.get("python") == "matformer.interface.gui.core.mdat:submit":
                check_cmd_signature(step["cmd_name"], step.get("args") or {})
            if "clear" in step:
                assert step["clear"] in widget_ids, f"clear targets unknown widget: {step['clear']}"
            if "confirm" in step and "do" in step:
                check_steps(step["do"])

    def walk_view(node):
        if isinstance(node, dict):
            kind = node.get("type")
            if kind:
                assert kind != "command_menus", "Raw command_menus must be removed"
                assert kind in render.BUILDERS, f"Unknown component type: {kind}"
            if node.get("source"):
                assert node["source"] in sources, f"Unknown source: {node['source']}"
            for key in ("do", "menu", "items", "on_select", "on_double"):
                if isinstance(node.get(key), list):
                    check_steps(node[key])
            for key in ("children",):
                if isinstance(node.get(key), list):
                    walk_view(node[key])
        elif isinstance(node, list):
            for item in node:
                walk_view(item)

    walk_view(spec["view"])
    for src in spec["source"].values():
        if src.get("cmd"):
            check_cmd_signature(src["cmd"], src.get("args") or {})
    for act in spec.get("action", {}).values():
        check_steps(act.get("do", []))
    for dname, dspec in spec.get("dialog", {}).items():
        assert dspec.get("fields"), f"Dialog {dname} has no fields"
        check_steps(dspec.get("do", []))


# ── 2. Backend MDAT ergonomics (view_create, strat_create, doc, peek, export) ──

def test_mdat_view_create_strat_create_doc_and_export(tmp_path):
    ds_a = tmp_path / "ds_a"
    ds_b = tmp_path / "ds_b"
    with mdat_writer(str(ds_a)) as w:
        for i in range(6):
            w.write({"text": f"alpha doc {i}", "label": "pos" if i % 2 == 0 else "neg", "idx": i})
    with mdat_writer(str(ds_b)) as w:
        for i in range(4):
            w.write({"text": f"beta doc {i}", "topic": "news"})

    cont_path = tmp_path / "corpus"
    cmds = MDatCommands()
    cmds.create(str(cont_path))
    cmds.link(str(ds_a), alias="alpha")
    cmds.link(str(ds_b), alias="beta")

    # view_create: mode="all" with list selection (like DualList)
    msg_all = cmds.view_create("only_alpha", mode="all", datasets=["alpha"], auto_shuffle=True, activate=True)
    assert "only_alpha" in msg_all and "[active]" in msg_all

    # view_create: mode="head" auto-shuffling default view first
    msg_head = cmds.view_create("top3", mode="head", count=3, source="default", auto_shuffle=True)
    assert "top3" in msg_head

    # view_create: mode="range"
    msg_range = cmds.view_create("slice_1_4", mode="range", start=1, end=4, source="default")
    assert "slice_1_4" in msg_range

    vtbl = cmds.views()
    vnames = {r["view"]: r["docs"] for r in vtbl.asdict()["rows"]}
    assert vnames["only_alpha"] == 6
    assert vnames["top3"] == 3
    assert vnames["slice_1_4"] == 3

    # strat_create without any JSON file (continuous tensor splitter)
    smsg = cmds.strat_create(
        name="cont_128",
        chunk_size=128,
        splitter="chunk_continuous_tensors",
    )
    assert "cont_128" in smsg

    # strat_create for text strips hf:// prefix
    with patch("matformer.data.mdat.strategy.PretokenizationStrategy._initialize_components"), \
         patch("matformer.data.mdat.strategy.PretokenizationStrategy._tokenizer_parameter",
               side_effect=lambda p: {"bos_token_id": 1, "eos_token_id": 2, "mask_token_id": 3, "vocab_size": 32000}[p]):
        tmsg = cmds.strat_create(
            name="tok_512",
            tokenizer="hf://demo/tokenizer",
            chunk_size=512,
            splitter="split_and_tokenize_by_nltk_sentences",
            language="english",
        )
        assert "tok_512" in tmsg

    stbl = cmds.strategies()
    assert isinstance(stbl, Table)
    assert stbl.columns == ["strategy", "tokenizer", "chunk_size", "splitter", "active"]
    by_name = {r["strategy"]: r for r in stbl.asdict()["rows"]}
    assert by_name["cont_128"]["chunk_size"] == 128
    assert by_name["cont_128"]["splitter"] == "chunk_continuous_tensors"
    assert by_name["tok_512"]["tokenizer"] == "demo/tokenizer"
    assert by_name["tok_512"]["chunk_size"] == 512

    # peek with mode="documents+meta" and doc formatting
    ptbl = cmds.peek(dataset="alpha", n=3, offset=1, mode="documents+meta")
    assert ptbl.columns == ["key", "document", "meta"]
    prows = ptbl.asdict()["rows"]
    assert [r["key"] for r in prows] == [1, 2, 3]
    assert "alpha doc 1" in prows[0]["document"]

    detail = cmds.doc(dataset="alpha", key=2)
    assert "alpha #2" in detail
    assert "alpha doc 2" in detail
    assert "label: pos" in detail

    # chunks without active strategy fails loudly with clear message
    with pytest.raises(ValueError, match="strategy"):
        cmds.peek(dataset="alpha", n=2, offset=0, mode="chunks")

    # precompute_dist fails loudly when no strategy is active
    with pytest.raises(ValueError, match="strategy"):
        cmds.precompute_dist(num_workers=2)

    # export txt & jsonl
    txt_out = tmp_path / "out.txt"
    jsonl_out = tmp_path / "out.jsonl"
    cmds.export(view="top3", output=str(txt_out), format="txt", limit=2)
    assert len(txt_out.read_text(encoding="utf-8").strip().splitlines()) == 2
    cmds.export(view="top3", output=str(jsonl_out), format="jsonl", limit=2)
    assert len(jsonl_out.read_text(encoding="utf-8").strip().splitlines()) == 2
    cmds.close()


# ── 3. Lazy Dataset Explorer backend (jsonl, json, csv, tsv, conll, hf, to_mdat) ──

def test_lazy_explorer_formats_and_to_mdat(tmp_path):
    cmds = MDatCommands()

    # JSONL
    jsonl_file = tmp_path / "sample.jsonl"
    jsonl_file.write_text(
        "\n".join(json.dumps({"text": f"sentence {i}", "label": "A" if i < 2 else "B", "score": i})
                  for i in range(5)) + "\n",
        encoding="utf-8",
    )
    tbl = cmds.lazy_peek(str(jsonl_file), n=2, offset=1)
    assert tbl.columns == ["row", "bytes", "text", "label", "fields"]
    rows = tbl.asdict()["rows"]
    assert [r["row"] for r in rows] == [1, 2]
    assert rows[0]["text"] == "sentence 1"
    assert rows[0]["label"] == "A"
    assert rows[1]["label"] == "B"

    doc_txt = cmds.lazy_doc(str(jsonl_file), row=3)
    assert "sentence 3" in doc_txt
    assert "label: B" in doc_txt
    assert "score: 3" in doc_txt

    info = cmds.lazy_info(str(jsonl_file))
    info_map = {r["property"]: r["value"] for r in info.asdict()["rows"]}
    assert info_map["format"] == "jsonl"
    assert info_map["rows"] == "5"
    assert "B:3" in info_map["labels (label)"] and "A:2" in info_map["labels (label)"]

    # JSON array
    json_file = tmp_path / "arr.json"
    json_file.write_text(json.dumps([{"text": "one", "label": 0}, {"text": "two", "label": 1}]), encoding="utf-8")
    jrows = cmds.lazy_peek(str(json_file), n=5).asdict()["rows"]
    assert len(jrows) == 2 and jrows[1]["text"] == "two"

    # CSV & TSV
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("text,label\nhello,pos\nworld,neg\n", encoding="utf-8")
    crows = cmds.lazy_peek(str(csv_file)).asdict()["rows"]
    assert len(crows) == 2 and crows[0]["label"] == "pos"

    tsv_file = tmp_path / "data.tsv"
    tsv_file.write_text("text\tlabel\nfoo\t1\nbar\t0\n", encoding="utf-8")
    trows = cmds.lazy_peek(str(tsv_file)).asdict()["rows"]
    assert len(trows) == 2 and trows[1]["text"] == "bar"

    # CoNLL (standard tab-separated columns: id, form, lemma, upos, xpos)
    conll_file = tmp_path / "ner.conll"
    conll_file.write_text("1\tAlice\talice\tPROPN\tB-PER\n2\twalks\twalk\tVERB\tO\n\n1\tRome\trome\tPROPN\tB-LOC\n", encoding="utf-8")
    nrows = cmds.lazy_peek(str(conll_file)).asdict()["rows"]
    assert len(nrows) == 2 and "B-PER" in nrows[0]["label"]

    # hf:// URI resolution
    assert _resolve_lazy_source("hf://imdb") == ("imdb", "hf", None)
    assert _resolve_lazy_source("hf://wikitext::wikitext-2-raw-v1") == ("wikitext", "hf", "wikitext-2-raw-v1")

    # Convert JSONL -> standalone MDAT via lazy_to_mdat and inspect via MDAT commands
    out_mdat = tmp_path / "converted_mdat"
    conv_msg = cmds.lazy_to_mdat(
        source_path=str(jsonl_file),
        output_dir=str(out_mdat),
        text_column="text",
        label_column="label",
        shuffle=True,
    )
    assert "5 records" in conv_msg
    assert os.path.isdir(out_mdat)

    cmds.open(str(out_mdat))
    opened_rows = cmds.peek(n=5, offset=0, mode="documents+meta").asdict()["rows"]
    assert len(opened_rows) == 5
    assert "sentence 0" in opened_rows[0]["document"]
    cmds.close()

    # Convert TSV -> standalone MDAT too
    tsv_mdat = tmp_path / "tsv_mdat"
    tsv_msg = cmds.lazy_to_mdat(source_path=str(tsv_file), output_dir=str(tsv_mdat), shuffle=True)
    assert "2 records" in tsv_msg


# ── 4. Frontend-independent matformer.interface.gui.core.mdat helpers ──────────────────

def test_gui_core_mdat_submit_and_step_offset():
    calls = []
    toasts = []
    fetched = []
    console_out = []

    class FakeServer:
        name = "local"
        up = True

        def call(self, method, params, cb):
            calls.append((method, params))
            if method == "mdat.start":
                cb({"run": "mdat-job-1"})
            elif params.get("cmd") == "fail_cmd":
                cb(("error", "boom"))
            else:
                cb("View 'v1' created\nExtra line")

    class FakeRenderer:
        def console_clear(self, target):
            console_out.clear()

        def console_put(self, target, text):
            console_out.append(text)

        def show_error(self, app, title, message, detail=None):
            toasts.append(("error_dialog", title, message))

    app = SimpleNamespace(
        server=FakeServer(),
        server_name="local",
        renderer=FakeRenderer(),
        log=lambda *a: None,
        toast=lambda msg, error=False: toasts.append((msg, error)),
        begin_request=lambda *a: None,
        end_request=lambda *a: None,
        toggle_dock=lambda force=False: toasts.append(("dock", force)),
        server_of=lambda name: app.server,
    )

    page = SimpleNamespace(
        app=app,
        renderer=app.renderer,
        data={"offset": 0},
        vars={},
        refs={"doc": object()},
        getters={"container": lambda: "/tmp/corpus", "page_size": lambda: "25", "jump": lambda: "40"},
        context=lambda extra=None: {
            "data": page.data,
            "value": {k: g() for k, g in page.getters.items()},
            "row": {},
            **(extra or {}),
        },
        paint=lambda: None,
        fetch=lambda names=None: fetched.append(names),
        set_value=MagicMock(),
        run_action=MagicMock(),
    )
    host = SimpleNamespace(page=page)

    # Interactive submit -> calls mdat.call, toasts first line, refreshes AFTER answer
    core_mdat.submit(app, host, {
        "answers": {"name": "v1", "empty_field": ""},
        "step": {
            "cmd_name": "view_create",
            "args": {"name": "{answers.name}", "unused": "{answers.empty_field}"},
            "refresh": ["views"],
            "into": "doc",
        },
    })
    assert calls[-1] == ("mdat.call", {"cmd": "view_create", "args": {"name": "v1"}})
    assert fetched[-1] == ["views"]
    assert ("View 'v1' created", False) in toasts
    assert console_out and "View 'v1' created" in console_out[0]

    # Background job submit -> calls mdat.start and opens dock
    core_mdat.submit(app, host, {
        "answers": {"as_job": True, "strategy": "s1"},
        "step": {"cmd_name": "pretok_all", "args": {"strategy": "{answers.strategy}"}},
    })
    assert calls[-1][0] == "mdat.start"
    assert calls[-1][1]["container"] == "/tmp/corpus"
    assert calls[-1][1]["commands"] == [{"cmd": "pretok_all", "args": {"strategy": "s1"}}]
    assert ("pretok_all: queued as mdat-job-1", False) in toasts

    # Pagination step_offset: next, prev, jump, first
    fetched.clear()
    core_mdat.step_offset(app, page, {"step": {"mode": "next", "refresh": "docs"}})
    assert page.data["offset"] == 25 and fetched[-1] == ["docs"]

    core_mdat.step_offset(app, page, {"step": {"mode": "prev", "refresh": "docs"}})
    assert page.data["offset"] == 0

    core_mdat.step_offset(app, page, {"step": {"mode": "prev", "refresh": "docs"}})
    assert page.data["offset"] == 0  # clamped at 0

    core_mdat.step_offset(app, page, {"step": {"mode": "jump", "from_entry": "jump", "refresh": "docs"}})
    assert page.data["offset"] == 40

    core_mdat.step_offset(app, page, {"step": {"mode": "first", "refresh": "docs"}})
    assert page.data["offset"] == 0
