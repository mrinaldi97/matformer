"""Unit tests for MDAT raw ingestion + transforms, GenerativeDataset, and split data/mdat commands."""
from __future__ import annotations

import json
import os
import pytest

from matformer.interface.commands.data import DataCommands
from matformer.data.generative_dataset import (
    GENERATIVE_ENGINES,
    GenerativeDataset,
    register_generative_engine,
)
from matformer.data.lazy_dataset import LabelResolver, LazyIterableDataset
from matformer.data.matformer_data_module import GenerativeDataModule, LazyDataModule
from matformer.data.mdat import (
    MDat,
    MDatContainer,
    MissingTransformFunction,
    TransformFunctionNotFound,
    mdat_reader,
    mdat_writer,
)
from matformer.interface.commands.mdat import MDatCommands
from matformer.dataclasses.data_dataclasses import (
    GenerativeDataModuleConfig,
    LazyDataModuleConfig,
)
from matformer.matformer_registry import registry


# ── Helpers ───────────────────────────────────────────────────────────────────

class _FakeTokenizer:
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2

    def encode(self, text, add_bos=True, add_eos=False, **kwargs):
        words = text if isinstance(text, list) else str(text).split()
        ids = ([1] if add_bos else []) + [10 + (abs(hash(w)) % 90) for w in words] + ([2] if add_eos else [])
        out = {"input_ids": [ids]}
        if kwargs.get("return_word_ids"):
            wids = ([None] if add_bos else []) + list(range(len(words))) + ([None] if add_eos else [])
            out["word_ids"] = [wids]
        return out


_CUSTOM_SPLITTER_CODE = """
class WhitespaceSplitter:
    def __init__(self, chunk_size=16, tokenizer=None, **kwargs):
        self.chunk_size = chunk_size

    def __call__(self, document):
        text = document if isinstance(document, str) else document.get("data", "")
        tokens = [10 + (sum(ord(c) for c in w) % 200) for w in str(text).split()]
        if not tokens:
            tokens = [10]
        chunks = [(i, min(i + self.chunk_size, len(tokens))) for i in range(0, len(tokens), self.chunk_size)]
        return {"tokens": tokens, "chunks": chunks}
"""


def _write_custom_splitter(container: MDatContainer):
    os.makedirs(container.functions_path, exist_ok=True)
    with open(os.path.join(container.functions_path, "ws_splitter.py"), "w", encoding="utf-8") as f:
        f.write(_CUSTOM_SPLITTER_CODE)


def _strategy_spec(name: str, transform_fn=None):
    return {
        "strategy_name": name,
        "tokenizer_type": "none",
        "tokenizer_name": "",
        "vocab_size": 255,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "mask_token_id": None,
        "splitter_class": "WhitespaceSplitter",
        "splitter_init": {},
        "modality": "text",
        "chunk_size": 8,
        "wants_from_db": ["data"],
        "wants_raw": True,
        "returns": ["tokens", "chunks"],
        "required_databases": ["tokens", "chunks"],
        "transform_fn": transform_fn,
    }


SAMPLE_FORUM_ROWS = [
    {
        "title": "Hello",
        "messages": [{"user": "foo", "text": "bar"}, {"user": "baz", "text": "qux"}],
        "id": 1234,
    },
    {
        "title": "Second",
        "messages": [{"user": "alice", "text": "world"}],
        "id": 5678,
    },
]

FORUM_JINJA = (
    "[T]{{ title }}[/T]"
    "{% for msg in messages %} [P]{{ msg.user }}:{{ msg.text }}[/P]{% endfor %}"
)


# ── Part 1: MDAT Raw Ingestion & Transform Functions ─────────────────────────

def test_mdat_raw_ingestion_modalities_and_transforms(tmp_path):
    jl = tmp_path / "forums.jsonl"
    jl.write_text("\n".join(json.dumps(r) for r in SAMPLE_FORUM_ROWS) + "\n", encoding="utf-8")

    ds_path = str(tmp_path / "forums.mdat")
    ds = MDat.create_standalone(ds_path, name="forums", raw=True)
    ds.ingest("jsonl", str(jl), raw=True, progress_bar=False)
    assert ds.is_raw
    assert "data" not in ds.storage_db
    assert len(ds) == 2

    # Raw iteration yields untouched dicts
    ds.set_iteration_modality("raw")
    assert [x["object"] for x in ds] == SAMPLE_FORUM_ROWS

    # Text iteration fails loudly before a transform is set
    ds.set_iteration_modality("text")
    with pytest.raises(MissingTransformFunction):
        next(iter(ds))

    # Pretokenization fails loudly before a transform is set
    _write_custom_splitter(ds.container)
    ds.container.register_strategy("ws_default", _strategy_spec("ws_default"))
    with pytest.raises(MissingTransformFunction):
        ds.pretokenize("ws_default", parallel=False, progress_bar=False)

    # Register Jinja2 from .jinja file AND Python from callable + source
    jinja_file = tmp_path / "posts.jinja"
    jinja_file.write_text(FORUM_JINJA, encoding="utf-8")
    ds.register_transform_fn("stringify_posts", str(jinja_file), description="Forum Jinja template")

    def to_compact(data):
        return f"{data['title'].upper()}#{data['id']}"

    ds.register_transform_fn("stringify_compact", to_compact)

    # Invalid template fails loudly on registration
    with pytest.raises(Exception):
        ds.register_transform_fn("bad_tpl", "{% if unclosed", kind="jinja")

    # Unknown transform fails loudly on assignment
    with pytest.raises(TransformFunctionNotFound):
        ds.container.set_default_transform_fn("forums", "does_not_exist")

    # Persist default transform
    ds.container.set_default_transform_fn("forums", "stringify_posts")
    ds.shuffle("default")
    ds.container.close()

    # Reopen: persisted default still active
    c = MDatContainer.load_dataset(ds_path)
    c.set_iteration_modality("text", with_meta=False)
    rendered = sorted(x["object"] for x in c)
    assert rendered == sorted([
        "[T]Hello[/T] [P]foo:bar[/P] [P]baz:qux[/P]",
        "[T]Second[/T] [P]alice:world[/P]",
    ])

    # With full metadata reports transform_fn
    c.set_iteration_modality("text", with_meta=True)
    first = next(iter(c))
    assert first["metadata"]["transform_fn"] == "stringify_posts"
    c.stop_prefetch()

    # Temporary override does not persist across close/reopen
    c.set_transform_fn("forums", "stringify_compact")
    c.set_iteration_modality("text", with_meta=False)
    temp_rendered = sorted(x["object"] for x in c)
    assert temp_rendered == ["HELLO#1234", "SECOND#5678"]
    c.close()

    c2 = MDatContainer.load_dataset(ds_path)
    assert c2["forums"].active_transform_fn == "stringify_posts"
    c2.close()


def test_mdat_raw_pretokenize_override_sync_and_linked(tmp_path):
    ds_path = str(tmp_path / "standalone_raw.mdat")
    with mdat_writer(ds_path, raw=True, name="forums") as w:
        for r in SAMPLE_FORUM_ROWS:
            w.write(r)

    c = MDatContainer.load_dataset(ds_path)
    _write_custom_splitter(c)
    c.register_transform_fn("fmt_full", FORUM_JINJA, kind="jinja")
    c.register_transform_fn("fmt_short", "lambda d: d['title']", kind="python")
    c.set_default_transform_fn("forums", "fmt_full")

    c.register_strategy("strat_default", _strategy_spec("strat_default"))
    c.register_strategy("strat_short", _strategy_spec("strat_short", transform_fn="fmt_short"))

    entry = c["forums"]
    res1 = entry.pretokenize("strat_default", parallel=False, progress_bar=False)
    res2 = entry.pretokenize("strat_short", parallel=False, progress_bar=False)
    assert res1["transform_fn"] == "fmt_full"
    assert res2["transform_fn"] == "fmt_short"
    assert res1["total_tokens"] > res2["total_tokens"]

    # Database entries record which transform_fn generated each pretokenization
    st1 = c.db.get_strategy_datasets("strat_default", entry.config_id)
    st2 = c.db.get_strategy_datasets("strat_short", entry.config_id)
    assert st1["transform_fn"] == "fmt_full"
    assert st2["transform_fn"] == "fmt_short"

    # Append a new raw row and sync: each strategy remembers its own transform_fn
    extra_jl = tmp_path / "extra.jsonl"
    extra_jl.write_text(json.dumps({"title": "Third", "messages": [{"user": "u", "text": "a b c"}], "id": 9}) + "\n")
    entry.append("jsonl", str(extra_jl), progress_bar=False)
    assert len(entry) == 3

    c.sync_strategy("strat_default", parallel=False)
    c.sync_strategy("strat_short", parallel=False)
    assert c.db.get_strategy_datasets("strat_default", entry.config_id)["transform_fn"] == "fmt_full"
    assert c.db.get_strategy_datasets("strat_short", entry.config_id)["transform_fn"] == "fmt_short"
    assert c.db.get_strategy_datasets("strat_default", entry.config_id)["processed_docs"] == 3
    c.close()

    # Link standalone raw MDAT into a host container and verify mirroring
    host_path = str(tmp_path / "host_container")
    host = MDatContainer.create_new(host_path)
    host.link_dataset(ds_path, alias="forums_linked")
    assert {t["name"] for t in host.list_transform_fns()} == {"fmt_full", "fmt_short"}
    assert host["forums_linked"].default_transform_fn == "fmt_full"
    linked_id = host.db.get_dsmap("name", "forums_linked")
    assert host.db.get_strategy_datasets("strat_short", linked_id)["transform_fn"] == "fmt_short"
    host.close()


def test_mdat_reader_raw_and_classic_backcompat(tmp_path):
    # Classic text+meta dataset still works identically
    classic_path = str(tmp_path / "classic.mdat")
    with mdat_writer(classic_path, data_column="text") as w:
        w.write({"text": "hello world", "label": 1})
    with mdat_reader(classic_path) as r:
        assert list(r) == [{"text": "hello world", "label": 1}]

    # Raw dataset returns original dict verbatim, or adds rendered text if transform_fn given
    raw_path = str(tmp_path / "raw_r.mdat")
    with mdat_writer(raw_path, raw=True) as w:
        w.write(SAMPLE_FORUM_ROWS[0])
    c = MDatContainer.load_dataset(raw_path)
    c.register_transform_fn("t1", "Title: {{ title }}", kind="jinja")
    c.close()
    with mdat_reader(raw_path) as r:
        assert list(r) == [SAMPLE_FORUM_ROWS[0]]
    with mdat_reader(raw_path, transform_fn="t1", data_column="rendered") as r:
        rows = list(r)
        assert rows[0]["rendered"] == "Title: Hello"
        assert rows[0]["id"] == 1234


# ── Part 2: Streaming Base & GenerativeDataset ───────────────────────────────

PROLOG_MATH = """
:- use_module(library(random)).

generate_math(S) :-
    (mf_var(max_val, Max) -> true ; Max = 100),
    random_between(0, Max, A),
    random_between(0, Max, B),
    Sum is A + B,
    format(string(S), "Random: ~w + ~w = ~w", [A, B, Sum]).
"""


def test_generative_prolog_inline_file_vars_and_seeding(tmp_path):
    cfg = GenerativeDataModuleConfig(
        engine="prolog",
        program=PROLOG_MATH,
        entry="generate_math",
        num_samples=6,
        seed=123,
        variables={"max_val": 10},
        tokenize=False,
    )
    ds = GenerativeDataset(cfg)
    s1 = ds.sample(4)
    s2 = ds.sample(4)
    assert s1 == s2  # deterministic seeding
    assert len(s1) == 4
    assert all(r["text"].startswith("Random: ") for r in s1)

    # Temporary override does not mutate config
    big = ds.sample(3, variables={"max_val": 10000})
    assert ds.data_config.variables == {"max_val": 10}
    assert any(int(r["text"].split("=")[1].strip()) > 20 for r in big)

    # Live variable update via set_variables and set_seed
    ds.set_variables(max_val=5)
    assert ds.data_config.variables["max_val"] == 5
    ds.set_seed(999)
    assert ds.data_config.seed == 999
    assert ds.sample(3) == ds.sample(3)

    # From .pl file with external_data loaded from .txt
    pl_file = tmp_path / "names.pl"
    pl_file.write_text(
        ":- use_module(library(random)).\n"
        "greet(S) :- mf_var(names, L), random_member(Name, L), format(string(S), \"Hi ~w\", [Name]).\n",
        encoding="utf-8",
    )
    names_txt = tmp_path / "names.txt"
    names_txt.write_text("Ada\nGrace\n", encoding="utf-8")

    cfg_file = GenerativeDataModuleConfig(
        data_root=str(pl_file),
        engine="prolog",
        entry="greet",
        num_samples=4,
        seed=7,
        external_data={"names": str(names_txt)},
        tokenize=False,
    )
    ds_file = GenerativeDataset(cfg_file)
    got = ds_file.sample(4)
    assert all(r["text"] in ("Hi Ada", "Hi Grace") for r in got)


def test_generative_python_datamodule_collation_and_to_mdat(tmp_path):
    def synth_gen(rng, n, prefix, topics):
        for i in range(n or 10):
            topic = rng.choice(topics)
            yield {"text": f"{prefix} {topic} item {i}", "label": topic, "idx": i}

    cfg = GenerativeDataModuleConfig(
        engine="python",
        program=synth_gen,
        num_samples=6,
        seed=99,
        variables={"prefix": "Study"},
        external_data={"topics": ["math", "logic"]},
        task="sentence-level",
        label_column="label",
        batch_size=3,
        max_seq_len=32,
        precompute_len=True,
        keep_metadata=True,
    )
    dm = GenerativeDataModule(cfg, tokenizer=_FakeTokenizer())
    dm.setup()
    assert len(dm) == 6
    l2i, _ = dm.get_label_maps()
    assert set(l2i.keys()) == {"logic", "math"}

    batches = list(dm.train_dataloader())
    assert len(batches) == 2
    assert batches[0].batch_size == 3
    assert "labels" in batches[0].attributes
    assert len(batches[0].attributes["metadata"]) == 3

    # Materialize generative dataset directly into raw MDAT, then render via Jinja2 transform!
    out_mdat = str(tmp_path / "gen_raw.mdat")
    res = dm.to_mdat(out_mdat, limit=4, raw=True, shuffle=True)
    assert res["records"] == 4
    c = MDatContainer.load_dataset(out_mdat)
    ds_name = c.list_datasets()[0]
    assert c[ds_name].is_raw
    c.register_transform_fn("fmt", "[{{ label }}] {{ text }}", kind="jinja")
    c.set_default_transform_fn(ds_name, "fmt")
    c.set_iteration_modality("text")
    texts = [item["object"] for item in c]
    assert len(texts) == 4 and all(t.startswith("[") for t in texts)
    c.close()


def test_generative_custom_engine_and_unbounded_stream():
    @register_generative_engine("_test_echo")
    def _echo_engine(*, variables, limit, **kwargs):
        i = 0
        while limit is None or i < limit:
            yield {"text": f"{variables.get('tag', 'x')}:{i}"}
            i += 1

    try:
        cfg = GenerativeDataModuleConfig(engine="_test_echo", variables={"tag": "ok"}, tokenize=False)
        ds = GenerativeDataset(cfg)
        assert ds.compute_length() is None
        with pytest.raises(TypeError):
            len(ds)
        assert [r["text"] for r in ds.sample(3)] == ["ok:0", "ok:1", "ok:2"]
    finally:
        GENERATIVE_ENGINES.pop("_test_echo", None)


def test_lazy_backcompat_with_shared_base(tmp_path):
    jl = tmp_path / "sample.jsonl"
    jl.write_text(
        json.dumps({"text": "alpha beta", "y": "pos"}) + "\n"
        + json.dumps({"text": "gamma delta", "y": "neg"}) + "\n",
        encoding="utf-8",
    )
    cfg = LazyDataModuleConfig(
        data_root=str(jl),
        file_format="jsonl",
        task="sentence-level",
        label_column="y",
        batch_size=2,
        max_seq_len=16,
    )
    assert LabelResolver is not None
    dm = LazyDataModule(cfg, tokenizer=_FakeTokenizer())
    dm.setup()
    assert dm.lazy_dataset is dm.dataset
    assert isinstance(dm.lazy_dataset, LazyIterableDataset)
    assert len(dm) == 2
    assert len(dm.sample(2)) == 2
    batches = list(dm.train_dataloader())
    assert len(batches) == 1 and batches[0].batch_size == 2


# ── Part 3: Split Commands & Wizards Integration ─────────────────────────────

def test_split_commands_and_mdat_transform_commands(tmp_path):
    # Registry exposes both data and mdat command namespaces + generative dataclass
    assert "data" in registry.list_commands()
    assert "mdat" in registry.list_commands()
    assert "generative" in registry.registry["data"].variants

    # DataCommands: generative sampling + materialization
    dcmds = DataCommands()
    tbl = dcmds.gen_sample(
        engine="prolog",
        program=PROLOG_MATH,
        entry="generate_math",
        n=3,
        seed=5,
        variables='{"max_val": 20}',
    )
    assert len(tbl.rows) == 3

    gen_mdat = str(tmp_path / "from_gen_cmd.mdat")
    msg = dcmds.gen_to_mdat(
        output_dir=gen_mdat,
        engine="python",
        program="def generate(i): return {'title': f'T{i}', 'body': f'B{i}'}",
        num_samples=3,
        raw=True,
    )
    assert "Generated 3 records" in msg

    # MDatCommands inherits DataCommands and adds transform commands
    mcmds = MDatCommands()
    assert hasattr(mcmds, "lazy_peek") and hasattr(mcmds, "gen_sample")
    mcmds.open(gen_mdat)
    mcmds.transform_add("render", "{{ title }}: {{ body }}", kind="jinja", description="join")
    tf_tbl = mcmds.transforms()
    tf_rows = [dict(zip(tf_tbl.columns, r)) for r in tf_tbl.rows]
    assert len(tf_rows) == 1 and tf_rows[0]["name"] == "render"

    preview = mcmds.transform_preview(name="render", key=0)
    assert preview == "T0: B0"

    mcmds.transform_set(name="render", default=True)
    ds_tbl = mcmds.ls_datasets()
    ds_rows = [dict(zip(ds_tbl.columns, r)) for r in ds_tbl.rows]
    assert ds_rows[0]["transform"] == "render"

    raw_peek = mcmds.peek(n=2, offset=0, mode="raw")
    peek_rows = [dict(zip(raw_peek.columns, r)) for r in raw_peek.rows]
    assert len(peek_rows) == 2
    assert '"title"' in peek_rows[0]["document"]

    raw_doc = mcmds.doc(key=1, raw=True)
    assert json.loads(raw_doc) == {"title": "T1", "body": "B1"}

    mcmds.close()


def test_mdat_missing_pretok_db_warns_at_init_and_raises_on_access(tmp_path, capsys):
    import shutil

    ds_path = str(tmp_path / "pruned_pretok.mdat")
    with mdat_writer(ds_path, data_column="text", name="corpus") as w:
        w.write({"text": "one two three four"})
        w.write({"text": "five six seven eight"})

    c = MDatContainer.load_dataset(ds_path)
    _write_custom_splitter(c)
    c.register_strategy("strat_keep", _strategy_spec("strat_keep"))
    c.register_strategy("strat_drop", _strategy_spec("strat_drop"))
    c["corpus"].pretokenize("strat_keep", parallel=False, progress_bar=False)
    c["corpus"].pretokenize("strat_drop", parallel=False, progress_bar=False)
    c.shuffle("default")
    c.close()

    # Physically remove strat_drop's pretokenization directory from disk
    dropped_dir = os.path.join(ds_path, "pretok", "strat_drop")
    shutil.rmtree(dropped_dir)
    assert not os.path.exists(dropped_dir)

    # Reopening does NOT raise, but prints a clear warning
    capsys.readouterr()
    c2 = MDatContainer.load_dataset(ds_path, readonly=False)
    captured = capsys.readouterr().out
    assert "WARNING" in captured and "strat_drop" in captured
    assert "strat_drop" in c2["corpus"].missing_pretok

    # Raw text iteration & intact strategy still work cleanly
    c2.set_iteration_modality("text")
    assert len(list(c2)) == 2
    c2.set_strategy("strat_keep")
    c2.set_iteration_modality("chunked_tokens")
    assert len(list(c2)) >= 2

    # Accessing the missing strategy raises FileNotFoundError and does NOT recreate empty DB files
    with pytest.raises(FileNotFoundError, match="strat_drop"):
        c2.set_strategy("strat_drop")
    assert not os.path.exists(dropped_dir)
    c2.close()

    # Commands check() and stats() report the missing files cleanly
    mcmds = MDatCommands()
    mcmds.open(ds_path, readonly=True)
    chk = mcmds.check()
    chk_rows = [dict(zip(chk.columns, r)) for r in chk.rows]
    assert any(r["status"] == "MISSING_FILES" and "strat_drop" in r["target"] for r in chk_rows)
    st = mcmds.stats()
    st_rows = [dict(zip(st.columns, r)) for r in st.rows]
    by_strat = {r["strategy"]: r for r in st_rows}
    assert by_strat["strat_drop"]["finalized"] == "MISSING"
    assert by_strat["strat_keep"]["finalized"] == "yes"
    mcmds.close()


def test_example_prolog_math_generator():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    pl_path = os.path.join(repo_root, "examples", "math_generator.pl")
    assert os.path.isfile(pl_path)

    for fld in ("N", "Z", "Q", "R", "C"):
        cfg = GenerativeDataModuleConfig(
            data_root=pl_path,
            engine="prolog",
            num_samples=4,
            seed=42,
            variables={"field": fld, "digits": 2, "option": "as_pretrain"},
            tokenize=False,
        )
        rows = GenerativeDataset(cfg).sample(4)
        assert len(rows) == 4
        assert all("=" in r["text"] for r in rows), (fld, rows)

    # Benchmark regression mode
    cfg_reg = GenerativeDataModuleConfig(
        data_root=pl_path,
        engine="prolog",
        num_samples=4,
        seed=11,
        variables={
            "field": "Z",
            "digits": 2,
            "tasks": ["sum", "substraction", "multiplication"],
            "option": "as_benchmark",
            "eval_task": "regression",
        },
        tokenize=False,
    )
    reg_rows = GenerativeDataset(cfg_reg).sample(4)
    assert all(isinstance(r["label"], (int, float)) and r["text"].startswith("Compute:") for r in reg_rows)

    # Benchmark yes_no mode
    cfg_yn = GenerativeDataModuleConfig(
        data_root=pl_path,
        engine="prolog",
        num_samples=6,
        seed=13,
        variables={"field": "N", "digits": 1, "option": "as_benchmark", "eval_task": "yes_no"},
        tokenize=False,
    )
    yn_rows = GenerativeDataset(cfg_yn).sample(6)
    assert all(r["label"] in ("yes", "no") and r["text"].startswith("Is ") for r in yn_rows)

    # Modular addition (grokking / mechanistic interpretability)
    cfg_mod_pt = GenerativeDataModuleConfig(
        data_root=pl_path,
        engine="prolog",
        num_samples=5,
        seed=17,
        variables={"tasks": ["modular_addition"], "modulus": 97, "option": "as_pretrain"},
        tokenize=False,
    )
    mod_pt = GenerativeDataset(cfg_mod_pt).sample(5)
    assert len(mod_pt) == 5 and all("mod 97 =" in r["text"] for r in mod_pt)

    cfg_mod_bench = GenerativeDataModuleConfig(
        data_root=pl_path,
        engine="prolog",
        num_samples=5,
        seed=17,
        variables={"tasks": ["mod_add"], "modulus": 113, "option": "as_benchmark", "eval_task": "regression"},
        tokenize=False,
    )
    mod_bench = GenerativeDataset(cfg_mod_bench).sample(5)
    for r in mod_bench:
        assert r["task"] == "modular_addition" and r["modulus"] == 113
        assert (r["a"] + r["b"]) % 113 == r["label"]


def test_generative_comment_schema_parser_and_export_commands(tmp_path):
    from matformer.data.generative_dataset import parse_generative_schema

    dcmds = DataCommands()
    ex_tbl = dcmds.gen_examples()
    ex_names = [dict(zip(ex_tbl.columns, r))["name"] for r in ex_tbl.rows]
    assert "math_generator.pl" in ex_names and "wordnet.pl" in ex_names

    # Inspect math_generator.pl by example name
    info = dcmds.gen_inspect(path="math_generator.pl")
    assert info["engine"] == "prolog"
    assert info["entry"] == "generate"
    by_name = {f["name"]: f for f in info["fields"]}
    assert by_name["field"]["kind"] == "radio" and "N" in by_name["field"]["options"]
    assert by_name["digits"]["kind"] == "slider" and by_name["digits"]["min"] == 1
    assert by_name["tasks"]["kind"] == "multi" and "modular_addition" in by_name["tasks"]["options"]
    assert by_name["modulus"]["kind"] == "int" and info["defaults"]["modulus"] == 97

    # Also parses Python # @var annotations
    py_schema = parse_generative_schema(
        "# @title PyDemo\n# @entry gen\n"
        "# @var k kind=slider default=3 min=1 max=10 step=1\n"
        "# @var flag kind=bool default=true\n"
    )
    assert py_schema["title"] == "PyDemo" and py_schema["entry"] == "gen"
    assert py_schema["defaults"] == {"k": 3, "flag": True}

    # Export JSONL both to server file and as inline string (for local GUI save)
    out_jsonl = str(tmp_path / "mod_add.jsonl")
    msg = dcmds.gen_export(
        output=out_jsonl,
        engine="prolog",
        path="examples/math_generator.pl",
        num_samples=4,
        seed=42,
        variables={"tasks": ["modular_addition"], "modulus": 97, "option": "as_benchmark", "eval_task": "regression"},
    )
    assert "Exported 4 records (jsonl)" in msg
    lines = [json.loads(line) for line in open(out_jsonl, encoding="utf-8") if line.strip()]
    assert len(lines) == 4 and all(r["task"] == "modular_addition" for r in lines)

    inline_jsonl = dcmds.gen_export(
        output="",
        engine="prolog",
        path="examples/math_generator.pl",
        num_samples=3,
        seed=42,
        variables={"tasks": ["modular_addition"], "modulus": 97, "option": "as_pretrain"},
    )
    inline_rows = [json.loads(line) for line in inline_jsonl.splitlines() if line.strip()]
    assert len(inline_rows) == 3 and all("mod 97 =" in r["text"] for r in inline_rows)

    # Save edited program to disk
    saved_pl = str(tmp_path / "custom.pl")
    save_msg = dcmds.gen_save_program(saved_pl, "% @var n kind=int default=5\ngenerate(\"ok\").\n")
    assert "Saved program" in save_msg and os.path.isfile(saved_pl)

    # Paging via gen_sample(start=...)
    p0 = dcmds.gen_sample(engine="prolog", path="examples/math_generator.pl", n=3, start=0, seed=42)
    p1 = dcmds.gen_sample(engine="prolog", path="examples/math_generator.pl", n=3, start=3, seed=42)
    p_all = dcmds.gen_sample(engine="prolog", path="examples/math_generator.pl", n=6, start=0, seed=42)
    assert [r[1] for r in p0.rows] + [r[1] for r in p1.rows] == [r[1] for r in p_all.rows]
    assert [r[0] for r in p1.rows] == [3, 4, 5]


def test_prolog_packs_env_directives_and_multilang_examples(tmp_path, monkeypatch):
    from matformer.data.generative_dataset import check_prolog_dependencies, list_installed_prolog_packs

    dcmds = DataCommands()

    # list_installed_prolog_packs works cleanly without PrologError
    installed = list_installed_prolog_packs()
    assert isinstance(installed, list)

    # wordnet.pl declares @pack wordnet (library=wn) and @env WNDB (file=wn_s.pl)
    wn_info = dcmds.gen_inspect(path="wordnet.pl")
    assert any(p["name"] == "wordnet" and p.get("library") == "wn" for p in wn_info["packs"])
    assert any(e["var"] == "WNDB" and e.get("file") == "wn_s.pl" for e in wn_info["envs"])

    # Incomplete dir (exists on disk, missing required wn_s.pl) produces clear warning
    incomplete_dir = tmp_path / "incomplete_wn"
    incomplete_dir.mkdir()
    monkeypatch.setenv("WNDB", str(incomplete_dir))
    monkeypatch.setenv("MATFORMER_ASSETS", str(tmp_path / "empty_assets"))
    dep_inc = check_prolog_dependencies(
        "% @pack __nonexistent_pack__\n"
        "% @env WNDB default=/nonexistent/wn file=wn_s.pl doc=\"WordNet Prolog DB\"\n"
    )
    assert dep_inc["envs"][0]["source"] == "incomplete"
    assert any("wn_s.pl" in w for w in dep_inc["warnings"])
    assert any("__nonexistent_pack__" in w for w in dep_inc["warnings"])

    packs_tbl = dcmds.prolog_packs(path="examples/wordnet.pl")
    pack_rows = [dict(zip(packs_tbl.columns, r)) for r in packs_tbl.rows]
    assert any(r["kind"] == "required_pack" and r["name"] == "wordnet" for r in pack_rows)
    assert any(r["kind"] == "env" and r["name"] == "WNDB" for r in pack_rows)

    # Auto-detection from $MATFORMER_ASSETS/wordnet (containing wn_s.pl) works without root!
    fake_assets = tmp_path / "assets"
    fake_wndb = fake_assets / "wordnet"
    fake_wndb.mkdir(parents=True)
    (fake_wndb / "wn_s.pl").write_text("% dummy\n", encoding="utf-8")
    monkeypatch.setenv("MATFORMER_ASSETS", str(fake_assets))
    monkeypatch.delenv("WNDB", raising=False)

    wn_info2 = dcmds.gen_inspect(path="wordnet.pl")
    wndb_entry = next(e for e in wn_info2["envs"] if e["var"] == "WNDB")
    assert wndb_entry["exists"] is True and wndb_entry["source"] == "assets"

    # Explicit env override via prolog_pack_install persists to prolog_env.json
    custom_dir = tmp_path / "custom_wn"
    custom_dir.mkdir()
    res = dcmds.prolog_pack_install(env_var="WNDB", env_path=str(custom_dir))
    assert "WNDB" in res and os.environ.get("WNDB") == str(custom_dir)

    # Restore clean env (without the empty dummy wn_s.pl) before sampling wordnet.pl
    monkeypatch.setenv("MATFORMER_ASSETS", str(tmp_path / "empty_assets"))
    monkeypatch.delenv("WNDB", raising=False)

    # Multi-language templates across en, it, fr, es, de for both math & wordnet
    expected_math_prefix = {"en": "Compute:", "it": "Calcola:", "fr": "Calculez", "es": "Calcula:", "de": "Berechne:"}
    for lang, prefix in expected_math_prefix.items():
        ds_m = GenerativeDataset(GenerativeDataModuleConfig(
            data_root="examples/math_generator.pl", engine="prolog", seed=5, tokenize=False,
            variables={"option": "as_benchmark", "eval_task": "regression", "lang": lang},
        ))
        row = ds_m.sample(1)[0]
        assert row["text"].startswith(prefix), (lang, row)

    expected_wn_yn = {"en": "True or false:", "it": "Vero o falso:", "fr": "Vrai ou faux", "es": "Verdadero o falso:", "de": "Wahr oder falsch:"}
    for lang, prefix in expected_wn_yn.items():
        ds_w = GenerativeDataset(GenerativeDataModuleConfig(
            data_root="examples/wordnet.pl", engine="prolog", seed=5, tokenize=False,
            variables={"option": "as_benchmark", "eval_task": "yes_no", "lang": lang},
        ))
        row = ds_w.sample(1)[0]
        assert row["text"].startswith(prefix), (lang, row)


def test_gui_core_gen_history_navigation():
    from matformer.interface.gui.core import mdat as gui_mdat

    class _DummyTable:
        def __init__(self):
            self.refreshed = 0
        def refresh(self):
            self.refreshed += 1

    class _DummyRenderer:
        def __init__(self):
            self.detail = ""
        def console_set(self, _w, text):
            self.detail = text

    class _DummyServer:
        up = True
        name = "local"
        def call(self, _rpc, params, cb):
            start = int(params["args"].get("start", 0))
            n = int(params["args"].get("n", 2))
            cb({
                "__table__": True,
                "columns": ["sample", "text", "fields"],
                "rows": [
                    {"sample": start + i, "text": f"sample_{start + i}", "fields": ""}
                    for i in range(n)
                ],
            })

    class _DummyApp:
        server = _DummyServer()
        server_name = "local"
        def begin_request(self, *_a): pass
        def end_request(self, *_a): pass
        def toast(self, *_a, **_kw): pass

    class _DummyPage:
        def __init__(self):
            self.data = {}
            self.renderer = _DummyRenderer()
            self.refs = {"gen_samples": _DummyTable(), "gen_detail": object()}
            self.painted = []
            self.getters = {
                "gen_engine": lambda: "prolog",
                "gen_program": lambda: "generate(\"x\").",
                "gen_path": lambda: "",
                "gen_entry": lambda: "generate",
                "gen_n": lambda: "2",
                "gen_seed": lambda: "1",
                "gen_vars": lambda: "",
                "gen_ext": lambda: "",
                "gen_text_col": lambda: "text",
                "gen_var_form": lambda: {},
            }
        def paint(self, name=None):
            self.painted.append(name)

    app, page = _DummyApp(), _DummyPage()
    gui_mdat.gen_run_sample(app, page, {"step": {}})
    assert [r["sample"] for r in page.data["gen_samples"]["rows"]] == [0, 1]
    assert "page 1/1" in page.data["gen_page_label"]
    # Targeted paint("gen_samples") never wipes/rebuilds gen_var_form!
    assert page.painted == ["gen_samples"]

    # Next fetches 2 more rows
    gui_mdat.gen_page_step(app, page, {"step": {"mode": "next"}})
    assert [r["sample"] for r in page.data["gen_samples"]["rows"]] == [2, 3]
    assert "page 2/2" in page.data["gen_page_label"]

    # Prev navigates back into already-buffered page 0 without re-fetching
    gui_mdat.gen_page_step(app, page, {"step": {"mode": "prev"}})
    assert [r["sample"] for r in page.data["gen_samples"]["rows"]] == [0, 1]
    assert "page 1/2" in page.data["gen_page_label"]


def test_example_prolog_wordnet_generator():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    pl_path = os.path.join(repo_root, "examples", "wordnet.pl")
    assert os.path.isfile(pl_path)

    # Pretrain mode across all tasks
    cfg_pt = GenerativeDataModuleConfig(
        data_root=pl_path,
        engine="prolog",
        num_samples=8,
        seed=5,
        variables={"option": "as_pretrain", "tasks": ["gloss", "hypernym", "synonym", "antonym", "part"]},
        tokenize=False,
    )
    pt_rows = GenerativeDataset(cfg_pt).sample(8)
    assert len(pt_rows) == 8 and all(isinstance(r["text"], str) and r["text"] for r in pt_rows)

    # Benchmark modes: qa, cloze, yes_no
    for eval_task in ("qa", "cloze", "yes_no"):
        cfg_b = GenerativeDataModuleConfig(
            data_root=pl_path,
            engine="prolog",
            num_samples=5,
            seed=9,
            variables={"option": "as_benchmark", "eval_task": eval_task},
            tokenize=False,
        )
        rows = GenerativeDataset(cfg_b).sample(5)
        assert len(rows) == 5
        assert all("text" in r and "label" in r and "task" in r for r in rows)
        if eval_task == "yes_no":
            assert all(r["label"] in ("yes", "no") for r in rows)
        elif eval_task == "cloze":
            assert all("____" in r["text"] for r in rows)

    # Probing / finetuning: binary_probe (two words -> 1 if relation holds, 0 if not)
    cfg_bin = GenerativeDataModuleConfig(
        data_root=pl_path,
        engine="prolog",
        num_samples=12,
        seed=42,
        variables={"option": "as_probing", "tasks": ["synonym"], "eval_task": "binary_probe", "pair_sep": " | "},
        tokenize=False,
    )
    bin_rows = GenerativeDataset(cfg_bin).sample(12)
    assert len(bin_rows) == 12
    assert all(r["label"] in (0, 1) and " | " in r["text"] and r["relation"] == "synonym" for r in bin_rows)
    assert {r["label"] for r in bin_rows} == {0, 1}
    assert all(r["word_a"] and r["word_b"] and r["word_a"] != r["word_b"] for r in bin_rows)

    # Probing / finetuning: multiclass_probe (two words -> integer class 0..5 + label_name)
    cfg_mc = GenerativeDataModuleConfig(
        data_root=pl_path,
        engine="prolog",
        num_samples=12,
        seed=42,
        variables={"option": "as_probing", "tasks": ["synonym", "antonym", "hypernym"], "eval_task": "multiclass_probe"},
        tokenize=False,
    )
    mc_rows = GenerativeDataset(cfg_mc).sample(12)
    assert len(mc_rows) == 12
    assert all(isinstance(r["label"], int) and 0 <= r["label"] <= 5 and " [SEP] " in r["text"] for r in mc_rows)
    assert all(isinstance(r["label_name"], str) and r["label_name"] for r in mc_rows)


def test_wizards_load_with_generative_and_transforms(tmp_path):
    from matformer import wizards
    from matformer.interface.commands.wizard import WizardCommands

    # Train wizard includes generative data option from _fragments/data_source.toml
    train_wiz = wizards.load("train")
    sch = wizards.schema(train_wiz, {"data_kind": "generative"})
    field_names = {f["name"] for s in sch["steps"] for f in s["fields"]}
    assert "data.engine" in field_names
    assert "data.program" in field_names
    assert "data.variables" in field_names

    # MDAT ingest wizard includes raw flag
    ing_wiz = wizards.load("mdat_ingest")
    ing_fields = {f["name"] for s in wizards.schema(ing_wiz, {"mode": "ingest"})["steps"] for f in s["fields"]}
    assert "raw" in ing_fields

    # MDAT pretokenize wizard + wizard.mdat_transforms lookup
    raw_path = str(tmp_path / "wiz_raw.mdat")
    with mdat_writer(raw_path, raw=True) as w:
        w.write({"a": 1})
    c = MDatContainer.load_dataset(raw_path)
    c.register_transform_fn("my_tf", "{{ a }}", kind="jinja")
    c.close()

    wcmds = WizardCommands()
    assert wcmds.mdat_transforms(raw_path) == {"options": ["my_tf"]}
    pretok_sch = wcmds.schema("mdat_pretokenize", {"container": raw_path, "strategy_mode": "new"})
    tf_field = next(f for s in pretok_sch["steps"] for f in s["fields"] if f["name"] == "transform_fn")
    assert "my_tf" in (tf_field.get("options") or [])


def test_dry_wizard_generative_autodiscovery_and_framework_integration(tmp_path):
    from matformer.interface.gui.core import wizard as gui_wiz
    from matformer.matformer_wrapper import model_variant
    from matformer.transformer_blocks.models.classification_models import MultiProbeConfig
    from matformer.vectors.pooling import _load_corpus_rows
    from matformer.interface.commands.wizard import WizardCommands

    wcmds = WizardCommands()
    wn_pl = os.path.abspath("examples/wordnet.pl")
    math_pl = os.path.abspath("examples/math_generator.pl")

    # 1. Lazy and MDAT modes stay 100% free of generative fields
    for dk in ("lazy", "mdat"):
        sch = wcmds.schema("train", {"mode": "finetune", "model_kind": "autoregressive", "data_kind": dk})
        data_step = next(s for s in sch["steps"] if s["id"] == "data")
        foc, adv = gui_wiz.split(data_step, sch["values"])
        names = [f["name"] for f in foc + adv]
        assert not any("gen_example" in n or "data.engine" in n or "data.variables" in n for n in names)

    # 2. Generative mode auto-expands @var controls & discovers columns/labels
    sch_g = wcmds.schema("train", {
        "mode": "finetune", "model_kind": "autoregressive",
        "data_kind": "generative", "data.gen_example": math_pl,
    })
    data_step_g = next(s for s in sch_g["steps"] if s["id"] == "data")
    foc_g, _ = gui_wiz.split(data_step_g, sch_g["values"])
    foc_names = [f["name"] for f in foc_g]
    assert "data.variables.modulus" in foc_names and "data.variables.prompt_prefix" in foc_names
    assert "data.num_samples" in foc_names and "data.seed" in foc_names

    ins = wcmds.generative_inspect(
        example="wordnet.pl",
        variables={"option": "as_probing", "tasks": ["synonym"], "eval_task": "binary_probe"},
    )
    assert ins["values"]["data.label_column"] == "label"
    assert ins["values"]["num_classes"] == 2
    cols = wcmds.dataset_columns(path=wn_pl, data_type="generative", variables={"option": "as_probing"})
    assert "text" in cols["options"] and "label" in cols["options"]

    # 3. math_generator.pl prompt_prefix supports auto, none, and custom string
    for pref, check in [
        ("auto", lambda s: s.startswith("Compute:")),
        ("none", lambda s: not s.startswith("Compute:") and s.endswith("=")),
        ("Calculate:", lambda s: s.startswith("Calculate:")),
    ]:
        row = GenerativeDataset(GenerativeDataModuleConfig(
            data_root=math_pl, engine="prolog", seed=3, tokenize=False,
            variables={"option": "as_benchmark", "eval_task": "regression", "prompt_prefix": pref},
        )).sample(1)[0]
        assert check(row["text"]), (pref, row)

    # 4. Activation / vector corpus loader handles .pl scripts & raw MDATs with default transform
    pl_rows = _load_corpus_rows(math_pl, limit=3)
    assert len(pl_rows) == 3 and all("text" in r for r in pl_rows)

    raw_mdat = str(tmp_path / "vec_raw.mdat")
    with mdat_writer(raw_mdat, raw=True) as w:
        w.write({"k": "alpha"})
        w.write({"k": "beta"})
    c = MDatContainer.load_dataset(raw_mdat)
    c.register_transform_fn("fmt_k", "val={{ k }}", kind="jinja")
    c.set_default_transform_fn(c.list_submdat()[0], "fmt_k")
    c.close()
    mdat_rows = _load_corpus_rows(raw_mdat, limit=2)
    assert [r["text"] for r in mdat_rows] == ["val=alpha", "val=beta"]

    # 5. model_variant preserves explicit multiprobe/classification over inherited HF model_class
    mp_cfg = MultiProbeConfig(model_class="AutoregressiveModel")
    mp_cfg._matformer_variant = "multiprobe"
    assert model_variant(mp_cfg) == "multiprobe"

    # 6. Enabling validation on a generative wizard run auto-creates a separate-seed 'val' split
    val_plan = wcmds.plan("train_multiprobe", {
        "source_mode": "live", "base_model": "hf://Qwen/Qwen3-0.6B",
        "probe_targets": "*.layers.0.layer_output", "num_classes": 2,
        "data_kind": "generative", "data.gen_example": wn_pl,
        "data.num_samples": 1000, "data.seed": 42, "data.label_column": "label",
        "validation_enabled": True, "val_eval": True, "validation_every_n_steps": 25,
    })
    assert not val_plan["errors"], val_plan["errors"]
    data_by_name = {d["name"]: d for d in val_plan["config"]["data"]}
    assert "train" in data_by_name and "val" in data_by_name
    assert data_by_name["val"]["seed"] == 10042 and data_by_name["val"]["seed"] != data_by_name["train"]["seed"]
    assert val_plan["config"]["task"][0]["ref_data"] == "val"
    assert val_plan["config"]["validation"][0]["every_n_steps"] == 25


def test_rmsnorm_affine_false_init_no_error(capsys):
    from matformer.matformer_registry import registry
    from matformer.utils.initialization import init_transformer_weights_

    norm = registry.create("norm", "rmsnorm", normalized_shape=16, elementwise_affine=False)
    assert getattr(norm, "weight", None) is None
    init_transformer_weights_(norm)
    captured = capsys.readouterr()
    assert "Can't initialize" not in captured.out


def test_multiprobe_to_classification_early_exit_and_pack(tmp_path):
    import torch
    from matformer.matformer_configs import MatformerConfigs
    from matformer.matformer_wrapper import MatformerModelWrapper, load_model
    from matformer.dataclasses.tensors_dataclasses import PaddedTensor
    from matformer.tasks.evaluation import EvaluationTask, EvaluationTaskConfig

    tok_dict = {"vocab_size": 64, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2}
    base_model_dict = {
        "vocab_size": 64,
        "hidden_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "ffn_factor": 2,
        "max_position_embeddings": 32,
        "default_layer": {"attn_impl": "sdpa"},
        "label2id": {"unrelated": 0, "synonym": 1, "antonym": 2},
    }

    # 1. Build a 4-layer MultiProbe model with RMSNorm (elementwise_affine=False) probes
    mp_cfg = MatformerConfigs.create_configs(stdin={
        "tokenizer": tok_dict,
        "model": {
            **base_model_dict,
            "type": "multiprobe",
            "num_classes": 3,
            "pooling_type": "mean",
            "do_rms_norm": True,
            "rms_elementwise_affine": False,
            "probe_targets": ["*.layers.*.layer_output", "*final_norm"],
        },
    })
    mp_wrapper = MatformerModelWrapper(configs=mp_cfg, device="cpu", inference=True)
    mp_wrapper.eval()

    # Save all probe plugins to disk (mimicking trainer save_plugins=True)
    plug_dir = tmp_path / "probes"
    plug_dir.mkdir()
    for p in mp_wrapper.plugins.values():
        p.save(str(plug_dir / f"{p.id}.pt"))

    # 2. Build an AutoregressiveModel with the same backbone weights
    ar_cfg = MatformerConfigs.create_configs(stdin={"tokenizer": tok_dict, "model": {**base_model_dict}})
    ar_wrapper = MatformerModelWrapper(configs=ar_cfg, device="cpu", inference=True)
    ar_wrapper.eval()
    ar_wrapper.load_stable_state_dict(mp_wrapper.stable_state_dict())

    # 3. Load all saved probes onto the AR model and activate layer-1 probe with early exit
    chosen, mounted = ar_wrapper.load_probe_as_classifier(str(plug_dir), target="*layers.1.layer_output*", early_exit=True)
    assert len(mounted) == 1
    assert chosen.socket.address.endswith("layers.1.layer_output")
    assert ar_wrapper.active_classifier() is chosen
    assert chosen.config.label2id == {"unrelated": 0, "synonym": 1, "antonym": 2}

    # Verify early exit skips layers 2 & 3!
    layer_hits = []
    handles = []
    for name, mod in ar_wrapper.model.named_modules():
        if getattr(mod, "layer_idx", None) is not None:
            handles.append(mod.register_forward_hook(lambda _m, _i, _o, idx=mod.layer_idx: layer_hits.append(idx)))
    try:
        x = PaddedTensor(
            tensor=torch.tensor([[1, 2, 3, 4], [5, 6, 7, 0]], dtype=torch.long),
            padding_mask=torch.tensor([[False, False, False, False], [False, False, False, True]]),
        )
        with torch.no_grad():
            logits_probe_direct = mp_wrapper(x)[chosen.socket.address]
            logits_early_exit = ar_wrapper(x)
    finally:
        for h in handles:
            h.remove()

    assert set(layer_hits) == {0, 1}, f"Expected early exit after layer 1, got executed layers: {layer_hits}"
    assert logits_early_exit.shape == (2, 3)
    assert torch.allclose(logits_early_exit, logits_probe_direct, atol=1e-5)

    # Verify EvaluationTask picks up id2label from the active classifier plugin
    eval_task = EvaluationTask(EvaluationTaskConfig(learning_signal="sequence_classification"), model=ar_wrapper)
    assert eval_task.id2label == {0: "unrelated", 1: "synonym", 2: "antonym"}

    # 4. Pack base model + layer-1 probe into a standalone truncated ClassificationModel .ckpt
    packed_path = str(tmp_path / "layer1_classifier.ckpt")
    pack_info = ar_wrapper.pack_classification_model(chosen.id, packed_path, truncate_layers=True)
    assert pack_info["num_hidden_layers"] == 2
    assert pack_info["truncated"] is True
    assert pack_info["early_exit"] is True

    # 5. Round-trip load the packed .ckpt and verify exact logit parity!
    loaded = load_model(path=packed_path, map_location="cpu", dtype=torch.float32, inference=True)
    packed_model = loaded["model"]
    assert packed_model.config.num_hidden_layers == 2
    assert packed_model.config.label2id == {"unrelated": 0, "synonym": 1, "antonym": 2}
    with torch.no_grad():
        logits_packed = packed_model(x)
    assert torch.allclose(logits_packed, logits_early_exit, atol=1e-5)

    # Clear active classifier restores original probe state
    ar_wrapper.activate_classifier(None)
    assert ar_wrapper.active_classifier() is None
