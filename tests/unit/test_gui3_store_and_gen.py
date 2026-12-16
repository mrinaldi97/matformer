"""CPU-only unit tests for gui3 backend track:
- Dynamic store databanks, safe large-tensor summary, close/reopen idempotency, LRU cache & persistence
- Collect vectorize job + MatformerProgress heartbeat
- In-context pooling, lemma grouping & contextual word embeddings
- Unified 2D/3D store & vector reductions (Plot/Plot3D), filtering, color_by, group_by_label, max_points
- Inverse projection, centroids (incl. vector store save), selection export, frozen live projection
- Resumable step-by-step generation (pause/intervene/resume), GenerationMixin & VirtualModel plugin hooks,
  GenerationTrajectoryRecorder, cached trajectory replay, and animated GIF export.
"""
from __future__ import annotations

import csv
import json
import types
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from matformer import vectors as V
from matformer.dataclasses.tensors_dataclasses import NormalTensor, PaddedTensor
from matformer.plugins.plugin_classes import Plugin
from matformer.plugins.plugin_modules.save_activations import (
    ActivationLMDBStore,
    ActivationLMDBStoreConfig,
)
from matformer.plugins.socket_mixin import SocketMixin
from matformer.interface.commands.tasks import TaskCommands
from matformer.tasks.generation import GenerationTask, GenerationTaskConfig
from matformer.transformer_blocks.mixin.text_generation import (
    GenerationMixin,
    GenerationState,
)
from matformer.utils import env_variables as ENV
from matformer.utils.matformer_cache import CachedStuff
from matformer.utils.presentations.viz_objects import Plot, Plot3D
from matformer.vectors import analysis as A
from matformer.interface.commands.vectors import (
    CollectCommands,
    StoreCommands,
    VectorCommands,
    execute_vectorize_job,
)
from matformer.vectors.pooling import (
    GenerationTrajectoryConfig,
    GenerationTrajectoryRecorder,
    extract_word_embeddings,
    pool_activation_store,
    pool_tensor,
)
from matformer.virtual_model import VirtualModel, VirtualModelConfig


# ── Helpers: tiny synthetic tokenizer & model (CPU-only, zero weights loaded) ─────────────────

class _StubTokenizer:
    def __init__(self):
        self.config = types.SimpleNamespace(
            pad_token_id=0, bos_token_id=1, eos_token_id=2, vocab_size=256,
        )

    def encode(self, text, add_bos=False, add_eos=False, **kwargs):
        texts = [text] if isinstance(text, str) else list(text)
        ids = [[min(255, ord(c)) for c in t] for t in texts]
        return {"input_ids": ids}

    def decode(self, ids):
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return "".join(chr(int(i)) for i in ids if 32 <= int(i) < 127)

    def tokens(self, ids):
        return [self.decode([i]) or f"<{i}>" for i in ids]


class _TinySocketBackbone(SocketMixin, GenerationMixin, nn.Module):
    """Minimal synthetic causal LM with one socket + mutable logit bias for intervention tests."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 8):
        super().__init__()
        self.init_sockets()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.embed = nn.Embedding(vocab_size, hidden_size)
        nn.init.normal_(self.embed.weight, std=0.5)
        self.add_socket("hidden")
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=True)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.bias.fill_(-10.0)
            self.lm_head.bias[ord("a")] = 5.0
        self.config = types.SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            max_position_embeddings=64,
            tokenizer_config=types.SimpleNamespace(pad_token_id=0, bos_token_id=1, eos_token_id=2),
        )
        self.cache = CachedStuff()
        self.plugins = {}
        self.tokenizer = _StubTokenizer()
        self.sockets["hidden"].address = "encoder.hidden"

    @property
    def device(self):
        return self.embed.weight.device

    def forward(self, x):
        t = x.tensor if hasattr(x, "tensor") else x
        h = self.embed(t.long())
        h_tdc = NormalTensor(tensor=h)
        h_tdc = self.sockets["hidden"](h_tdc)
        h = h_tdc.tensor if hasattr(h_tdc, "tensor") else h_tdc
        self.cache.storage.setdefault("activation_cache", {})["encoder.hidden"] = NormalTensor(tensor=h.detach())
        logits = self.lm_head(h)
        return NormalTensor(tensor=logits)


def _make_activation_store(path: Path, databank: str = "activations", n_seqs: int = 18, dim: int = 8):
    cfg = ActivationLMDBStoreConfig(filename=str(path), databank=databank, readonly=False, preload=False)
    st = ActivationLMDBStore(cfg, model_config=None, cache=None)
    torch.manual_seed(0)
    labels = ["cat", "dog", "bird"]
    sentiments = ["pos", "neg"]
    seq_rows, act_rows = [], []
    for i in range(n_seqs):
        lbl = labels[i % 3]
        sent = sentiments[i % 2]
        base = torch.zeros(dim)
        base[i % 3] = 5.0
        base[(i % 3) + 3] = 2.0 if sent == "pos" else -2.0
        seq_tensor = base.unsqueeze(0).repeat(4, 1) + 0.1 * torch.randn(4, dim)
        meta = {
            "text": f"sample {i} about a {lbl} feeling {sent}",
            "label": lbl,
            "lemma": lbl,
            "sentiment": sent,
            "pooling": lbl,
        }
        seq_rows.append((i, json.dumps(meta)))
        act_rows.append(st._encode(i, "layer.10.out", seq_tensor))
        act_rows.append(st._encode(i, "layer.2.out", seq_tensor * 0.5))
    st._write(seq_rows, act_rows)
    st.next_id = n_seqs
    st.flush()
    return st


# ── 1. Databanks, Safe Summary, Close/Reopen Idempotency, Caching & Save/Load ─────────────────

def test_databanks_natural_sort_and_close_reopen_idempotency(tmp_path):
    store_file = tmp_path / "acts.lmdb"
    st = _make_activation_store(store_file, databank="bank_10", n_seqs=6)
    st.switch_databank("bank_2")
    st._write([(0, json.dumps({"text": "hello"}))], [st._encode(0, "layer.1.out", torch.ones(2, 8))])
    st.next_id = 1
    st.flush()
    V.close_store(st)

    sc = StoreCommands()
    vc = VectorCommands()

    # Dynamic databanks (NOT hardcoded "activations"/"vectors"), naturally sorted
    db_res = sc.databanks(filename=str(store_file))
    assert db_res["databanks"] == ["bank_2", "bank_10"]
    vdb_res = vc.databanks(filename=str(store_file))
    assert vdb_res["databanks"] == ["bank_2", "bank_10"]

    # store.inspect auto-selects first databank when omitted, includes databanks + naturally sorted addresses
    info = sc.inspect(filename=str(store_file), databank="bank_10")
    assert info["databanks"] == ["bank_2", "bank_10"]
    assert info["addresses"] == ["layer.2.out", "layer.10.out"]
    assert sc.info()["databanks"] == ["bank_2", "bank_10"]

    # Close detached (twice -> idempotent) then reopen cleanly (fixes gui3:20!)
    assert sc.forget()["msg"] == "detached store closed"
    assert sc.forget()["msg"] == "detached store closed"
    reopened = sc.open(filename=str(store_file), databank="bank_10")
    assert reopened["sequences"] == 6
    assert sc.sequences(limit=3)["total"] == 6

    # store.close (twice -> idempotent) then reopen again
    assert sc.close()["msg"] == "activation store closed"
    assert sc.close()["msg"] == "activation store closed"
    reopened2 = sc.inspect(filename=str(store_file))
    assert reopened2["databank"] == "bank_2"
    sc.forget()

    # Missing databank fails loudly with available list
    with pytest.raises(ValueError, match="bank_10"):
        sc.inspect(filename=str(store_file), databank="does_not_exist")


def test_safe_large_tensor_quantiles_and_summary_cache(tmp_path, monkeypatch):
    # Direct stress test exceeding PyTorch's 2^24 quantile() limit (~16.77M elements)
    big = torch.linspace(-1.0, 1.0, 17_000_000)
    qs = A.safe_quantiles(big)
    assert len(qs) == 5
    assert qs[0] < qs[2] < qs[-1]
    assert abs(qs[2]) < 0.05

    # Store summary uses safe_quantiles + LRU caching + force_recompute
    monkeypatch.setattr(ENV, "QUANTILE_SAMPLE_SIZE", 16)
    A.SUMMARY_CACHE.clear()
    store_file = tmp_path / "sum.lmdb"
    st = _make_activation_store(store_file, databank="activations", n_seqs=8, dim=8)
    V.close_store(st)

    sc = StoreCommands()
    sc.inspect(filename=str(store_file), databank="activations")
    try:
        s1 = sc.summary("layer.2.out", limit=8)
        assert s1["cached"] is False
        assert set(s1["quantiles"].keys()) == {"p1", "p5", "p50", "p95", "p99"}

        s2 = sc.summary("layer.2.out", limit=8)
        assert s2["cached"] is True
        assert s2["mean"] == s1["mean"]

        s3 = sc.summary("layer.2.out", limit=8, force_recompute=True)
        assert s3["cached"] is False
    finally:
        sc.forget()


def test_vectorize_job_and_progress_heartbeat(tmp_path, monkeypatch):
    act_file = tmp_path / "src_acts.lmdb"
    vec_file = tmp_path / "dst_vecs.lmdb"
    status_file = tmp_path / "status.json"
    st = _make_activation_store(act_file, databank="activations", n_seqs=6, dim=8)
    V.close_store(st)

    monkeypatch.setenv("MATFORMER_STATUS", str(status_file))
    res = execute_vectorize_job({
        "store": {"filename": str(act_file), "backend": "lmdb", "databank": "activations"},
        "vectorize": {"filename": str(vec_file), "backend": "lmdb", "databank": "vectors", "pool": "mean"},
        "label_key": "label",
    })
    assert res["saved"] == 12  # 2 addresses * 6 sequences
    assert status_file.is_file()
    hb = json.loads(status_file.read_text(encoding="utf-8"))
    assert hb["state"] == "done" and hb["progress"] == 12

    # Verify CollectCommands.vectorize(as_job=True) delegates to jobs system
    submitted = {}
    fake_job = types.SimpleNamespace(id="job-vec-1", name="vec-test")

    def _fake_submit(entry, spec, name=None, project=None):
        submitted.update(entry=entry, spec=spec, name=name, project=project)
        return fake_job

    import matformer.interface.server.jobs as jobs_mod
    monkeypatch.setattr(jobs_mod, "submit_python_job", _fake_submit, raising=False)
    cc = CollectCommands()
    out = cc.vectorize(
        store={"filename": str(act_file), "databank": "activations"},
        vectorize={"filename": str(vec_file), "databank": "vectors"},
        as_job=True,
        name="vec-test",
    )
    assert out["job"] == "job-vec-1"
    assert submitted["entry"] == "matformer.interface.commands.vectors:execute_vectorize_job"

    # Also check vectors.info includes actual databanks
    vc = VectorCommands()
    vinfo = vc.info(filename=str(vec_file), databank="vectors")
    assert "vectors" in vinfo["databanks"]
    assert vinfo["count"] == 12


# ── 2. In-context pooling, lemma grouping & contextual word embeddings ────────────────────────

def test_in_context_pooling_and_lemma_grouping(tmp_path):
    # Explicit offsets: "the cat sat on the cat" -> 6 word tokens
    text = "the cat sat on the cat"
    offsets = [(0, 3), (4, 7), (8, 11), (12, 14), (15, 18), (19, 22)]
    acts = torch.zeros(1, 6, 4)
    acts[0, 1] = torch.tensor([2.0, 0.0, 0.0, 0.0])  # first "cat"
    acts[0, 5] = torch.tensor([0.0, 4.0, 0.0, 0.0])  # second "cat"
    acts[0, 0] = torch.tensor([99.0, 99.0, 99.0, 99.0])

    # Case-insensitive default matches both occurrences and averages them
    pooled = pool_tensor(acts, pool="in_context", texts=[text], targets=["CAT"], offsets=[offsets])
    assert torch.allclose(pooled[0], torch.tensor([1.0, 2.0, 0.0, 0.0]))

    # Case-sensitive fails to match "CAT" -> falls back to zeros when requested
    pooled_cs = pool_tensor(
        acts, pool="in_context", texts=[text], targets=["CAT"], offsets=[offsets],
        case_sensitive=True, in_context_fallback="zero",
    )
    assert torch.allclose(pooled_cs[0], torch.zeros(4))

    # Fallback substring-to-token alignment without offset_mapping using char tokenizer
    tok = _StubTokenizer()
    text2 = "I love sweet cats!"
    tids = tok.encode(text2)["input_ids"][0]
    acts2 = torch.zeros(1, len(tids), 4)
    cat_start = text2.index("cats")
    acts2[0, cat_start:cat_start + 4] = torch.tensor([3.0, 6.0, 9.0, 12.0])
    pooled2 = pool_tensor(acts2, pool="in_context", texts=[text2], targets=["cats"], token_ids=[tids], tokenizer=tok)
    assert torch.allclose(pooled2[0], torch.tensor([3.0, 6.0, 9.0, 12.0]))

    # Lemma grouping through pool_activation_store
    act_file = tmp_path / "lemma_acts.lmdb"
    vec_file = tmp_path / "lemma_vecs.lmdb"
    cfg = ActivationLMDBStoreConfig(filename=str(act_file), databank="activations", readonly=False, preload=False)
    st = ActivationLMDBStore(cfg, model_config=None, cache=None)
    s1_txt, s2_txt = "the cat sat", "I love cats!"
    t1 = torch.ones(len(s1_txt), 4) * 2.0
    t2 = torch.ones(len(s2_txt), 4) * 4.0
    st._write(
        [
            (0, json.dumps({"text": s1_txt, "pooling": "cat", "lemma": "cat"})),
            (1, json.dumps({"text": s2_txt, "pooling": "cats", "lemma": "cat"})),
        ],
        [st._encode(0, "h", t1), st._encode(1, "h", t2)],
    )
    st.next_id = 2
    st.flush()
    saved = pool_activation_store(
        st,
        {"filename": str(vec_file), "databank": "vectors", "pool": "in_context",
         "pooling_column": "pooling", "lemma_column": "lemma", "normalize": False},
        label_key="lemma",
        tokenizer=tok,
    )
    assert saved == 2
    V.close_store(st)
    vs = V.store({"filename": str(vec_file), "databank": "vectors", "readonly": True})
    recs = V.list_records(vs)
    assert all(r["label"] == "cat" and r["meta"]["lemma"] == "cat" for r in recs)
    V.close_store(vs)


def test_extract_word_embeddings_shortcut(tmp_path):
    model = _TinySocketBackbone(vocab_size=128, hidden_size=8)
    corpus = [
        "the cat sat on the mat",
        "I love sweet cats very much",
        "the dog barked loudly",
        "unrelated sentence without targets",
    ]
    word_map = {"cat": "cat", "cats": "cat", "dog": "dog"}
    vec_file = tmp_path / "word_embeds.lmdb"

    res = extract_word_embeddings(
        model, corpus, word_map,
        layer_socket="encoder.hidden",
        store_path=str(vec_file),
        databank="words",
    )
    assert res["count"] == 3
    assert res["lemmas"] == ["cat", "dog"]
    assert res["dim"] == 8
    assert res["saved"] == 3

    vs = V.store({"filename": str(vec_file), "databank": "words", "readonly": True})
    cat_recs = V.list_records(vs, label="cat")
    assert len(cat_recs) == 2
    assert {r["meta"]["word"] for r in cat_recs} == {"cat", "cats"}
    V.close_store(vs)

    # Aggregated prototypes (in-memory without store_path)
    agg = extract_word_embeddings(
        model, corpus, word_map,
        layer_socket="encoder.hidden",
        aggregate_by_lemma=True,
    )
    assert agg["count"] == 2 and agg["aggregated"] is True
    by_lemma = {r["lemma"]: r for r in agg["records"]}
    assert by_lemma["cat"]["count"] == 2 and by_lemma["dog"]["count"] == 1


# ── 3. Rich 2D/3D Reduction, Filtering, Inverse Projection, Centroids, Export & Live Projection

def test_reduce_2d_3d_filtering_cache_persistence_and_analysis(tmp_path):
    A.REDUCTION_CACHE.clear()
    A.REDUCTIONS_BY_ID.clear()
    act_file = tmp_path / "reduce_acts.lmdb"
    st = _make_activation_store(act_file, databank="activations", n_seqs=18, dim=8)
    V.close_store(st)

    sc = StoreCommands()
    sc.inspect(filename=str(act_file), databank="activations")
    try:
        # 2D PCA -> Plot + LRU cache + force_recompute
        r2 = sc.reduce("layer.10.out", method="pca", n_components=2, color_by="label")
        assert isinstance(r2["plot"], Plot) and not isinstance(r2["plot"], Plot3D)
        assert r2["plot"].asdict()["__plot__"] is True
        assert r2["cached"] is False
        assert r2["total_points"] == 18 and r2["shown_points"] == 18
        assert len(r2["explained_variance"]) == 2
        assert "sentiment" in r2["metadata_columns"] and "label" in r2["metadata_columns"]
        assert {s.name for s in r2["plot"].series} == {"cat", "dog", "bird"}

        r2_cached = sc.reduce("layer.10.out", method="pca", n_components=2, color_by="label")
        assert r2_cached["cached"] is True
        assert r2_cached["reduction_id"] == r2["reduction_id"]

        r2_forced = sc.reduce("layer.10.out", method="pca", n_components=2, color_by="label", force_recompute=True)
        assert r2_forced["cached"] is False

        # 3D PCA -> Plot3D + max_points stratified cap
        r3 = sc.reduce("layer.10.out", method="pca", n_components=3, color_by="sentiment", max_points=6)
        assert isinstance(r3["plot"], Plot3D)
        assert r3["plot"].asdict()["__plot3d__"] is True
        assert r3["total_points"] == 18 and r3["shown_points"] == 6
        assert "z" in r3["points"][0]
        assert {s.name for s in r3["plot"].series} == {"pos", "neg"}

        # Live subset filtering (text_filter + label_filter)
        r_filt = sc.reduce("layer.10.out", method="pca", text_filter="cat|dog", label_filter="sentiment=pos")
        assert r_filt["total_points"] == 6
        assert all(p["meta"]["sentiment"] == "pos" and p["meta"]["label"] in ("cat", "dog") for p in r_filt["points"])

        # group_by_label averages vectors per label group
        r_grp = sc.reduce("layer.10.out", method="pca", n_components=2, color_by="label", group_by_label=True)
        assert r_grp["total_points"] == 3
        assert {p["id"] for p in r_grp["points"]} == {"cat", "dog", "bird"}

        # Save & reload reduction
        rid = r2["reduction_id"]
        saved_pt = tmp_path / "saved_pca.pt"
        save_res = sc.save_reduction(reduction_id=rid, path=str(saved_pt))
        assert Path(save_res["path"]).is_file()
        A.REDUCTIONS_BY_ID.clear()
        loaded = sc.load_reduction(str(saved_pt))
        assert loaded["reduction_id"] == rid
        assert loaded["coords"] == r2["coords"]

        # Inverse projection (exact PCA linear reconstruction)
        state = A.get_reduction(rid)
        pt0 = r2["coords"][0]
        inv = sc.inverse_project(rid, pt0, k=3, top_dims=4)
        assert inv["mode"] == "exact_pca"
        assert inv["dim"] == 8 and len(inv["top_dims"]) == 4 and len(inv["nearest_ids"]) == 3
        expected_vec = state.mean + torch.tensor(pt0) @ state.components
        assert torch.allclose(torch.tensor(inv["vector"]), expected_vec, atol=1e-5)

        # Centroid calculation + saving directly into a vector store
        cent_store = tmp_path / "centroids.lmdb"
        cent = sc.centroid(rid, label="cat", save_as="cat_proto", vector_store=str(cent_store))
        assert cent["count"] == 6 and len(cent["coords"]) == 2 and cent["saved"]["name"] == "cat_proto"
        vs = V.store({"filename": str(cent_store), "databank": "vectors", "readonly": True})
        rec = V.find(vs, "cat_proto")
        assert rec is not None and rec["label"] == "cat"
        expected_c = torch.tensor(cent["vector"])
        assert torch.allclose(V.vector_of(vs, rec), expected_c / expected_c.norm(), atol=1e-5)
        assert rec["norm"] == pytest.approx(cent["norm"], rel=1e-5)
        V.close_store(vs)

        # Export selection (JSONL + CSV) with label tagging
        sel_jsonl = tmp_path / "sel.jsonl"
        sel_csv = tmp_path / "sel.csv"
        e1 = sc.export_selection([0, 1, 2], str(sel_jsonl), format="jsonl", reduction_id=rid, assign_label="cluster_A")
        assert e1["count"] == 3 and e1["assigned_label"] == "cluster_A"
        lines = [json.loads(ln) for ln in sel_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 3 and all(row["label"] == "cluster_A" for row in lines)
        e2 = sc.export_selection([0, 1], str(sel_csv), format="csv", reduction_id=rid)
        assert e2["count"] == 2
        with open(sel_csv, encoding="utf-8") as fh:
            csv_rows = list(csv.DictReader(fh))
        assert len(csv_rows) == 2

        # Frozen live projection (does NOT alter fitted mean/components)
        mean_before = state.mean.clone()
        comp_before = state.components.clone()
        new_vecs = torch.randn(3, 8)
        live = sc.project_live(rid, vectors=new_vecs.tolist(), texts=["a", "b", "c"], labels=["x", "x", "y"])
        assert torch.equal(state.mean, mean_before) and torch.equal(state.components, comp_before)
        expected_proj = (new_vecs - mean_before) @ comp_before.T
        got_proj = torch.tensor([[p["x"], p["y"]] for p in live["points"]])
        assert torch.allclose(got_proj, expected_proj, atol=1e-5)
        assert live["overlay"]["kind"] == "cross" and live["overlay"]["color"] == "#111111"

        # Aggregated live projection
        live_agg = sc.project_live(
            rid, vectors=new_vecs.tolist(), texts=["a", "b", "c"], labels=["x", "x", "y"], aggregate_by_label=True,
        )
        assert len(live_agg["points"]) == 2
    finally:
        sc.forget()


def test_vectors_reduce_shared_engine(tmp_path):
    vec_file = tmp_path / "vecs_reduce.lmdb"
    vs = V.store({"filename": str(vec_file), "databank": "vectors", "readonly": False})
    torch.manual_seed(7)
    for i in range(10):
        lbl = "alpha" if i < 5 else "beta"
        v = torch.randn(6) + (3.0 if lbl == "alpha" else -3.0)
        V.save(vs, V.VectorRecord(name=f"v{i}", vector=v.tolist(), kind="embedding", label=lbl))
    V.close_store(vs)

    vc = VectorCommands()
    res = vc.reduce(filename=str(vec_file), databank="vectors", method="pca", n_components=2)
    assert isinstance(res["plot"], Plot)
    assert res["total_points"] == 10
    assert {s.name for s in res["plot"].series} == {"alpha", "beta"}


# ── 4. Step-by-Step Generation, Plugin Hooks, Trajectory Recording, Replay & GIF ──────────────

def test_step_by_step_generation_intervention_hooks_and_trajectory_gif(tmp_path):
    model = _TinySocketBackbone(vocab_size=128, hidden_size=8)

    # Track lifecycle hooks via a tiny custom plugin mounted on the socket
    events = []

    class _HookProbe(Plugin):
        def __init__(self):
            super().__init__(None, None, None)

        def forward(self, x, *args, **kwargs):
            return None

        def on_generation_start(self, state):
            events.append(("start", state.generation_id))

        def on_generation_step(self, state, token_ids, logits):
            events.append(("step", state.step, int(token_ids[0].item())))

        def on_generation_end(self, state):
            events.append(("end", state.step))

    traj_store_path = tmp_path / "traj_store.lmdb"
    recorder = GenerationTrajectoryRecorder(
        config=GenerationTrajectoryConfig(pool="last", store_path=str(traj_store_path), databank="trajectories"),
        cache=model.cache,
        tokenizer=model.tokenizer,
    )
    recorder.socket = model.sockets["hidden"]
    model.sockets["hidden"].add(recorder)
    model.sockets["hidden"].add(_HookProbe())

    prompt = torch.tensor([[ord("h"), ord("i")]], dtype=torch.long)
    state = model.start_generation(
        prompt, max_new_tokens=4, do_sample=False, generation_id="gen-demo",
    )
    assert isinstance(state, GenerationState)
    assert events[0] == ("start", "gen-demo")

    # Step 2 tokens -> should emit 'a', 'a'
    model.step_generation(state, n_tokens=2)
    assert state.step == 2 and not state.ended
    assert state.generated_ids[0].tolist() == [ord("a"), ord("a")]

    # Mid-generation intervention: switch preferred token from 'a' to 'b' while paused!
    with torch.no_grad():
        model.lm_head.bias[ord("a")] = -10.0
        model.lm_head.bias[ord("b")] = 5.0

    # Resume remaining 2 tokens -> should emit 'b', 'b' and auto-finish
    model.step_generation(state, n_tokens=2)
    assert state.step == 4 and state.ended
    assert state.generated_ids[0].tolist() == [ord("a"), ord("a"), ord("b"), ord("b")]
    assert events[-1] == ("end", 4)
    assert len([e for e in events if e[0] == "step"]) == 4

    # Verify GenerationTrajectoryRecorder captured all 4 steps in memory and persisted to disk
    recorded = recorder.get_trajectory("gen-demo")
    assert len(recorded) == 4
    assert [r["token_text"] for r in recorded] == ["a", "a", "b", "b"]
    assert recorded[-1]["cumulative_text"] == "aabb"

    # Build a background PCA reduction (dim=8) and project the trajectory onto it
    act_file = tmp_path / "bg_acts.lmdb"
    bg = _make_activation_store(act_file, databank="activations", n_seqs=12, dim=8)
    V.close_store(bg)
    sc = StoreCommands()
    sc.inspect(filename=str(act_file), databank="activations")
    try:
        red = sc.reduce("layer.10.out", method="pca", n_components=2)
        rid = red["reduction_id"]

        # First call computes & caches
        tr1 = sc.trajectory(rid, generation_id="gen-demo")
        assert tr1["cached"] is False and len(tr1["steps"]) == 4
        assert [s["token"] for s in tr1["steps"]] == ["a", "a", "b", "b"]

        # Replay call hits cache instantly without recomputing
        tr2 = sc.trajectory(rid, generation_id="gen-demo")
        assert tr2["cached"] is True and tr2["trajectory_id"] == tr1["trajectory_id"]

        # Replay from persisted store when live trajectory cache is cleared
        from matformer.vectors.pooling import LIVE_TRAJECTORIES
        LIVE_TRAJECTORIES.clear()
        tr_disk = sc.trajectory(
            rid, generation_id="gen-demo", force_recompute=True,
            filename=str(traj_store_path), databank="trajectories",
        )
        assert len(tr_disk["steps"]) == 4
        assert tr_disk["steps"][0]["x"] == pytest.approx(tr1["steps"][0]["x"], abs=1e-5)

        # Animated GIF export (skip cleanly only if Pillow is absent)
        pytest.importorskip("PIL")
        gif_path = tmp_path / "trajectory.gif"
        gif_res = sc.export_trajectory_gif(tr1["trajectory_id"], str(gif_path), fps=2.0)
        assert gif_path.is_file() and gif_res["frames"] == 4
        from PIL import Image
        with Image.open(gif_path) as im:
            assert getattr(im, "n_frames", 1) == 4
    finally:
        sc.forget()
        V.close_store(recorder.store)


def test_task_commands_step_pause_resume_and_virtual_model_hooks(tmp_path):
    backbone = _TinySocketBackbone(vocab_size=128, hidden_size=8)
    wrapper = types.SimpleNamespace(
        model=backbone,
        config=backbone.config,
        tokenizer=backbone.tokenizer,
        device=backbone.device,
        cache=backbone.cache,
        plugins={},
    )
    task = GenerationTask(GenerationTaskConfig(max_new_tokens=5, do_sample=False, keep_context=False), model=wrapper)
    session = types.SimpleNamespace(
        model=wrapper,
        tokenizer=backbone.tokenizer,
        task_name="generation",
        task=task,
        batch_for=lambda text: PaddedTensor.from_rows(
            [torch.tensor(backbone.tokenizer.encode(text)["input_ids"][0], dtype=torch.long)]
        ),
        step=lambda prompt=None, n_tokens=1, stream=False, streamer=None, **kw: task.step(
            batch=(PaddedTensor.from_rows([torch.tensor(backbone.tokenizer.encode(prompt)["input_ids"][0], dtype=torch.long)])
                   if prompt is not None else None),
            n_tokens=n_tokens, stream_callback=streamer, **kw,
        ),
        pause=task.pause,
        resume=lambda n_tokens=None, stream=False, streamer=None: task.resume(n_tokens=n_tokens, stream_callback=streamer),
        generation_state=task.generation_state_dict,
    )
    tc = TaskCommands()
    tc._state["session"] = session

    s0 = tc.generation_state()
    assert s0["active"] is False

    s1 = tc.step(prompt="hi", n_tokens=2, max_new_tokens=5, do_sample=False)
    assert s1["active"] is True and s1["paused"] is True and s1["step"] == 2
    assert s1["generated"] == "aa" and len(s1["topk"]) == 5

    s_pause = tc.pause()
    assert s_pause["paused"] is True

    # Intervene mid-generation
    with torch.no_grad():
        backbone.lm_head.bias[ord("a")] = -10.0
        backbone.lm_head.bias[ord("z")] = 5.0

    s_res = tc.resume()
    assert s_res["finished"] is True and s_res["step"] == 5
    assert s_res["generated"] == "aazzz"

    # VirtualModel replay_generation invokes the same plugin lifecycle hooks
    act_file = tmp_path / "vm_acts.lmdb"
    st = _make_activation_store(act_file, databank="activations", n_seqs=3, dim=8)
    vm = VirtualModel(VirtualModelConfig(check_input=False, return_multiprobe=False), CachedStuff(), st, model_config=None)
    vm_events = []

    class _VMHook(Plugin):
        def __init__(self):
            super().__init__(None, None, None)

        def forward(self, x, *args, **kwargs):
            return x

        def on_generation_start(self, state):
            vm_events.append("start")

        def on_generation_step(self, state, token_ids, logits):
            vm_events.append(f"step:{state.step}")

        def on_generation_end(self, state):
            vm_events.append("end")

    vm.sockets_by_address["layer.10.out"].add(_VMHook())
    vm_state, outs = vm.replay_generation(steps=3)
    assert len(outs) == 3 and vm_state.step == 3
    assert vm_events == ["start", "step:1", "step:2", "step:3", "end"]
    V.close_store(st)
