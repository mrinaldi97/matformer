import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

os.environ.setdefault("MATFORMER_SERVER", "0")

from matformer import vectors as V
from matformer import wizards
from matformer.interpretability.sae.sparse_autoencoders import SparseAutoEncoder, SparseAutoEncoderConfig
from matformer.interpretability.top_activating import (
    top_activating_from_store,
    top_activating_from_texts,
)
from matformer.plugins.plugin_modules.save_activations import (
    ActivationDuckDBStore,
    ActivationDuckDBStoreConfig,
    ActivationLMDBStore,
    ActivationLMDBStoreConfig,
)
from matformer.vectors import analysis as A
from matformer.vectors import batch_project as BP
from matformer.vectors import reference_basis as RB
from matformer.interface.commands.vectors import StoreCommands
from matformer.vectors.pooling import list_pooling_modes, pool_tensor


def _make_lmdb_store(path: Path, *, n_seqs: int = 18, dim: int = 8):
    cfg = ActivationLMDBStoreConfig(filename=str(path), databank="activations", readonly=False, preload=False)
    store = ActivationLMDBStore(cfg)
    torch.manual_seed(123)
    labels = ["pos", "neg", "neu"]
    seq_rows, act_rows = [], []
    for sid in range(n_seqs):
        lbl = labels[sid % 3]
        toks = ["the", lbl, "cat" if sid % 2 == 0 else "dog", "runs"]
        meta = {"text": " ".join(toks) + f" #{sid}", "label": lbl, "tokens": toks}
        seq_rows.append((sid, json.dumps(meta)))
        base = torch.zeros(4, dim)
        if lbl == "pos":
            base[:, 0] = 5.0 + 0.1 * sid
            base[1, 2] = 10.0 + sid
        elif lbl == "neg":
            base[:, 0] = -5.0 - 0.1 * sid
            base[2, 2] = -4.0
        else:
            base[:, 1] = 3.0
        noise = torch.randn(4, dim) * 0.05
        act_rows.append(store._encode(sid, "layer.0.out", base + noise))
        act_rows.append(store._encode(sid, "layer.1.out", (base * 0.5) + noise))
    store._write(seq_rows, act_rows)
    store.next_id = store._count()
    store.flush()
    return store


def test_advanced_pooling_modes():
    modes = list_pooling_modes()
    names = {m["name"] for m in modes}
    assert {"mean", "last", "first", "max", "min", "sum", "norm_max", "token:<idx>", "tokens:<i,j,k>", "match:<substr>"}.issubset(names)
    for m in modes:
        assert m["name"] and m["label"] and m["doc"]

    # Shape (1, 4, 2)
    t = torch.tensor([[
        [1.0, 2.0],
        [10.0, 0.0],
        [-3.0, 4.0],
        [2.0, -1.0],
    ]])
    assert torch.allclose(pool_tensor(t, pool="min"), torch.tensor([[-3.0, -1.0]]))
    assert torch.allclose(pool_tensor(t, pool="sum"), torch.tensor([[10.0, 5.0]]))
    assert torch.allclose(pool_tensor(t, pool="norm_max"), torch.tensor([[10.0, 0.0]]))
    assert torch.allclose(pool_tensor(t, pool="token:0"), torch.tensor([[1.0, 2.0]]))
    assert torch.allclose(pool_tensor(t, pool="token:-1"), torch.tensor([[2.0, -1.0]]))
    assert torch.allclose(pool_tensor(t, pool="token:99"), torch.tensor([[2.0, -1.0]]))
    assert torch.allclose(pool_tensor(t, pool="token:-99"), torch.tensor([[1.0, 2.0]]))
    assert torch.allclose(pool_tensor(t, pool="tokens:0,2"), torch.tensor([[-1.0, 3.0]]))

    toks = [["the", "black", "cat", "slept"]]
    assert torch.allclose(pool_tensor(t, pool="match:cat", tokens=toks), torch.tensor([[-3.0, 4.0]]))
    # Clean fallback when substring doesn't match
    assert torch.allclose(pool_tensor(t, pool="match:zebra", tokens=toks), pool_tensor(t, pool="mean"))


def test_scatter_title_and_histogram_modes(tmp_path):
    store_path = tmp_path / "acts.lmdb"
    store = _make_lmdb_store(store_path)
    V.close_store(store)

    sc = StoreCommands()
    sc.inspect(path=str(store_path))
    try:
        res = sc.reduce(address="layer.0.out", method="pca", n_components=2, pool="norm_max")
        plot = res["plot"]
        assert plot.title == "PCA(2D) - NORM_MAX - layer.0.out"
        assert res["pooling"] == "norm_max"

        expected_labels = {
            "values": ("activation value", "count"),
            "l2_norm": ("vector L2 norm", "sequences"),
            "cosine_mean": ("cosine similarity to mean", "sequences"),
            "sparsity": ("fraction near zero", "sequences"),
        }
        for mode, (xl, yl) in expected_labels.items():
            h = sc.histogram(address="layer.0.out", bins=12, limit=18, mode=mode)
            assert h["mode"] == mode
            assert h["x_label"] == xl
            assert h["y_label"] == yl
            assert h["title"] and h["description"]
            assert len(h["edges"]) == 13
            assert len(h["counts"]) == 12
            for stat_k in ("mean", "std", "min", "max", "median"):
                assert stat_k in h["stats"]
    finally:
        sc.close()


def test_geometry_probe_neighbors_and_group_overlay(tmp_path):
    store_path = tmp_path / "geom.lmdb"
    store = _make_lmdb_store(store_path, n_seqs=24, dim=8)
    V.close_store(store)

    sc = StoreCommands()
    sc.inspect(path=str(store_path))
    try:
        red = sc.reduce(address="layer.0.out", method="pca", n_components=2, pool="mean", limit=24)
        rid = red["reduction_id"]

        geom = sc.geometry(rid)
        assert geom["participation_ratio"] > 0.0
        assert 1 <= geom["rank_50"] <= geom["rank_90"] <= geom["rank_95"] <= geom["dim"]
        assert len(geom["labels"]) == 3
        assert len(geom["pairwise_rows"]) == 3
        assert set(geom["cosine_matrix"].keys()) == {"neg", "neu", "pos"}
        assert all(row["mean_radius"] >= 0.0 for row in geom["label_stats"])

        vec_store_path = tmp_path / "probes.lmdb"
        probe = sc.linear_probe(
            rid,
            pos_label="pos",
            neg_label="neg",
            reg=0.5,
            with_direction=True,
            save_vector_name="pos_vs_neg_probe",
            vector_store=str(vec_store_path),
        )
        assert probe["accuracy"] >= 0.9
        assert probe["margin"] > 0.0
        assert probe["n_pos"] == 8 and probe["n_neg"] == 8
        assert len(probe["fold_accuracies"]) == 5 and probe["cv_std"] is not None
        assert probe["f1"] >= 0.9 and probe["confusion"]["tp"] > 0
        assert len(probe["direction"]) == 8
        assert abs(torch.tensor(probe["direction"]).norm().item() - 1.0) < 1e-4
        assert len(probe["top_channels"]) > 0
        assert probe["saved"] is not None and probe["saved"]["name"] == "pos_vs_neg_probe"

        # vs-rest probe (default with_direction=False omits raw vector)
        probe_rest = sc.linear_probe(rid, pos_label="pos", neg_label=None, reg=1.0)
        assert probe_rest["n_pos"] == 8 and probe_rest["n_neg"] == 16
        assert probe_rest["accuracy"] >= 0.9
        assert "direction" not in probe_rest

        # Direct address & wildcard layer-sweep probe (no PCA reduction_id required)
        probe_direct = sc.linear_probe(address="layer.0.out", pos_label="pos", neg_label="neg", limit=24)
        assert probe_direct["accuracy"] >= 0.9 and probe_direct["address"] == "layer.0.out"
        assert "direction" not in probe_direct

        probe_sweep = sc.linear_probe(addresses="layer.*.out", pos_label="pos", neg_label="neg", limit=24)
        assert probe_sweep["count"] >= 1
        assert probe_sweep["best_address"] == "layer.0.out"
        assert probe_sweep["best_accuracy"] >= 0.9

        nn_cos = sc.neighbors(rid, index=0, k=5, metric="cosine")
        assert nn_cos["query"]["index"] == 0
        assert len(nn_cos["neighbors"]) == 5
        assert all(n["index"] != 0 for n in nn_cos["neighbors"])
        assert nn_cos["neighbors"][0]["label"] == "pos"

        nn_euc = sc.neighbors(rid, item_id=red["ids"][1], k=4, metric="euclidean")
        assert len(nn_euc["neighbors"]) == 4
        assert nn_euc["neighbors"][0]["label"] == "neg"

        ov_single = sc.group_overlay(rid, indices=[0, 1, 2, 3], scheme="single")
        assert ov_single["count"] == 4
        assert len(ov_single["overlays"]) == 1
        assert len(ov_single["overlays"][0]["x"]) == 4

        ov_lbl = sc.group_overlay(rid, indices=[0, 1, 2, 3, 4, 5], scheme="by_label")
        assert ov_lbl["count"] == 6
        assert len(ov_lbl["overlays"]) == 3
    finally:
        sc.close()
        phys = V.store({"filename": str(tmp_path / "probes.lmdb"), "backend": "lmdb", "databank": "vectors", "readonly": True})
        V.close_store(phys)


def test_top_activating_store_and_live(tmp_path):
    store_path = tmp_path / "topact.lmdb"
    store = _make_lmdb_store(store_path, n_seqs=15, dim=8)
    try:
        # Channel 2 spikes on pos sequences at token 1, increasing with sid (max at sid=12)
        res_ch = top_activating_from_store(store, "layer.0.out", channel=2, k=5, bottom_k=3, score_mode="max")
        assert res_ch["scanned"] == 15
        assert res_ch["target_desc"] == "channel:2"
        assert len(res_ch["top"]) == 5
        assert len(res_ch["bottom"]) == 3
        assert res_ch["top"][0]["id"] == 12
        assert res_ch["top"][0]["peak_pos"] == 1
        assert res_ch["top"][0]["peak_token"] == "pos"
        assert len(res_ch["top"][0]["token_scores"]) == 4
        assert {"mean", "std", "p95", "p99", "max"}.issubset(res_ch["stats"].keys())

        # Direction scoring
        direction = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        res_dir = top_activating_from_store(store, "layer.0.out", direction=direction, k=3, score_mode="max")
        assert res_dir["top"][0]["id"] == 12

        # SAE latent scoring with a small in-memory SAE
        sae_cfg = SparseAutoEncoderConfig(d_in=8, d_sae=16, apply_b_dec_to_input=False)
        sae = SparseAutoEncoder(sae_cfg, model_config=None, cache=None)
        with torch.no_grad():
            sae.W_enc.zero_()
            sae.W_enc[2, 7] = 1.0
            sae.b_enc.zero_()
        res_sae = top_activating_from_store(store, "layer.0.out", sae=sae, latent=7, k=3)
        assert res_sae["target_desc"] == "sae:7"
        assert res_sae["top"][0]["id"] == 12

        # Filtering by label & search
        res_filt = top_activating_from_store(store, "layer.0.out", channel=0, label_filter="neg", search="cat", k=5)
        assert res_filt["scanned"] > 0
        assert all(r["label"] == "neg" and "cat" in r["text"] for r in res_filt["top"])
    finally:
        V.close_store(store)

    # Stub session test for top_activating_from_texts
    class _StubCache:
        def __init__(self):
            self.storage = {}

    class _StubModel:
        def __init__(self):
            self.cache = _StubCache()
            self.plugins = {"c": SimpleNamespace(kind="activation_cache", socket=SimpleNamespace(address="blk.0"))}

        def __call__(self, batch):
            # batch is list of texts; synthesize activations proportional to text length
            rows = []
            for i, txt in enumerate(batch):
                t = torch.zeros(3, 6)
                t[1, 4] = float(len(txt))
                rows.append(t)
            self.cache.storage["activation_cache"] = {"blk.0": torch.stack(rows)}

    stub_session = SimpleNamespace(model=_StubModel(), tokenizer=None, batch=lambda xs: list(xs))
    live = top_activating_from_texts(stub_session, ["hi", "a much longer sentence", "mid text"], "blk.0", channel=4, k=2)
    assert live["scanned"] == 3
    assert live["top"][0]["text"] == "a much longer sentence"
    assert live["top"][0]["peak_pos"] == 1


def test_top_activating_real_ironita_store():
    ironita = Path("/home/matteo/Ricerca/matformer_assets/act_ironita.lmdb")
    if not ironita.exists():
        pytest.skip("act_ironita.lmdb not present")
    res = top_activating_from_store(
        str(ironita),
        "encoder.blocks.layers.0.layer_output",
        channel=0,
        k=5,
        limit_scan=20,
    )
    assert res["scanned"] == 20
    assert len(res["top"]) == 5
    assert res["top"][0]["score"] >= res["top"][-1]["score"]
    assert res["top"][0]["text"]


def test_batch_projections_and_manifest(tmp_path):
    store_path = tmp_path / "batch_src.lmdb"
    store = _make_lmdb_store(store_path, n_seqs=12, dim=8)
    V.close_store(store)

    out_dir = tmp_path / "batch_out"
    manifest = BP.run_batch_projections(
        str(store_path),
        addresses=["layer.0.out", "layer.1.out"],
        methods=["pca"],
        dims=[2, 3],
        poolings=["mean"],
        output_dir=out_dir,
        export_mode="both",
        fmt="png",
        dpi=80,
        width_cm=12.0,
        height_cm=8.0,
        databank="activations",
    )
    assert manifest["count"] == 4
    assert manifest["error_count"] == 0
    assert (out_dir / "manifest.json").is_file()
    for item in manifest["items"]:
        assert Path(item["files"]["json"]).is_file()
        assert Path(item["files"]["csv"]).is_file()
        assert Path(item["files"]["image"]).is_file()
        assert "MEAN" in item["title"]


def test_reference_basis_lifecycle_and_frozen_projection(tmp_path):
    torch.manual_seed(7)
    vecs = torch.randn(40, 12)
    vecs[:20, 0] += 4.0
    vecs[20:, 1] -= 4.0

    basis = RB.fit_reference_basis(
        vecs,
        name="neutral_ref",
        address="encoder.blocks.layers.3.layer_output",
        pooling="mean",
        n_components=2,
        model_name="test-bert",
        dataset_desc="synthetic neutral corpus",
        save_dir=tmp_path,
    )
    assert basis.path and Path(basis.path).is_file()
    listed = RB.list_reference_bases(save_dir=tmp_path)
    assert any(b["basis_id"] == basis.basis_id for b in listed)

    loaded = RB.load_reference_basis(basis.basis_id, save_dir=tmp_path)
    assert loaded.basis_id == basis.basis_id
    assert torch.allclose(loaded.mean, basis.mean)
    assert torch.allclose(loaded.components, basis.components)

    # Empty neutral canvas (show_cloud=False)
    state_empty = RB.basis_to_reduction_state(loaded, show_cloud=False)
    assert state_empty.total_points == 0
    plot_empty = state_empty.build_plot()
    assert len(plot_empty.series) == 0
    assert plot_empty.bounds is not None

    # Project new vectors into frozen neutral basis
    new_v = torch.randn(5, 12)
    proj = A.project_vectors_frozen(state_empty, new_v)
    expected = (new_v - loaded.mean) @ loaded.components.T
    assert proj.shape == (5, 2)
    assert torch.allclose(proj, expected, atol=1e-5)

    # Faint reference cloud (show_cloud=True)
    state_cloud = RB.basis_to_reduction_state(loaded, show_cloud=True)
    assert state_cloud.total_points == 40
    assert len(state_cloud.build_plot().series) >= 1

    # RPC path via StoreCommands
    store_path = tmp_path / "basis_store.lmdb"
    store = _make_lmdb_store(store_path, n_seqs=12, dim=8)
    V.close_store(store)
    sc = StoreCommands()
    fit_res = sc.fit_reference_basis(
        name="store_ref",
        address="layer.0.out",
        pooling="mean",
        n_components=2,
        path=str(store_path),
        save_dir=str(tmp_path / "bases"),
    )
    bid = fit_res["basis_id"]
    lst = sc.list_reference_bases(save_dir=str(tmp_path / "bases"))
    assert lst["count"] == 1 and lst["bases"][0]["basis_id"] == bid
    opened = sc.open_reference_basis(bid, show_cloud=False, save_dir=str(tmp_path / "bases"))
    assert opened["reduction_id"]
    assert opened["basis"]["basis_id"] == bid
    assert opened["plot"].series == []


def test_new_wizards_load_and_plan():
    for wid, answers in (
        (
            "batch_project",
            {
                "store_path": "/tmp/a.lmdb",
                "addresses": "layer.0.out",
                "methods": "pca",
                "dims": "2",
                "poolings": "mean",
                "output_dir": "/tmp/out",
            },
        ),
        (
            "top_activating",
            {
                "source_mode": "store",
                "store_path": "/tmp/a.lmdb",
                "address": "layer.0.out",
                "target_mode": "channel",
                "channel": 3,
            },
        ),
    ):
        w = wizards.load(wid)
        sch = wizards.schema(w, answers)
        assert sch["steps"]
        plan = wizards.plan(w, answers)
        assert plan["errors"] == []
        assert plan["lines"]


@pytest.mark.parametrize("backend", ["lmdb", "duckdb"])
def test_reference_basis_and_artifacts_inside_activation_store(tmp_path, backend):
    ext = "duckdb" if backend == "duckdb" else "lmdb"
    store_path = tmp_path / f"basis_embedded.{ext}"
    if backend == "duckdb":
        cfg = ActivationDuckDBStoreConfig(filename=str(store_path), databank="activations", readonly=False, preload=False)
        st = ActivationDuckDBStore(cfg)
    else:
        cfg = ActivationLMDBStoreConfig(filename=str(store_path), databank="activations", readonly=False, preload=False)
        st = ActivationLMDBStore(cfg)

    torch.manual_seed(99)
    seq_rows = [(i, json.dumps({"text": f"doc {i}", "label": "a" if i % 2 == 0 else "b"})) for i in range(10)]
    act_rows = [st._encode(i, "layer.0.out", torch.randn(3, 8)) for i in range(10)]
    st._write(seq_rows, act_rows)
    st.next_id = st._count()
    st.flush()

    # Generic named tensor artifact round-trip
    st.save_artifact("steering_bundle", "probe_v1", {"alpha": 1.5}, {"w": torch.arange(8, dtype=torch.float32)})
    meta, tensors = st.load_artifact("steering_bundle", "probe_v1")
    assert meta["alpha"] == 1.5
    assert torch.allclose(tensors["w"], torch.arange(8, dtype=torch.float32))
    assert len(st.list_artifacts("steering_bundle")) == 1

    # ReferenceBasis persisted inside ActivationStore
    vecs = torch.randn(16, 8)
    basis = RB.fit_reference_basis(
        vecs,
        name="embedded_neutral",
        address="layer.0.out",
        pooling="mean",
        n_components=2,
        store=st,
    )
    assert basis.storage == "store"
    assert st.list_databank() == ["activations"]  # legacy readers unaffected
    assert st.inspect()["reference_basis_count"] == 1

    V.close_store(st)

    # Reopen read-only via StoreCommands and verify list / open / frozen projection
    sc = StoreCommands()
    listed = sc.list_reference_bases(path=str(store_path), backend=backend, save_dir=str(tmp_path / "empty_dir"))
    assert any(b["basis_id"] == basis.basis_id and b["storage"] == "store" for b in listed["bases"])

    opened = sc.open_reference_basis(basis.basis_id, show_cloud=False, path=str(store_path), backend=backend, save_dir=str(tmp_path / "empty_dir"))
    assert opened["basis"]["basis_id"] == basis.basis_id
    state = A.get_reduction(opened["reduction_id"])
    probe_v = torch.randn(3, 8)
    assert torch.allclose(A.project_vectors_frozen(state, probe_v), basis.project(probe_v), atol=1e-5)

    # Fit another basis directly into the store via RPC (save_in_store=True) and delete it
    fit2 = sc.fit_reference_basis(
        name="rpc_embedded",
        address="layer.0.out",
        pooling="mean",
        n_components=2,
        path=str(store_path),
        backend=backend,
        save_in_store=True,
    )
    assert fit2["basis"]["storage"] == "store"
    del_res = sc.delete_reference_basis(fit2["basis_id"], path=str(store_path), backend=backend)
    assert del_res["from_store"] is True
    sc.close()

