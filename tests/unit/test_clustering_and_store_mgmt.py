import csv
import io
import json
from pathlib import Path

import pytest
import torch

from matformer import vectors as V
from matformer.matformer_registry import registry
from matformer.plugins.plugin_modules.save_activations import (
    ActivationDuckDBStore,
    ActivationDuckDBStoreConfig,
    ActivationLMDBStore,
    ActivationLMDBStoreConfig,
)
from matformer.vectors import analysis as A
from matformer.vectors import clustering as C
from matformer.interface.commands.vectors import StoreCommands, VectorCommands


def _make_store(path: Path, *, backend: str = "lmdb", banks=("bank_a", "bank_b"), n_seqs: int = 12, dim: int = 8):
    if backend == "duckdb":
        cfg = ActivationDuckDBStoreConfig(filename=str(path), databank=banks[0], readonly=False, preload=False)
        store = ActivationDuckDBStore(cfg)
    else:
        cfg = ActivationLMDBStoreConfig(filename=str(path), databank=banks[0], readonly=False, preload=False)
        store = ActivationLMDBStore(cfg)

    torch.manual_seed(0)
    labels = ["cat", "dog", "bird"]
    for b_idx, bank in enumerate(banks):
        store.switch_databank(bank)
        seq_rows = []
        act_rows = []
        for sid in range(n_seqs):
            lbl = labels[sid % len(labels)]
            cluster_center = float((sid % len(labels)) * 10 + b_idx)
            meta = {"text": f"sample {bank} #{sid} about {lbl}", "label": lbl, "idx": sid}
            seq_rows.append((sid, json.dumps(meta)))
            for addr in ("layer.0.out", "layer.1.out"):
                t = torch.randn(4, dim) * 0.1 + cluster_center
                act_rows.append(store._encode(sid, addr, t))
        store._write(seq_rows, act_rows)
        store.next_id = store._count()
    store.flush()
    store.switch_databank(banks[0])
    return store


def test_kmeans_clustering_registry_and_catalog_lifecycle(tmp_path):
    methods = C.list_clusterers()
    assert any(m["algorithm"] == "kmeans" for m in methods)
    km = registry.create("clusterer", "kmeans")
    assert isinstance(km, C.KMeansClusterer)

    # Separable 3-cluster synthetic data
    torch.manual_seed(7)
    c0 = torch.randn(10, 6) * 0.1 + torch.tensor([10.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    c1 = torch.randn(10, 6) * 0.1 + torch.tensor([0.0, 10.0, 0.0, 0.0, 0.0, 0.0])
    c2 = torch.randn(10, 6) * 0.1 + torch.tensor([0.0, 0.0, 10.0, 0.0, 0.0, 0.0])
    vecs = torch.cat([c0, c1, c2], dim=0)
    ids = list(range(30))
    metas = [{"label": ["alpha", "beta", "gamma"][i // 10], "text": f"doc {i}"} for i in ids]
    texts = [m["text"] for m in metas]

    red = A.reduce_vectors(
        ids, vecs, metas, texts,
        databank="bank_a", address="layer.0.out", method="pca", n_components=2, pooling="mean",
    )
    state = A.get_reduction(red["reduction_id"])

    # Euclidean in coords space
    cat_euc = C.cluster_reduction(state, algorithm="kmeans", params={"n_clusters": 3, "metric": "euclidean", "space": "coords", "random_state": 0})
    assert len(cat_euc.clusters) == 3
    assert [c.id for c in cat_euc.clusters] == [0, 1, 2]
    assert sorted(len(c.member_indices) for c in cat_euc.clusters) == [10, 10, 10]
    assert cat_euc.pooling == "mean"
    assert all(c.source == "auto" for c in cat_euc.clusters)
    assert all(len(c.centroid_coords) == 2 and len(c.centroid_vector) == 6 for c in cat_euc.clusters)

    # Cosine in vectors space
    cat_cos = C.cluster_reduction(state, algorithm="kmeans", params={"n_clusters": 3, "metric": "cosine", "space": "vectors", "init": "random", "n_init": 5, "max_iter": 100, "tol": 1e-5, "random_state": 1})
    assert sorted(len(c.member_indices) for c in cat_cos.clusters) == [10, 10, 10]

    # Manual registration + rename + delete + serialization round-trip
    manual = cat_euc.add_manual_cluster([0, 1, 2, 1], member_ids=[0, 1, 2, 1], label="custom", coords=state.coords, vectors=state.vectors)
    assert manual.id == 3
    assert manual.source == "manual"
    assert manual.member_indices == [0, 1, 2]
    cat_euc.set_label(0, "renamed-0")
    assert cat_euc.get_cluster(0).label == "renamed-0"

    restored = C.ClusterCatalog.from_dict(cat_euc.to_dict())
    assert restored.uuid == cat_euc.uuid
    assert len(restored.clusters) == 4
    assert restored.get_cluster(3).source == "manual"
    restored.delete_cluster(3)
    assert len(restored.clusters) == 3

    # Export (N examples and all) + edit + re-import across JSON, JSONL, CSV
    texts_by_id = dict(zip(state.ids, state.texts))
    labels_by_id = dict(zip(state.ids, state.labels))

    exp_n = C.export_clusters(restored, texts_by_id, labels_by_id, max_examples=2, fmt="json")
    parsed_n = json.loads(exp_n["text"])
    assert parsed_n["catalog_uuid"] == restored.uuid
    assert all(len(c["examples"]) == 2 for c in parsed_n["clusters"])

    exp_all_path = tmp_path / "clusters_all.json"
    exp_all = C.export_clusters(restored, texts_by_id, labels_by_id, max_examples=None, fmt="json", path=exp_all_path)
    assert exp_all_path.is_file()
    parsed_all = json.loads(exp_all["text"])
    assert all(len(c["examples"]) == 10 for c in parsed_all["clusters"])

    # Simulate external LLM annotation in JSON
    for c in parsed_all["clusters"]:
        c["label"] = f"llm-topic-{c['id']}"
        c["meta"]["annotated_by"] = "llm"
    exp_all_path.write_text(json.dumps(parsed_all), encoding="utf-8")
    imp_json = C.import_cluster_labels(restored, exp_all_path, strict_uuid=True)
    assert imp_json["updated"] == 3
    assert not imp_json["uuid_mismatch"]
    assert restored.get_cluster(1).label == "llm-topic-1"
    assert restored.get_cluster(1).meta["annotated_by"] == "llm"

    # JSONL export + edit + re-import
    exp_jl = C.export_clusters(restored, texts_by_id, labels_by_id, max_examples=3, fmt="jsonl")
    jl_rows = [json.loads(ln) for ln in exp_jl["text"].splitlines() if ln.strip()]
    for r in jl_rows:
        r["label"] = f"jsonl-{r['id']}"
    imp_jl = C.import_cluster_labels(restored, "\n".join(json.dumps(r) for r in jl_rows), fmt="jsonl", strict_uuid=True)
    assert imp_jl["updated"] == 3
    assert restored.get_cluster(2).label == "jsonl-2"

    # CSV export + edit + re-import
    csv_path = tmp_path / "clusters.csv"
    C.export_clusters(restored, texts_by_id, labels_by_id, max_examples=0, fmt="csv", path=csv_path)
    csv_rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8").splitlines()))
    assert len(csv_rows) == 3
    for r in csv_rows:
        r["label"] = f"csv-{r['id']}"
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(csv_rows[0].keys()))
    writer.writeheader()
    writer.writerows(csv_rows)
    csv_path.write_text(buf.getvalue(), encoding="utf-8")
    imp_csv = C.import_cluster_labels(restored, csv_path, strict_uuid=True)
    assert imp_csv["updated"] == 3
    assert restored.get_cluster(0).label == "csv-0"

    # UUID mismatch handling: warn when non-strict, raise when strict
    bad_payload = {**parsed_all, "catalog_uuid": "00000000-0000-0000-0000-000000000000"}
    with pytest.raises(ValueError, match="UUID mismatch"):
        C.import_cluster_labels(restored, bad_payload, strict_uuid=True)
    warn_res = C.import_cluster_labels(restored, bad_payload, strict_uuid=False)
    assert warn_res["uuid_mismatch"] is True
    assert len(warn_res["warnings"]) == 1


@pytest.mark.parametrize("backend", ["lmdb", "duckdb"])
def test_export_search_same_store_and_clone_bank(tmp_path, backend):
    store = _make_store(tmp_path / f"main.{backend}", backend=backend, banks=("bank_a", "bank_b"), n_seqs=12, dim=6)
    try:
        res = store.export_subset(None, databanks=["bank_a"], search="#7", target_databank="found")
        assert res["databanks"]["found"]["rows"] == 1
        assert store.databank == "bank_a"
        assert store.list_databank() == ["bank_a", "bank_b", "found"]
        assert store.list_rows("found")["total"] == 1
        assert store.list_rows("bank_a")["total"] == 12

        res = store.export_subset(None, databanks=["bank_a"], labels=["cat"], target_databank="cats")
        assert res["databanks"]["cats"]["rows"] == 4

        clone = store.clone_bank("bank_b", "bank_b_copy")
        assert clone["total_rows"] == 12
        assert store.list_rows("bank_b_copy")["total"] == 12
        assert store.list_rows("bank_b_copy", label="dog")["total"] == 4

        with pytest.raises(ValueError):
            store.clone_bank("bank_b", "bank_b_copy")
        with pytest.raises(ValueError):
            store.export_subset(None, databanks=["bank_a"])
        with pytest.raises(ValueError):
            store.export_subset(None, databanks=["bank_a", "bank_b"], target_databank="x")
        assert "x" not in store.list_databank()

        new_path = tmp_path / f"sub.{backend}"
        res = store.export_subset(str(new_path), databanks=["bank_a"], search="#3", target_databank="renamed")
        assert res["databanks"] == {"renamed": {"rows": 1, "addresses": ["layer.0.out", "layer.1.out"]}}
    finally:
        store.close()


@pytest.mark.parametrize("backend", ["lmdb", "duckdb"])
def test_activation_store_management_clusters_and_subset_export(tmp_path, backend):
    ext = "duckdb" if backend == "duckdb" else "lmdb"
    store_path = tmp_path / f"main.{ext}"
    store = _make_store(store_path, backend=backend, banks=("bank_a", "bank_b"), n_seqs=12, dim=6)
    try:
        # inspect()
        info = store.inspect()
        assert info["backend"] == backend
        assert info["file_size_bytes"] > 0
        assert info["cluster_catalog_count"] == 0
        assert [b["name"] for b in info["databanks"]] == ["bank_a", "bank_b"]
        assert info["databanks"][0]["row_count"] == 12
        assert info["databanks"][0]["addresses"] == ["layer.0.out", "layer.1.out"]
        assert set(info["databanks"][0]["sample_meta_keys"]) >= {"text", "label", "idx"}
        assert info["databanks"][0]["has_clusters"] is False

        # list_rows pagination + filters
        page = store.list_rows("bank_a", offset=2, limit=4)
        assert page["total"] == 12
        assert [r["id"] for r in page["rows"]] == [2, 3, 4, 5]
        assert page["rows"][0]["num_tokens"] == 4
        assert page["rows"][0]["addresses"] == ["layer.0.out", "layer.1.out"]

        by_label = store.list_rows("bank_a", label="cat")
        assert by_label["total"] == 4
        assert all(r["label"] == "cat" for r in by_label["rows"])

        by_search = store.list_rows("bank_a", search="#7")
        assert by_search["total"] == 1
        assert by_search["rows"][0]["id"] == 7

        by_addr = store.list_rows("bank_a", address="layer.1.out", limit=3)
        assert by_addr["total"] == 12
        assert len(by_addr["rows"]) == 3

        # get_row
        detail = store.get_row("bank_a", 3)
        assert detail["id"] == 3
        assert detail["label"] == "cat"
        assert detail["tensors"]["layer.0.out"]["shape"] == [4, 6]
        with pytest.raises(KeyError):
            store.get_row("bank_a", 999)

        # Save, list, load, delete cluster catalog inside the store
        cat = C.ClusterCatalog(
            databank="bank_a",
            address="layer.0.out",
            method="pca",
            n_components=2,
            pooling="mean",
            algorithm="kmeans",
            clusters=[
                C.ClusterEntry(id=0, label="felines", source="auto", member_indices=[0, 3, 6], member_ids=[0, 3, 6]),
                C.ClusterEntry(id=1, label="canines", source="manual", member_indices=[1, 4, 7], member_ids=[1, 4, 7]),
            ],
        )
        saved = store.save_cluster_catalog(cat)
        assert saved["uuid"] == cat.uuid
        listed = store.list_cluster_catalogs(databank="bank_a")
        assert len(listed) == 1 and listed[0]["uuid"] == cat.uuid
        loaded = store.load_cluster_catalog(cat.uuid)
        assert len(loaded["clusters"]) == 2
        assert store.inspect()["databanks"][0]["has_clusters"] is True
        assert store.inspect()["cluster_catalog_count"] == 1

        # export_subset by address + row_ids
        sub_rows_path = tmp_path / f"sub_rows.{ext}"
        res_rows = store.export_subset(
            str(sub_rows_path), databanks=["bank_a"], addresses=["layer.0.out"], row_ids=[0, 3, 6, 9],
        )
        assert res_rows["total_rows"] == 4
        assert res_rows["databanks"]["bank_a"]["addresses"] == ["layer.0.out"]

        # export_subset by cluster_ids (with remapped clusters included)
        sub_cl_path = tmp_path / f"sub_cluster.{ext}"
        res_cl = store.export_subset(
            str(sub_cl_path), addresses=["layer.1.out"], cluster_ids=[0], catalog_uuid=cat.uuid, include_clusters=True,
        )
        assert res_cl["total_rows"] == 3
        assert res_cl["cluster_catalogs"] == 1

        # delete_rows (first, middle, last)
        del_res = store.delete_rows("bank_a", [0, 5, 11])
        assert del_res["deleted_rows"] == 3
        assert del_res["deleted_tensors"] == 6
        assert del_res["remaining_rows"] == 9
        with pytest.raises(KeyError):
            store.get_row("bank_a", 5)

        # delete_bank
        drop_res = store.delete_bank("bank_b")
        assert drop_res["deleted"] == "bank_b"
        assert drop_res["remaining_databanks"] == ["bank_a"]
        assert store.list_databank() == ["bank_a"]

        # delete_cluster_catalog
        store.delete_cluster_catalog(cat.uuid)
        assert store.list_cluster_catalogs() == []
    finally:
        store.close()

    # Verify exported cluster subset store is dense and readable standalone
    sub_cfg = (
        ActivationDuckDBStoreConfig(filename=str(sub_cl_path), databank="bank_a", readonly=True, preload=False)
        if backend == "duckdb"
        else ActivationLMDBStoreConfig(filename=str(sub_cl_path), databank="bank_a", readonly=True, preload=False)
    )
    sub_cls = ActivationDuckDBStore if backend == "duckdb" else ActivationLMDBStore
    sub_store = sub_cls(sub_cfg)
    try:
        sub_info = sub_store.inspect()
        assert sub_info["databanks"][0]["row_count"] == 3
        assert sub_info["databanks"][0]["addresses"] == ["layer.1.out"]
        assert sub_info["cluster_catalog_count"] == 1
        remapped = sub_store.load_cluster_catalog(cat.uuid)
        assert len(remapped["clusters"]) == 1
        assert remapped["clusters"][0]["member_ids"] == [0, 1, 2]
        batch = sub_store.fetch("layer.1.out", [0, 1, 2])
        assert batch.tensor.shape[0] == 3
        with pytest.raises(PermissionError):
            sub_store.delete_rows("bank_a", [0])
    finally:
        sub_store.close()


def test_store_commands_rpc_management_and_clustering(tmp_path):
    C.CLUSTER_CATALOGS.clear()
    store_path = tmp_path / "rpc_store.lmdb"
    st = _make_store(store_path, backend="lmdb", banks=("activations", "extra"), n_seqs=15, dim=6)
    V.close_store(st)

    sc = StoreCommands()
    try:
        # inspect opens detached store AND returns backward-compatible databanks + rich databank_details
        insp = sc.inspect(path=str(store_path))
        assert insp["databanks"] == ["activations", "extra"]
        assert insp["file_size_bytes"] > 0
        assert len(insp["databank_details"]) == 2
        assert insp["cluster_catalog_count"] == 0

        # rows & row_detail
        rows_res = sc.rows(databank="activations", offset=0, limit=5, label="dog")
        assert rows_res["total"] == 5
        assert all(r["label"] == "dog" for r in rows_res["rows"])
        first_id = rows_res["rows"][0]["id"]
        det = sc.row_detail(first_id, databank="activations")
        assert det["id"] == first_id
        assert "layer.0.out" in det["tensors"]

        # reduce + cluster_methods + cluster_run + cluster_register + list/get/rename/export/import/delete
        cm = sc.cluster_methods()
        assert any(m["algorithm"] == "kmeans" for m in cm["methods"])

        red = sc.reduce(address="layer.0.out", method="pca", n_components=2, pool="mean")
        rid = red["reduction_id"]

        run_res = sc.cluster_run(rid, algorithm="kmeans", params={"n_clusters": 3, "random_state": 0}, save=True)
        cid = run_res["uuid"]
        assert run_res["saved"] is True
        assert run_res["cluster_count"] == 3

        reg_res = sc.cluster_register(rid, member_indices=[0, 1, 2], label="manual-group", catalog_uuid=cid, save=True)
        assert reg_res["cluster"]["id"] == 3
        assert reg_res["cluster"]["source"] == "manual"

        listed = sc.cluster_list(databank="activations", reduction_id=rid)
        assert listed["count"] == 1
        assert listed["catalogs"][0]["uuid"] == cid

        got = sc.cluster_get(cid)
        assert len(got["catalog"]["clusters"]) == 4

        renamed = sc.cluster_rename(cid, 0, "cluster-zero")
        assert renamed["cluster"]["label"] == "cluster-zero"

        exp = sc.cluster_export(cid, max_examples=2, fmt="json")
        payload = json.loads(exp["text"])
        assert payload["catalog_uuid"] == cid
        for cl in payload["clusters"]:
            cl["label"] = f"imported-{cl['id']}"
        imp = sc.cluster_import(cid, content=json.dumps(payload), fmt="json", strict_uuid=True)
        assert imp["updated"] == 4
        assert sc.cluster_get(cid)["catalog"]["clusters"][0]["label"] == "imported-0"

        # export_subset via RPC
        sub_path = tmp_path / "rpc_sub.lmdb"
        sub_res = sc.export_subset(str(sub_path), addresses=["layer.0.out"], cluster_ids=[0], catalog_uuid=cid)
        assert sub_res["total_rows"] > 0
        assert sub_res["cluster_catalogs"] == 1

        # delete one cluster, then whole catalog
        sc.cluster_delete(cid, cluster_id=3)
        assert len(sc.cluster_get(cid)["catalog"]["clusters"]) == 3
        sc.cluster_delete(cid)
        with pytest.raises(KeyError):
            sc.cluster_get(cid)

        # delete_rows & delete_bank via RPC (auto-upgrades readonly detached handle)
        dr = sc.delete_rows([0, 1], databank="activations")
        assert dr["deleted_rows"] == 2
        assert dr["remaining_rows"] == 13
        db = sc.delete_bank("extra")
        assert db["deleted"] == "extra"
        assert db["remaining_databanks"] == ["activations"]
    finally:
        sc.forget()


def test_vector_record_pooling_roundtrip_and_backcompat(tmp_path):
    act_path = tmp_path / "acts.lmdb"
    vec_path = tmp_path / "vecs.lmdb"
    st = _make_store(act_path, backend="lmdb", banks=("default",), n_seqs=6, dim=4)
    V.close_store(st)

    vc = VectorCommands()
    # Direct VectorRecord with pooling
    saved = vc.save(name="v1", vector=[1.0, 2.0, 3.0, 4.0], kind="embedding", address="layer.0.out", pooling="last",
                    filename=str(vec_path), databank="vectors")
    assert saved["vector"]["pooling"] == "last"
    assert saved["vector"]["pool"] == "last"

    # Backward compatibility: simulate legacy record written without "pooling" key
    phys = V.store({"filename": str(vec_path), "backend": "lmdb", "databank": "vectors", "readonly": False})
    legacy_meta = {
        "schema": 1, "name": "legacy_v", "kind": "embedding", "label": "old",
        "address": "layer.0.out", "alpha": 1.0, "description": "", "tags": [],
        "metric": "cosine", "model": None, "source": None, "pool": "mean",
        "dim": 4, "norm": 1.0, "normalized": True, "created": 0.0, "meta": {}, "_address": "vector",
    }
    sid = int(phys.next_id)
    phys._write([(sid, json.dumps(legacy_meta))], [phys._encode(sid, "vector", torch.ones(4))])
    phys.next_id = sid + 1
    phys.flush()

    # vectors.pool propagates pooling
    pool_res = vc.pool(source_store=str(act_path), pooling="max", filename=str(vec_path), databank="vectors")
    assert pool_res["saved"] > 0
    assert pool_res["pooling"] == "max"

    # vectors.contrastive propagates pooling
    con_res = vc.contrastive(
        name="steer_dir", address="layer.0.out", source_store=str(act_path),
        positive_label="cat", negative_label="dog", pooling="last",
        filename=str(vec_path), databank="vectors",
    )
    assert con_res["vector"]["pooling"] == "last"

    # vectors.list exposes pooling on every record (including legacy)
    listed = vc.list(filename=str(vec_path), databank="vectors")
    by_name = {r["name"]: r for r in listed["vectors"]}
    assert by_name["v1"]["pooling"] == "last"
    assert by_name["legacy_v"]["pooling"] == "mean"
    assert by_name["steer_dir"]["pooling"] == "last"
    assert any(r["pooling"] == "max" for r in listed["vectors"])
    V.close_store(phys)


def test_backcompat_read_real_act_ironita_readonly():
    real_path = Path("/home/matteo/Ricerca/matformer_assets/act_ironita.lmdb")
    if not real_path.is_file():
        pytest.skip("act_ironita.lmdb not present")
    cfg = ActivationLMDBStoreConfig(filename=str(real_path), databank="activations", readonly=True, preload=False)
    store = ActivationLMDBStore(cfg)
    try:
        info = store.inspect()
        assert info["backend"] == "lmdb"
        assert info["file_size_bytes"] > 0
        assert info["cluster_catalog_count"] >= 0
        assert len(info["databanks"]) >= 1
        bank0 = info["databanks"][0]
        assert bank0["row_count"] > 0
        assert len(bank0["addresses"]) > 0

        page = store.list_rows(limit=5)
        assert page["total"] == bank0["row_count"]
        assert len(page["rows"]) == 5
        assert page["rows"][0]["addresses"]
    finally:
        store.close()
