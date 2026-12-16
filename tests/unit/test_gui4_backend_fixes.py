import asyncio
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from matformer import vectors as V
from matformer.interface.commands.mdat import MDatCommands
from matformer.data.mdat.lmdb_store import LMDBDataset, compress_func, decompress_func
from matformer.plugins.plugin_modules.save_activations import list_store_databanks
from matformer.interface.server.core import Server
from matformer.interface.commands.fs import FsCommands, _resolve_asset_category, execute_rsync_job
from matformer.interface.server.machine import SlurmCluster
from matformer.interface.server.jobs import QUEUED, RUNNING, Job
from matformer.utils import env_variables, matformer_assets
from matformer.utils.presentations.viz_objects import Plot
from matformer.vectors import analysis as A
from matformer.interface.commands.vectors import StoreCommands, VectorCommands, execute_reduce_job


def test_lmdb_zstd_thread_safety_and_readers(tmp_path):
    db_path = str(tmp_path / "threaded.dat")
    ds = LMDBDataset.open(db_path, readonly=False, compressed=True, compression_level=3, map_size=1 << 24)
    try:
        for i in range(60):
            ds.write(f"document-payload-{i}-" + ("abc123" * 20), key=i)
        ds.sync_length()
        assert ds.env.info()["max_readers"] == env_variables.LMDB_MAX_READERS
        assert ds.env.info()["max_readers"] >= 126
    finally:
        ds.close()

    reader = LMDBDataset.open(db_path, readonly=True, compressed=True, compression_level=3, map_size=1 << 24)
    errors = []

    def worker(tid):
        try:
            for k in range(60):
                idx = (k + tid * 7) % 60
                raw = reader[idx]
                assert f"document-payload-{idx}-".encode() in raw
                blob = compress_func(raw, 3)
                assert decompress_func(blob) == raw
        except Exception as exc:
            errors.append(exc)

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(worker, t) for t in range(8)]
            for f in futs:
                f.result()
        assert not errors
    finally:
        reader.close()


def test_mdat_commands_call_lock_and_pretok_reuse(tmp_path):
    from matformer.data.mdat.mdat import MDat

    cmds = MDatCommands()
    assert isinstance(cmds._lock, type(threading.RLock()))

    # Verify MDat._load_pretok_dbs reuses existing handles without bumping _refcount
    pretok_dir = tmp_path / "pretok" / "stratA" / "ds1"
    pretok_dir.mkdir(parents=True)
    tok_path = str(pretok_dir / "tokens.dat")
    w = LMDBDataset.open(tok_path, readonly=False, compressed=False, map_size=1 << 20)
    w.write(b"tok0", key=0)
    w.close()

    m = MDat()
    m.readonly = True
    m.config_id = 1
    m.folder_name = "ds1"
    m.pretok_base_path = str(tmp_path / "pretok")
    m.config_db = MagicMock()
    m.config_db.get_strategy_dbs.return_value = [
        {"id": 1, "is_tokens": 1, "is_chunks": 0, "is_extra": None, "compression_level": 0}
    ]
    m.config_db.get_storage_db_info.return_value = {"disk_size": 4096, "map_size": 1 << 20}

    m._load_pretok_dbs("stratA")
    handle = m.pretok_db["tokens"]
    assert handle._refcount == 1
    m._load_pretok_dbs("stratA")
    assert m.pretok_db["tokens"] is handle
    assert handle._refcount == 1
    m._close_storage_dbs(_type="pretok")
    assert handle._closed


def test_store_assets_expansion_at_root(tmp_path, monkeypatch):
    assets_dir = tmp_path / "my_assets"
    monkeypatch.setenv("MATFORMER_ASSETS", str(assets_dir))
    matformer_assets.reload()
    try:
        spec = {"filename": "$STORE_ASSETS/nested/vectors.lmdb", "backend": "lmdb", "databank": "vectors", "readonly": False}
        vs = V.store(spec)
        try:
            V.save(vs, V.VectorRecord(name="v1", vector=[1.0, 2.0, 3.0], kind="embedding", label="pos", address="layers.0"))
        finally:
            V.close_store(vs)

        expected = assets_dir / "stores" / "nested" / "vectors.lmdb"
        assert expected.exists()
        assert "vectors" in V.list_databanks("$STORE_ASSETS/nested/vectors.lmdb")
        assert "vectors" in list_store_databanks("$STORE_ASSETS/nested/vectors.lmdb")

        vc = VectorCommands()
        listed = vc.list(path="$STORE_ASSETS/nested/vectors.lmdb", databank="vectors")
        assert listed["count"] == 1
        assert listed["addresses"] == ["layers.0"]
    finally:
        monkeypatch.delenv("MATFORMER_ASSETS", raising=False)
        matformer_assets.reload()


def test_vectors_list_addresses_and_all_addresses_reduce(tmp_path):
    vec_file = tmp_path / "multi_addr.lmdb"
    vs = V.store({"filename": str(vec_file), "databank": "vectors", "readonly": False})
    torch.manual_seed(0)
    for addr in ("layers.10", "layers.2"):
        for i in range(6):
            lbl = "pos" if i < 3 else "neg"
            shift = 3.0 if addr == "layers.2" else -3.0
            v = (torch.randn(5) + shift).tolist()
            V.save(vs, V.VectorRecord(
                name=f"{addr}-{i}", vector=v, kind="embedding", label=lbl,
                address=addr, meta={"text": f"sample {i}"},
            ))
    V.close_store(vs)

    vc = VectorCommands()
    listed_all = vc.list(filename=str(vec_file), databank="vectors")
    assert listed_all["addresses"] == ["layers.2", "layers.10"]
    assert listed_all["count"] == 12

    listed_l2 = vc.list(filename=str(vec_file), databank="vectors", address="layers.2")
    assert listed_l2["count"] == 6
    assert listed_l2["addresses"] == ["layers.2", "layers.10"]

    # Default reduce picks first natural-sorted address (layers.2), not all 12
    res_single = vc.reduce(filename=str(vec_file), databank="vectors", method="pca", n_components=2)
    assert res_single["address"] == "layers.2"
    assert res_single["total_points"] == 6
    assert res_single["all_addresses"] is False

    # all_addresses=True combines all 12 with address in metadata & hover text
    res_all = vc.reduce(filename=str(vec_file), databank="vectors", method="pca", n_components=2, all_addresses=True)
    assert res_all["address"] is None
    assert res_all["total_points"] == 12
    assert res_all["all_addresses"] is True
    assert all("address" in pt and pt["address"] in ("layers.2", "layers.10") for pt in res_all["points"])
    assert all(f"[{pt['address']}]" in pt["text"] for pt in res_all["points"])


def test_execute_reduce_job_and_as_job_submission(tmp_path):
    vec_file = tmp_path / "job_vecs.lmdb"
    vs = V.store({"filename": str(vec_file), "databank": "vectors", "readonly": False})
    torch.manual_seed(1)
    for i in range(8):
        V.save(vs, V.VectorRecord(name=f"v{i}", vector=torch.randn(6).tolist(), kind="embedding", label=f"g{i%2}", address="layers.0"))
    V.close_store(vs)

    runtime_dir = tmp_path / "job_runtime"
    out = execute_reduce_job({
        "source_kind": "vector",
        "store": {"filename": str(vec_file), "backend": "lmdb", "databank": "vectors"},
        "address": "layers.0",
        "method": "pca",
        "n_components": 2,
        "runtime": str(runtime_dir),
    })
    assert Path(out["result_path"]).is_file()
    assert Path(out["reduction_path"]).is_file()
    saved_json = json.loads(Path(out["result_path"]).read_text(encoding="utf-8"))
    assert saved_json["reduction_id"] == out["reduction_id"]
    assert saved_json["total_points"] == 8

    # Reload into cache via StoreCommands.load_reduction and verify inverse_project works
    A.REDUCTIONS_BY_ID.clear()
    sc = StoreCommands()
    reloaded = sc.load_reduction(out["reduction_path"])
    assert reloaded["reduction_id"] == out["reduction_id"]
    inv = sc.inverse_project(out["reduction_id"], [0.0, 0.0])
    assert inv["dim"] == 6

    # Verify as_job=True submits via submit_python_job
    fake_job = Job("reduce", "reduce-pca", "reduce")
    fake_job.runtime = str(tmp_path / "fake_rt")
    vc = VectorCommands()
    with patch("matformer.interface.server.jobs.submit_python_job", return_value=fake_job) as mock_submit:
        resp = vc.reduce(filename=str(vec_file), databank="vectors", as_job=True)
    assert resp["as_job"] is True
    assert resp["job"] == fake_job.id
    assert resp["result_path"].endswith("result.json")
    assert resp["reduction_path"].endswith("reduction.pkl")
    mock_submit.assert_called_once()


def test_contrastive_vector_store_mode(tmp_path):
    vec_file = tmp_path / "contrast_src.lmdb"
    vs = V.store({"filename": str(vec_file), "databank": "vectors", "readonly": False})
    for i in range(3):
        V.save(vs, V.VectorRecord(name=f"p{i}", vector=[4.0, 0.0, 0.0], kind="embedding", label="good", address="layers.1", metric="dot"))
        V.save(vs, V.VectorRecord(name=f"n{i}", vector=[1.0, 0.0, 0.0], kind="embedding", label="bad", address="layers.1", metric="dot"))
    V.close_store(vs)

    vc = VectorCommands()
    res = vc.contrastive(
        name="steer-from-vecstore",
        address="layers.1",
        mode="store",
        source_store={"filename": str(vec_file), "backend": "lmdb", "databank": "vectors"},
        positive_label="good",
        negative_label="bad",
        store={"filename": str(vec_file), "backend": "lmdb", "databank": "vectors"},
    )
    assert res["n_positive"] == 3
    assert res["n_negative"] == 3
    assert pytest.approx(res["separation_norm"], rel=1e-4) == 3.0


def test_server_shutdown_does_not_hang_with_open_client():
    async def run():
        srv = Server({"host": "127.0.0.1", "port": 0, "name": "test-shutdown", "api_key": ""})
        await srv.serving()
        port = srv._tcp.sockets[0].getsockname()[1]
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            # Keep connection deliberately open and ensure shutdown returns promptly
            t0 = time.monotonic()
            await srv.shutdown(timeout=0.5)
            elapsed = time.monotonic() - t0
            assert elapsed < 1.5
            assert len(srv.conns) == 0
        finally:
            writer.close()

    asyncio.run(run())


def test_slurm_cluster_history_persistence(tmp_path):
    hist = tmp_path / "cluster_jobs_history.json"
    c1 = SlurmCluster(run_loop=False, history_path=hist)
    job = Job(
        "training", "train-bert", "proj1",
        spec={"config": ["cfg.yaml"]},
        machine="cluster",
        request={"partition": "gpu", "wizard_id": "train", "wizard_answers": {"epochs": 3}},
    )
    c1.submit(job)
    job.set(status=RUNNING, slurm_id="98765")
    assert hist.is_file()

    c2 = SlurmCluster(run_loop=False, history_path=hist)
    assert c2.knows(job.id)
    restored = c2.get(job.id)
    assert restored.slurm_id == "98765"
    assert restored.status == RUNNING
    pub = restored.public()
    assert pub["wizard_id"] == "train"
    assert pub["wizard_answers"] == {"epochs": 3}


def test_fs_rsync_and_sync_assets(tmp_path, monkeypatch):
    assets_dir = tmp_path / "assets"
    (assets_dir / "stores").mkdir(parents=True)
    (assets_dir / "configs").mkdir(parents=True)
    (assets_dir / "dataset").mkdir(parents=True)
    (assets_dir / "extra_plugins").mkdir(parents=True)
    (assets_dir / "stores" / "v.txt").write_text("hello", encoding="utf-8")
    (assets_dir / "configs" / "a.yaml").write_text("k: 1\n", encoding="utf-8")

    monkeypatch.setenv("MATFORMER_ASSETS", str(assets_dir))
    matformer_assets.reload()
    assert _resolve_asset_category("datasets") == "dataset"
    assert _resolve_asset_category("plugins") == "extra_plugins"
    assert _resolve_asset_category("stores") == "stores"

    fs = FsCommands()
    fake_job = Job("sync_assets", "sync-test", "fs")
    try:
        with patch("matformer.interface.server.jobs.submit_python_job", return_value=fake_job) as mock_submit:
            res = fs.sync_assets(
                remote_host="user@gramsci",
                remote_assets="/mnt/remote/assets",
                categories=["stores", "datasets", "plugins"],
                items=["configs/a.yaml"],
                direction="push",
                dry_run=True,
                as_job=True,
            )
        assert res["as_job"] is True
        assert res["job"] == fake_job.id
        assert res["targets"] == ["stores", "dataset", "extra_plugins", "configs/a.yaml"]
        mock_submit.assert_called_once()
        payload = mock_submit.call_args[0][2]
        assert len(payload["commands"]) == 4
        assert "--relative" in payload["commands"][0]
        assert "--dry-run" in payload["commands"][0]

        with pytest.raises(PermissionError):
            fs.sync_assets(
                remote_host="user@gramsci",
                remote_assets="/mnt/remote/assets",
                items=["../escape"],
                as_job=True,
            )

        # Also test fs.rsync as_job=True and real local execute_rsync_job
        with patch("matformer.interface.server.jobs.submit_python_job", return_value=fake_job) as mock_rs:
            rs_job = fs.rsync(str(assets_dir / "stores" / "v.txt"), "/remote/v.txt", ssh_host="user@gramsci", as_job=True)
        assert rs_job["as_job"] is True
        assert rs_job["job"] == fake_job.id
        mock_rs.assert_called_once()

        dst_dir = tmp_path / "synced_out"
        dst_dir.mkdir()
        local_res = execute_rsync_job({"commands": [["rsync", "-az", "--relative", "--stats", f"{assets_dir}/./stores/v.txt", f"{dst_dir}/"]]})
        assert local_res["commands"] == 1
        assert (dst_dir / "stores" / "v.txt").read_text(encoding="utf-8") == "hello"
    finally:
        monkeypatch.delenv("MATFORMER_ASSETS", raising=False)
        matformer_assets.reload()
