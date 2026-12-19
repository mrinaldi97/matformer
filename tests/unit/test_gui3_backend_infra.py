"""CPU-only unit tests for gui3 backend & server infrastructure."""
import asyncio
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from matformer.matformer_registry import registry
from matformer.interface.commands.plugins import ParamCommands, PluginCommands
from matformer.plugins.plugin_manager import PluginManager
from matformer.plugins.socket_mixin import SocketMixin
from matformer.interface.server import client as remote_net, ssh as remote_ssh
from matformer.interface.server import REPO, core as server_core, jobs
from matformer.interface.commands.jobs import JobsCommands
from matformer.interface.server.jobs import DONE, FAILED, INTERRUPTED, QUEUED, RUNNING, Job, parse_failure_reason
from matformer.interface.server.machine import StandaloneMachine
from matformer.interface.server.jobs import Resources, Slots
from matformer.interface.commands.sysinfo import RegCommands, SysCommands
from matformer.tasks.task import MatformerTask, TaskConfig
from matformer.training.matformer_trainer import MatformerTrainer
from matformer.training.utils import num_classes_targets
from matformer.utils import env_variables
from matformer.utils.presentations.progress import MatformerProgress, natural_sort_key, progress
from matformer.utils.tensor_stats import compute_tensor_stats, safe_quantile
from matformer.utils.presentations.viz_objects import Graph, Plot, Plot3D


# ── 1. viz_objects (Plot, Plot3D, Graph) & server wire encoding ─────────────────────────────────

def test_viz_objects_roundtrip_and_server_encode():
    p = Plot(kind="scatter", title="PCA", x_label="PC1", y_label="PC2")
    p.add_series("cat", [0.1, 0.2], [1.0, 2.0], ids=["a", "b"], labels=["L1", "L2"], texts=["hi", "yo"])
    p.add_overlay("live", [0.15], [1.5], texts=["probe"])
    raw = json.loads(json.dumps(p, default=server_core._encode))
    assert Plot.is_payload(raw) and not Plot3D.is_payload(raw)
    p2 = Plot.from_dict(raw)
    assert p2.title == "PCA" and len(p2.series) == 1 and len(p2.overlays) == 1
    assert "PC1" in p2.to_json() and "overlay,live" in p2.to_csv()
    assert "points=2" in p2.text() and "overlays=1" in p2.text()

    p3 = Plot3D(title="3D", x_label="x", y_label="y", z_label="z", elevation=30.0, azimuth=45.0)
    p3.add_series("pts", [1.0], [2.0], z=[3.0])
    raw3 = json.loads(json.dumps(p3, default=server_core._encode))
    assert Plot.is_payload(raw3) and Plot3D.is_payload(raw3)
    p3_back = Plot.from_dict(raw3)
    assert isinstance(p3_back, Plot3D) and p3_back.z_label == "z" and p3_back.series[0].z == [3.0]
    assert ",z," in p3_back.to_csv()

    g = Graph(title="model", directed=True)
    g.add_node("embed", "Embedding")
    g.add_node("l0", "Layer 0")
    g.add_edge("embed", "l0", "residual")
    rawg = json.loads(json.dumps(g, default=server_core._encode))
    assert Graph.is_payload(rawg)
    g2 = Graph.from_dict(rawg)
    assert len(g2.nodes) == 2 and len(g2.edges) == 1
    dot = g2.to_dot()
    assert "digraph" in dot and '"embed" -> "l0"' in dot
    assert "2 nodes, 1 edges" in g2.text()


# ── 2. MatformerProgress & natural_sort_key ─────────────────────────────────────────────────────

def test_progress_and_natural_sort(tmp_path):
    names = ["layers.10.mlp", "layers.2.mlp", "layers.1.mlp", "layers.0.attn", "layers.11.mlp"]
    assert sorted(names, key=natural_sort_key) == [
        "layers.0.attn", "layers.1.mlp", "layers.2.mlp", "layers.10.mlp", "layers.11.mlp",
    ]

    status_file = tmp_path / "status.json"
    snaps = []
    out = list(progress(range(5), desc="collect", unit="doc", disable=True,
                        min_interval=0.05, status_file=str(status_file), report_fn=snaps.append))
    assert out == [0, 1, 2, 3, 4]
    assert status_file.is_file()
    final = json.loads(status_file.read_text(encoding="utf-8"))
    assert final["state"] == "done" and final["progress"] == 5 and final["progress_total"] == 5
    assert final["progress_pct"] == 100.0 and final["progress_desc"] == "collect"
    assert len(snaps) >= 2

    with MatformerProgress(total=10, desc="manual", disable=True, status_file=str(status_file)) as bar:
        bar.update(4)
        bar.set_description("half")
        bar.set_postfix(loss=0.25)
    after = json.loads(status_file.read_text(encoding="utf-8"))
    assert after["progress"] == 4 and after["progress_total"] == 10 and after["progress_pct"] == 40.0
    assert after["progress_desc"] == "half" and after["progress_postfix"]["loss"] == 0.25


def test_task_run_reports_progress_heartbeat(tmp_path, monkeypatch):
    status_file = tmp_path / "task_status.json"
    monkeypatch.setenv("MATFORMER_STATUS", str(status_file))

    class DummyTask(MatformerTask):
        def process_batch(self, batch):
            return batch, {"v": batch}

    t = DummyTask.__new__(DummyTask)
    t.config = TaskConfig(name="dummy_eval")
    t.model = None
    t.logger = None
    t.trainer = None
    t.execution = None
    t.sweep = None
    t.is_training = False
    t._began = False
    t.dataloader = [1, 2, 3, 4]
    t.save_batch = lambda b, r: None
    t.run()
    hb = json.loads(status_file.read_text(encoding="utf-8"))
    assert hb["progress"] == 4 and hb["progress_total"] == 4 and hb["progress_desc"] == "dummy_eval"


# ── 3. safe_quantile on huge & strided tensors ──────────────────────────────────────────────────

def test_safe_quantile_and_tensor_stats():
    x = torch.arange(100, dtype=torch.float32)
    q50 = safe_quantile(x, 0.5)
    assert abs(float(q50) - 49.5) < 1e-4

    # Non-contiguous strided view & bfloat16/int64
    mat = torch.arange(2000, dtype=torch.int64).reshape(40, 50).t()
    assert not mat.is_contiguous()
    qs = safe_quantile(mat, [0.0, 0.5, 1.0], max_samples=200)
    assert qs.shape == (3,) and float(qs[0]) == 0.0 and 800.0 <= float(qs[1]) <= 1200.0

    # Zero-copy expanded huge view (> 16M elements, PyTorch's hard quantile limit)
    base = torch.linspace(0.0, 10.0, 20_000, dtype=torch.float32)
    huge = base.unsqueeze(0).expand(1000, 20_000)  # 20_000_000 elements, ~80 KB RAM
    assert huge.numel() == 20_000_000
    huge_q = safe_quantile(huge, (0.01, 0.5, 0.99), max_samples=50_000)
    assert torch.isfinite(huge_q).all() and 4.0 <= float(huge_q[1]) <= 6.0

    with pytest.raises(ValueError, match="empty"):
        safe_quantile(torch.empty(0), 0.5)

    stats = compute_tensor_stats(base.reshape(100, 200), spectral=False)
    assert stats is not None and 4.5 <= stats["quantile_50pct"] <= 5.5


# ── 4. Plugin-only trainer checkpoint setup (no configs.model) ──────────────────────────────────

def test_plugin_only_trainer_setup_checkpoint_without_model_config(tmp_path, monkeypatch):
    class FakeHolder:
        def __init__(self, path, what_to_reset=None):
            self.path = path

    monkeypatch.setattr(registry, "create", lambda cat, var, **kw: FakeHolder(kw["path"]))

    # Configs object intentionally has NO `model` attribute (plugin-only training with checkpoint)
    ckpt_file = tmp_path / "base.ckpt"
    ckpt_file.write_bytes(b"fake")
    plugin_cfg = SimpleNamespace(num_classes=3)
    training_cfg = SimpleNamespace(
        save_dir=str(tmp_path),
        checkpoint_name="sae_run",
        version=1,
        checkpoint=str(ckpt_file),
        start_from_scratch=False,
        start_from_step=None,
        what_to_reset=None,
    )
    configs = SimpleNamespace(
        training=training_cfg,
        plugin={"sae": plugin_cfg},
    )
    assert not hasattr(configs, "model")

    trainer = MatformerTrainer.__new__(MatformerTrainer)
    trainer.configs = configs
    trainer.fabric = SimpleNamespace(print=lambda *a, **k: None)
    trainer._setup_checkpoint()
    assert isinstance(trainer.checkpoint_holder, FakeHolder)
    assert num_classes_targets() == [plugin_cfg]

    # Also test without checkpoint (from scratch, still no model attribute) -> holder is None, no crash
    training_cfg.checkpoint = None
    training_cfg.start_from_scratch = True
    trainer._setup_checkpoint()
    assert trainer.checkpoint_holder is None


# ── 5. Natural socket & parameter sorting ───────────────────────────────────────────────────────

def test_natural_socket_and_param_sorting(monkeypatch):
    class TinyLayer(nn.Module, SocketMixin):
        def __init__(self):
            super().__init__()
            self.sockets = {}
            self.add_socket("layer_output")
            self.weight = nn.Parameter(torch.ones(2, 2))

    class TinyModel(nn.Module, PluginManager):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([TinyLayer() for _ in range(12)])
            self.model = self
            self.config = SimpleNamespace(num_hidden_layers=12)
            self.cache = None
            self.configs = SimpleNamespace()
            self.plugins = {}
            self.index_sockets()

        def _store(self):
            return {}

        def edit(self, *a, **k):
            pass

        def delta(self, name):
            return 0.0

    m = TinyModel()
    # index_sockets preserves natural order: layers.2 before layers.10
    addrs = list(m.sockets.keys())
    assert addrs.index("layers.2.layer_output") < addrs.index("layers.10.layer_output")

    # SocketMixin.inspect_sockets natural order
    holder = TinyLayer()
    for i in (10, 2, 1):
        holder.add_socket(f"s{i}")
    inspected = holder.inspect_sockets().splitlines()
    assert [line.split()[0] for line in inspected if line.startswith("s")] == ["s1", "s2", "s10"]

    # PluginCommands.sockets, PluginCommands.list, ParamCommands.list
    m.plugins["layers.10.layer_output_p"] = SimpleNamespace(
        id="layers.10.layer_output_p", kind="probe", name="p",
        socket=m.sockets["layers.10.layer_output"],
    )
    m.plugins["layers.2.layer_output_p"] = SimpleNamespace(
        id="layers.2.layer_output_p", kind="probe", name="p",
        socket=m.sockets["layers.2.layer_output"],
    )
    monkeypatch.setattr("matformer.interface.commands.plugins._model", lambda: m)
    monkeypatch.setattr("matformer.interface.commands.plugins._editor", lambda: m)
    monkeypatch.setattr("matformer.interface.commands.plugins._named", lambda mdl: list(mdl.named_parameters()))

    pcmds = PluginCommands()
    sock_addrs = [r["address"] for r in pcmds.sockets()["sockets"]]
    assert sock_addrs.index("layers.2.layer_output") < sock_addrs.index("layers.10.layer_output")

    plug_ids = [r["id"] for r in pcmds.list()["plugins"]]
    assert plug_ids == ["layers.2.layer_output_p", "layers.10.layer_output_p"]

    param_names = [r["name"] for r in ParamCommands().list()["parameters"]]
    assert param_names.index("layers.2.weight") < param_names.index("layers.10.weight")


# ── 6. Jobs: dates, failure reason, progress, persistence, archive/remove, python job ───────────

def test_jobs_persistence_dates_failure_archive_remove_and_progress(tmp_path, monkeypatch):
    hist = tmp_path / "jobs_history.json"
    box = StandaloneMachine(slots=Slots([], max_cpu_jobs=2), run_loop=False, history_path=hist)
    monkeypatch.setitem(jobs.MACHINES, "local", box)
    monkeypatch.setattr(jobs, "cluster_available", lambda: False)

    # 1. Failed job parses traceback log (including [rank0]: & ANSI) + records started/ended dates
    j_fail = box.submit(Job("training", "sae_fail", "proj", {}, entry="", resources=Resources()))
    j_fail.log = str(tmp_path / "sae_fail.log")
    j_fail.runtime = str(tmp_path / "rt_fail")
    Path(j_fail.log).write_text(
        "[rank0]: Traceback (most recent call last):\n"
        "[rank0]:   File 'trainer.py', line 85, in _setup_checkpoint\n"
        "\x1b[31m[rank0]: AttributeError: 'MatformerConfigs' object has no attribute 'model'\x1b[0m\n",
        encoding="utf-8",
    )
    j_fail.set(status=RUNNING)
    j_fail.finish(exit_code=1)
    pub = j_fail.public()
    assert pub["started_at"] and pub["ended_at"]
    assert " " in pub["started"] and " " in pub["ended"]
    assert pub["failure_reason"] == "AttributeError: 'MatformerConfigs' object has no attribute 'model'"
    assert parse_failure_reason(j_fail.log) == pub["failure_reason"]

    # 2. Progress from MatformerProgress heartbeat status.json
    j_run = box.submit(Job("vectorize", "vec_run", "interp", {}, entry="", resources=Resources()))
    j_run.runtime = str(tmp_path / "rt_run")
    Path(j_run.runtime).mkdir(parents=True, exist_ok=True)
    with MatformerProgress(total=20, desc="vectorizing", disable=True,
                           status_file=str(Path(j_run.runtime) / "status.json")) as bar:
        bar.update(10)
    j_run.set(status=RUNNING)
    pub_run = j_run.public()
    assert pub_run["progress"] == "50% (10/20)"
    assert pub_run["progress_pct"] == 50.0 and pub_run["progress_desc"] == "vectorizing"

    # 3. Archive + folders + folder filter
    cmds = JobsCommands()
    cmds.archive(j_fail.id, folder="ablation_1")
    assert len(cmds.list(folder="ablation_1")) == 1
    assert len(cmds.list(folder="default")) == 1
    folder_map = {f["folder"]: f["count"] for f in cmds.folders()}
    assert folder_map == {"default": 1, "ablation_1": 1}

    # 4. Cannot remove live job; can remove finished job
    with pytest.raises(RuntimeError, match="cannot remove active"):
        cmds.remove(j_run.id)

    # 5. Persistence & reload across simulated server restart (dead PID -> interrupted)
    j_run.pid = 999_999_999  # non-existent PID
    box._persist()
    assert hist.is_file()

    box2 = StandaloneMachine(slots=Slots([], max_cpu_jobs=2), run_loop=False, history_path=hist)
    assert box2.knows(j_fail.id) and box2.knows(j_run.id)
    reloaded_fail = box2.get(j_fail.id)
    assert reloaded_fail.status == FAILED and reloaded_fail.folder == "ablation_1"
    assert "AttributeError" in reloaded_fail.failure_reason
    reloaded_run = box2.get(j_run.id)
    assert reloaded_run.status == INTERRUPTED and reloaded_run.ended_at is not None
    assert "interrupted" in reloaded_run.failure_reason

    # Now interrupted job is finished -> removable, and removal persists
    monkeypatch.setitem(jobs.MACHINES, "local", box2)
    res = cmds.remove(j_run.id)
    assert res["removed"] == j_run.id and not box2.knows(j_run.id)
    box3 = StandaloneMachine(slots=Slots([], max_cpu_jobs=2), run_loop=False, history_path=hist)
    assert not box3.knows(j_run.id) and box3.knows(j_fail.id)


def test_submit_python_job_subprocess_with_progress(tmp_path):
    (tmp_path / "py_job_mod.py").write_text(
        "import os\n"
        "from matformer.utils.presentations.progress import progress\n"
        "def run_vec(payload):\n"
        "    assert os.environ.get('MATFORMER_JOB_SPEC_FILE')\n"
        "    for _ in progress(range(payload['n']), desc='vec', disable=True):\n"
        "        pass\n"
        "    print('VEC_DONE', payload['tag'], flush=True)\n",
        encoding="utf-8",
    )
    driver = tmp_path / "drive_pyjob.py"
    driver.write_text(
        "import time\n"
        "from pathlib import Path\n"
        "from matformer.interface.server import jobs\n"
        "from matformer.interface.server.machine import StandaloneMachine\n"
        "from matformer.interface.server.jobs import Slots\n"
        "def main():\n"
        f"    box = StandaloneMachine(slots=Slots([], max_cpu_jobs=2), history_path=Path({str(tmp_path / 'h.json')!r}))\n"
        "    jobs.MACHINES['local'] = box\n"
        "    j = jobs.submit_python_job('myvec', 'py_job_mod:run_vec', {'n': 6, 'tag': 'ok'},\n"
        "                               gpus=0, kind='vectorize', folder='interp')\n"
        "    deadline = time.time() + 30\n"
        "    while time.time() < deadline and not j.finished:\n"
        "        time.sleep(0.05)\n"
        "    pub = j.public()\n"
        "    assert j.status == 'done' and pub['folder'] == 'interp' and pub['progress_total'] == 6\n"
        "    assert 'VEC_DONE ok' in j.tail()\n"
        "    print('PYJOB_OK')\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    env = {**os.environ, "MATFORMER_SERVER": "0", "PYTHONPATH": os.pathsep.join([str(REPO), str(tmp_path)])}
    done = subprocess.run([sys.executable, str(driver)], capture_output=True, text=True, timeout=60, cwd=str(REPO), env=env)
    assert done.returncode == 0 and "PYJOB_OK" in done.stdout, done.stdout + done.stderr


# ── 7. reg.ini_* RPCs & sys.stop / sys.restart ──────────────────────────────────────────────────

def test_registry_ini_rpcs(tmp_path, monkeypatch):
    tmp_ini = tmp_path / "registry.ini"
    orig_overrides = dict(registry.ini_overrides)
    monkeypatch.setattr(registry, "ini_path", tmp_ini)
    monkeypatch.setattr(registry, "ini_overrides", {})

    try:
        rcmds = RegCommands()
        initial = rcmds.ini_get()
        assert initial["path"] == str(tmp_ini) and initial["entries"] == []
        assert "attention" in initial["options"] and "normal" in initial["options"]["attention"]
        valid_impl = initial["options"]["attention"]["normal"][0]

        res = rcmds.ini_set("attention", "normal", valid_impl)
        assert res["implementation"] == valid_impl and tmp_ini.is_file()
        assert registry.ini_preferred("attention", "normal") == valid_impl

        got = rcmds.ini_get()
        assert got["sections"]["attention"]["normal"] == valid_impl
        assert got["entries"] == [{"category": "attention", "variant": "normal", "implementation": valid_impl}]

        with pytest.raises(ValueError, match="unknown implementation"):
            rcmds.ini_set("attention", "normal", "__not_an_impl__")

        # "auto" clears override
        clr = rcmds.ini_set("attention", "normal", "auto")
        assert clr["implementation"] is None and registry.ini_preferred("attention", "normal") is None

        # Set again and delete via ini_delete
        rcmds.ini_set("attention", "normal", valid_impl)
        deleted = rcmds.ini_delete("attention", "normal")
        assert deleted["removed"] is True and registry.ini_preferred("attention", "normal") is None
        assert rcmds.ini_delete("attention", "normal")["removed"] is False
    finally:
        registry.ini_overrides = orig_overrides


def test_sys_stop_and_restart_lifecycle(monkeypatch):
    import matformer.interface.server as srv_pkg

    restarted = []
    monkeypatch.setattr(srv_pkg, "_exec_restart", lambda: restarted.append(True))

    async def run_and_trigger(action: str):
        cfg = {"host": "127.0.0.1", "port": 0, "name": "test-life", "api_key": "", "roots": [str(REPO)]}
        task = asyncio.create_task(srv_pkg._amain(cfg))
        for _ in range(50):
            if server_core.SERVER[0] is not None and server_core.SERVER[0]._stop_event is not None:
                break
            await asyncio.sleep(0.02)
        sysc = SysCommands()
        ans = sysc.stop() if action == "stop" else sysc.restart()
        await asyncio.wait_for(task, timeout=3.0)
        return ans

    prev_srv = server_core.SERVER[0]
    try:
        server_core.SERVER[0] = None
        stop_ans = asyncio.run(run_and_trigger("stop"))
        assert stop_ans["stopping"] is True and restarted == []

        server_core.SERVER[0] = None
        restart_ans = asyncio.run(run_and_trigger("restart"))
        assert restart_ans["restarting"] is True and restarted == [True]
    finally:
        server_core.SERVER[0] = prev_srv


# ── 8. SSH Debian venv fallback & tunnel port consistency ───────────────────────────────────────

def test_ssh_debian_venv_fallback_script_generation():
    script = remote_ssh.remote_venv_script("/opt/mf/.venv", install_dir="/opt/mf")
    assert "python3 -m venv" in script
    assert "uv venv" in script
    assert "--without-pip" in script
    assert "https://bootstrap.pypa.io/get-pip.py" in script
    assert "curl" in script and "wget" in script
    assert "python3-venv" in script
    assert "pip install -e" in script

    expr_script = remote_ssh.remote_venv_script('"$TARGET/.venv"', install_dir='"$TARGET"', shell_expr=True)
    assert 'VENV="$TARGET/.venv"' in expr_script and 'TARGET="$TARGET"' in expr_script


def test_ssh_tunnel_port_consistency_and_net_sync(monkeypatch):
    class FakeClient:
        def get_transport(self):
            return SimpleNamespace(open_channel=lambda *a, **kw: None)
        def close(self):
            pass

    monkeypatch.setattr(remote_ssh, "paramiko", lambda: True)
    monkeypatch.setattr(remote_ssh, "_connect", lambda cfg: FakeClient())
    monkeypatch.setattr(remote_ssh, "is_matformer", lambda host, port, timeout=2.0: False)
    monkeypatch.setattr(remote_ssh, "start_remote", lambda cfg, name="remote": 9123)
    remote_ssh.TUNNELS.clear()

    cfg = {"host": "user@fakebox", "remote_port": 8765, "start": False, "force_tunnel": True}
    try:
        # Concurrent ensure() calls must return the EXACT same bound local port
        results = []
        barrier = threading.Barrier(4)
        def worker():
            barrier.wait()
            results.append(remote_ssh.ensure(cfg, name="same-box"))
        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        assert len(results) == 4
        assert len(set(results)) == 1
        host, bound_port = results[0]
        assert host == "127.0.0.1" and bound_port > 0
        assert remote_ssh.active_tunnel("same-box") == ("127.0.0.1", bound_port)

        # net.Server created with a stale port auto-syncs to active_tunnel(name)
        client = remote_net.Server("same-box", "127.0.0.1:9999", queue.Queue())
        synced = client._sync_endpoint()
        assert synced == ("127.0.0.1", bound_port)
        assert client.port == bound_port and client.url == f"127.0.0.1:{bound_port}"
    finally:
        remote_ssh.close_tunnel("same-box")
        assert remote_ssh.active_tunnel("same-box") is None


def test_env_variables_new_constants():
    assert isinstance(env_variables.PROGRESS_UPDATE_INTERVAL, float) and env_variables.PROGRESS_UPDATE_INTERVAL > 0
    assert isinstance(env_variables.JOBS_HISTORY_MAX, int) and env_variables.JOBS_HISTORY_MAX > 0
