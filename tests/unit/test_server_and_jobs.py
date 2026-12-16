"""CPU unit tests for server RPC, auth/fs jail, MemoryCommands jail, Tailer, SSH/remote CLI, and job queue."""
import asyncio
import importlib
import json
import os
import queue
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from matformer.interface.server import client as remote_cli, ssh as remote_ssh
remote_net = remote_cli
from matformer.interface.server import REPO, core as server_core, jobs
from matformer.interface.commands import fs as server_fs, runs as server_runs
from matformer.interface.server.jobs import CANCELLED, DONE, FAILED, QUEUED, RUNNING, STARTING, Job
from matformer.interface.server.machine import Machine, StandaloneMachine, _write_spec_file
from matformer.interface.server.jobs import Resources, Slots
from matformer.interface.commands import training as train_commands
from matformer.training import launch as train_launch
from matformer.utils import env_variables
from matformer.interface.commands.base import CommandContext
from matformer.logging.run_db import RunDB

machine_mod = importlib.import_module("matformer.interface.server.machine")
BOX = [{"index": one, "name": f"test{one}"} for one in range(4)]


# ── 1. Server RPC auth, concurrent writes & disconnect cleanup ──────────────────────────────────

def test_server_inline_auth_concurrent_writes_and_disconnect_cleanup():
    cleaned = []

    @server_core.rpc("_unit_test.echo")
    def _echo(conn, p):
        time.sleep(0.005)
        conn.push("ping", {"n": p["n"]})
        return {"n": p["n"]}

    @server_core.rpc("_unit_test.reg")
    def _reg(conn, p):
        conn.on_close(lambda: cleaned.append("closed"))
        return {"ok": True}

    async def scenario():
        srv = server_core.Server({"host": "127.0.0.1", "port": 0, "api_key": "s3cr3t", "max_inflight": 4})
        srv.loop = asyncio.get_running_loop()
        srv._tcp = await asyncio.start_server(srv._handle, "127.0.0.1", 0)
        port = srv._tcp.sockets[0].getsockname()[1]
        try:
            r1, w1 = await asyncio.open_connection("127.0.0.1", port)
            w1.write((json.dumps({"auth": "bad"}) + "\n" + json.dumps({"id": 1, "method": "_unit_test.echo", "params": {"n": 0}}) + "\n").encode())
            await w1.drain()
            assert json.loads(await r1.readline()) == {"event": "auth", "data": "rejected"}
            assert "auth required" in json.loads(await r1.readline())["error"]
            w1.close()
            await w1.wait_closed()

            r2, w2 = await asyncio.open_connection("127.0.0.1", port)
            payload = [json.dumps({"auth": "s3cr3t"}), json.dumps({"id": 1000, "method": "_unit_test.reg", "params": {}})]
            payload += [json.dumps({"id": i, "method": "_unit_test.echo", "params": {"n": i}}) for i in range(12)]
            w2.write(("\n".join(payload) + "\n").encode())
            await w2.drain()

            results, auths = {}, []
            while len(results) < 13:
                msg = json.loads(await asyncio.wait_for(r2.readline(), timeout=5.0))
                if msg.get("event") == "auth":
                    auths.append(msg["data"])
                elif "id" in msg:
                    results[msg["id"]] = msg["result"]
            assert auths == ["ok"] and results[1000] == {"ok": True}
            assert {results[i]["n"] for i in range(12)} == set(range(12))

            w2.close()
            await w2.wait_closed()
            for _ in range(40):
                if cleaned:
                    break
                await asyncio.sleep(0.02)
            assert cleaned == ["closed"]
        finally:
            await srv.shutdown()

    try:
        asyncio.run(scenario())
    finally:
        server_core.RPC.pop("_unit_test.echo", None)
        server_core.RPC.pop("_unit_test.reg", None)


# ── 2. FS jail, MemoryCommands jail, Runs jail & Tailer ─────────────────────────────────────────

def test_fs_and_memory_commands_jail(tmp_path, monkeypatch):
    jail, outside = tmp_path / "jail", tmp_path / "outside"
    jail.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    (outside / "memory_probe.json").write_text(json.dumps({"rows_per_rank": 99}), encoding="utf-8")
    (jail / "hello.txt").write_text("hello", encoding="utf-8")
    (jail / "run1").mkdir()
    (jail / "run1" / "memory_probe.json").write_text(json.dumps({"rows_per_rank": 4, "peak_mib": 100}), encoding="utf-8")
    (jail / "escape_link").symlink_to(outside / "secret.txt")
    (jail / "dangling_link").symlink_to(outside / "nonexistent.txt")

    cfg = {"roots": [str(jail), str(REPO)], "run_roots": [str(jail)]}
    monkeypatch.setattr(server_fs, "config", lambda: cfg)
    monkeypatch.setattr("matformer.interface.server.config", lambda: cfg)
    monkeypatch.setattr("matformer.utils.matformer_assets.assets_root", lambda create=False: None)

    assert server_fs.resolve("hello.txt") == (jail / "hello.txt").resolve()
    for bad in ("../outside/secret.txt", "escape_link"):
        with pytest.raises(PermissionError):
            server_fs.resolve(bad)
    with pytest.raises(PermissionError):
        server_fs.resolve("dangling_link", write=True)

    cmds = server_fs.FsCommands()
    for protected in (REPO / "matformer" / "interface" / "server" / "core.py", REPO / "train_model.py", jail / ".git" / "config"):
        with pytest.raises(PermissionError):
            cmds.write(str(protected), "pwned")
    cmds.write("ok.yaml", "a: 1\n")
    assert (jail / "ok.yaml").read_text() == "a: 1\n"

    monkeypatch.setattr(env_variables, "FS_MAX_READ", 4)
    with pytest.raises(ValueError, match="too large"):
        cmds.read("hello.txt")

    # MemoryCommands server_mode jailing
    mem = train_commands.MemoryCommands()
    srv_ctx = CommandContext(server_mode=True)
    with pytest.raises(PermissionError):
        mem.call("reports", {"root": str(outside)}, ctx=srv_ctx)
    with pytest.raises(PermissionError):
        mem.call("report", {"path": str(outside / "memory_probe.json")}, ctx=srv_ctx)
    ok_rep = mem.call("report", {"path": str(jail / "run1"), "json": True}, ctx=srv_ctx)
    assert ok_rep["rows_per_rank"] == 4


def test_runs_jail_n_plus_one_atomic_control_and_tailer(tmp_path, monkeypatch):
    allowed, outside = tmp_path / "runs_root", tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    allowed_db, outside_db = allowed / "runs.db", outside / "evil.db"
    for db, sdir, cnt in ((allowed_db, allowed, 3), (outside_db, outside, 1)):
        with RunDB(db) as store:
            for i in range(cnt):
                rid = store.start_run({"name": f"run_{i}", "version": 1, "project": "proj", "save_dir": str(sdir), "host": "local"})
                store.add_parameters(rid, {"training/total_steps": 100})
                store.add_metrics([(rid, i + 1, 0, "train/loss", 1.0 / (i + 1), time.time())])

    cfg = {"roots": [str(allowed)], "run_roots": [str(allowed)]}
    monkeypatch.setattr(server_fs, "config", lambda: cfg)
    monkeypatch.setattr(server_runs, "config", lambda: cfg)
    monkeypatch.setattr(server_runs.matformer_assets, "assets_root", lambda: None)

    cmds = server_runs.RunsCommands()
    with pytest.raises(PermissionError):
        cmds.list(db=str(outside_db))
    with pytest.raises(PermissionError):
        cmds.plot(metric="train/loss", db=str(allowed_db), path=str(outside))

    opens, real_rundb = [], server_runs.RunDB
    monkeypatch.setattr(server_runs, "RunDB", lambda p: (opens.append(str(p)), real_rundb(p))[1])
    assert len(cmds.list(db=str(allowed_db))) == 3 and len(opens) == 1
    monkeypatch.setattr(server_runs, "RunDB", real_rundb)

    res = cmds.control(run="proj/run_0", cmd="pause", db=str(allowed_db))
    assert res["sent"]["cmd"] == "pause" and (allowed / "logs" / "run_0_v1" / "control.json").is_file()

    close_hooks, live_events = [], []
    monkeypatch.setattr(server_runs, "broadcast", lambda ev, data: live_events.append((ev, data)))
    fake_conn = SimpleNamespace(push=lambda ev, data: None, stop=threading.Event(), on_close=close_hooks.append)
    server_runs.TAILERS.clear()
    cmds.call("watch", {"run": "proj/run_0", "db": str(allowed_db)}, ctx=server_core.command_context(fake_conn))
    tailer = server_runs.TAILERS["proj/run_0"]
    assert isinstance(tailer, server_runs.Tailer) and tailer.is_alive() and not hasattr(tailer, "store")

    with RunDB(allowed_db) as store:
        rid = store.resolve("proj/run_0")["id"]
        store.add_metrics([(rid, 99, 1, "train/loss", 0.123, time.time())])
    deadline = time.monotonic() + 2.0
    while not live_events and time.monotonic() < deadline:
        time.sleep(0.05)
    assert any(ev == "metric" and [99, 0.123] in d["points"] for ev, d in live_events)
    close_hooks[0]()
    tailer.join(timeout=2.0)
    assert not tailer.is_alive() and "proj/run_0" not in server_runs.TAILERS


# ── 3. Remote SSH, byte-offset log streaming & machine cancel race ──────────────────────────────

def test_ssh_tunnel_log_streaming_cancel_race_and_net_queue(tmp_path, monkeypatch):
    # Cancel race during ready.wait()
    machine = StandaloneMachine(slots=Slots([], max_cpu_jobs=2), run_loop=False)
    job = Job("training", "race", "tests", {"x": 1}, entry="", resources=Resources())
    job.runtime, job.log = str(tmp_path / "rt"), str(tmp_path / "race.log")
    job.set(status=STARTING)
    stopped = []
    monkeypatch.setattr(machine, "stop", lambda j: stopped.append(j.id))

    class FakeEvent:
        def wait(self, timeout=None):
            machine.cancel(job)
            return True

    class FakeProc:
        exitcode, pid = -15, 999999
        def start(self): pass
        def join(self): pass

    monkeypatch.setattr(machine_mod, "CONTEXT", SimpleNamespace(Event=FakeEvent, Process=lambda **kw: FakeProc()))
    seen_statuses, orig_set = [], job.set
    monkeypatch.setattr(job, "set", lambda **f: (seen_statuses.append(f["status"]) if "status" in f else None, orig_set(**f))[1])
    machine._execute(job)
    assert RUNNING not in seen_statuses and job.status == CANCELLED and stopped

    # Spec file 0600 permissions
    spec_path = _write_spec_file(str(tmp_path / "job_rt"), {"config": ["a.yaml"]})
    assert stat.S_IMODE(os.stat(spec_path).st_mode) == 0o600
    monkeypatch.setenv("MATFORMER_JOB_SPEC_FILE", spec_path)
    assert train_launch._load_job_spec() == {"config": ["a.yaml"]}

    # SSH Tunnel ready event (fast, no 10s hang)
    class FakeClient:
        def get_transport(self): return SimpleNamespace(open_channel=lambda *a, **kw: None)
        def close(self): pass

    monkeypatch.setattr(remote_ssh, "paramiko", lambda: True)
    monkeypatch.setattr(remote_ssh, "_connect", lambda cfg: FakeClient())
    remote_ssh.TUNNELS.clear()
    t0 = time.monotonic()
    tunnel = remote_ssh.Tunnel({"host": "user@fakehost", "remote_port": 8765}, name="t-fast")
    tunnel.start()
    assert tunnel.ready.wait(2.0) and time.monotonic() - t0 < 0.5
    assert remote_ssh.reachable("127.0.0.1", tunnel.local_port, timeout=0.5)
    tunnel.close()
    tunnel.join(timeout=1.5)
    assert not tunnel.is_alive()

    # >64 KB byte-offset log streaming
    monkeypatch.setitem(jobs.MACHINES, "local", machine)
    monkeypatch.setattr(jobs, "cluster_available", lambda: False)
    jlog = Job("training", "biglog", "tests", {}, entry="", resources=Resources())
    jlog.log = str(tmp_path / "big.log")
    jlog.status = DONE
    machine.jobs[jlog.id] = jlog
    full_text = "".join(f"line-{i:06d} " + ("x" * 90) + "\n" for i in range(1200))
    Path(jlog.log).write_text(full_text, encoding="utf-8")

    captured = []
    monkeypatch.setattr(remote_cli, "request", lambda m, p=None, **kw: (
        {"run": jlog.id} if m == "train.start"
        else jobs.log(p["id"], maximum=64_000, offset=p.get("offset")) if m == "jobs.log"
        else [jlog.public()]
    ))
    monkeypatch.setattr(remote_cli.sys.stdout, "write", lambda s: captured.append(s) or len(s))
    assert remote_cli.submit_training_remote({"config": []}) == 0
    assert full_text in "".join(captured)

    # Folded mdat.start & net.Server bounded queue
    server_core.mount_registered_commands()
    assert "mdat.start" in server_core.RPC
    client = remote_net.Server("t", "127.0.0.1:9", queue.Queue())
    threads = [threading.Thread(target=lambda i=i: [client.call(f"m.{i}.{j}") for j in range(25)]) for i in range(4)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert len(client.queued) == 40


# ── 4. Job resources, Slots & Queue scheduling ──────────────────────────────────────────────────

class _FakeMachine(Machine):
    name = "local"
    def start(self, job): job.set(status=RUNNING)
    def stop(self, job): job.set(status=CANCELLED)


def test_resources_slots_and_queue_scheduling(monkeypatch, tmp_path):
    assert (Resources.from_spec({}, {"options": {"device_count": 2, "num_nodes": 4}}).gpus,
            Resources.from_spec({}, {"options": {"device_count": 2, "num_nodes": 4}}).nodes) == (2, 4)
    assert Resources.from_spec({}, {"gpus": "2,3"}).devices == (2, 3)
    assert Resources.from_spec({}, {"device": "cpu", "device_count": 4}).is_cpu
    assert Resources.from_spec({}, {"force": "yes"}).share

    box = Slots(BOX, max_cpu_jobs=2)
    g4 = box.grant("a", Resources(gpus=4))
    assert g4.devices == (0, 1, 2, 3) and box.grant("b", Resources(gpus=1)) is None
    overlap = box.grant("tiny", Resources(gpus=1, share=True))
    assert overlap is not None and overlap.shared
    box.release("tiny", overlap)
    box.release("a", g4)
    box.grant("big", Resources(gpus=2))
    assert box.grant("flex", Resources(gpus=4, flexible=True)).devices == (2, 3)

    fake = _FakeMachine(slots=Slots(BOX, max_cpu_jobs=2), run_loop=False)
    monkeypatch.setitem(jobs.MACHINES, "local", fake)
    monkeypatch.setattr(jobs, "cluster_available", lambda: False)

    j1 = fake.submit(jobs.Job("training", "big", "tests", {}, entry="", resources=Resources(gpus=4)))
    j2 = fake.submit(jobs.Job("training", "dep", "tests", {}, entry="", resources=Resources(), needs=[j1.id]))
    j3 = fake.submit(jobs.Job("training", "small", "tests", {}, entry="", resources=Resources(gpus=1)))
    fake.dispatch()
    assert j1.status == RUNNING and j2.status == QUEUED and j3.status == QUEUED

    fake.release(j1)
    j1.set(status=DONE)
    fake.dispatch()
    assert j2.status == RUNNING and j3.status == RUNNING

    # Dead dependency fails dependents
    j_bad = fake.submit(jobs.Job("training", "bad", "tests", {}, entry="", resources=Resources()))
    j_wait = fake.submit(jobs.Job("training", "wait", "tests", {}, entry="", resources=Resources(), needs=[j_bad.id]))
    j_bad.set(status=FAILED)
    fake.poll()
    assert j_wait.status == FAILED and "did not finish" in j_wait.error

    # Retry finished job
    ans = jobs.retry(j1.id)
    assert fake.get(ans["run"]).status == QUEUED
    with pytest.raises(RuntimeError):
        jobs.retry(ans["run"])

    # Sweep expands into one job per point
    cfg = tmp_path / "sw.yaml"
    cfg.write_text(f"training:\n  lr: 2e-3 | 1e-4\n  save_dir: '{tmp_path}'\n")
    sw = jobs.submit_training({"config": [str(cfg)], "name": "sw", "project": "p"})
    assert sw["runs"] == 2 and len(sw["jobs"]) == 2

    # RPC surface registered
    server_core.mount_registered_commands()
    for ep in ("train.start", "train.abort", "jobs.list", "jobs.log", "task.enqueue"):
        assert ep in server_core.RPC


def test_real_subprocess_job_lifecycle(tmp_path):
    (tmp_path / "q_entry.py").write_text(
        "import os, sys, time\n"
        "def execute(spec):\n"
        "    print('hello', spec.get('name'), 'vis=' + str(os.environ.get('CUDA_VISIBLE_DEVICES')), flush=True)\n"
        "    time.sleep(spec.get('sleep', 0))\n"
        "    if spec.get('fail'): sys.exit(3)\n"
    )
    driver = tmp_path / "drive.py"
    driver.write_text(
        "import time\n"
        "from matformer.interface.server import jobs\n"
        "from matformer.interface.server.machine import StandaloneMachine\n"
        "from matformer.interface.server.jobs import Resources, Slots\n"
        "BOX = [{'index': i, 'name': f't{i}'} for i in range(2)]\n"
        "def settle(j, w=('done','failed','cancelled'), s=30):\n"
        "    d = time.time() + s\n"
        "    while time.time() < d and j.status not in w: time.sleep(0.05)\n"
        "def main():\n"
        "    box = StandaloneMachine(slots=Slots(BOX, max_cpu_jobs=1))\n"
        "    jobs.MACHINES['local'] = box\n"
        "    q = jobs.enqueue('test', 'q', 't', {'name': 'q'}, entry='q_entry:execute', resources=Resources(gpus=1))\n"
        "    settle(q)\n"
        "    assert q.status == 'done' and 'vis=0' in q.tail() and box.slots.free_gpus == [0, 1]\n"
        "    b = jobs.enqueue('test', 'b', 't', {'fail': True}, entry='q_entry:execute', resources=Resources())\n"
        "    settle(b)\n"
        "    assert b.status == 'failed' and b.exit_code == 3\n"
        "    s = jobs.enqueue('test', 's', 't', {'sleep': 60}, entry='q_entry:execute', resources=Resources())\n"
        "    settle(s, ('running',))\n"
        "    jobs.cancel(s.id)\n"
        "    settle(s)\n"
        "    assert s.status == 'cancelled'\n"
        "    print('SUBPROCESS_OK')\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    env = {**os.environ, "MATFORMER_SERVER": "0", "PYTHONPATH": os.pathsep.join([str(REPO), str(tmp_path)])}
    done = subprocess.run([sys.executable, str(driver)], capture_output=True, text=True, timeout=60, cwd=str(REPO), env=env)
    assert done.returncode == 0 and "SUBPROCESS_OK" in done.stdout, done.stdout + done.stderr


# ── 5. CLI Presentation (Table / views), Vector Jail & Slurm Control Alignment ───────────────────

def test_cli_presentation_views_and_table_payload():
    from matformer.interface.commands.jobs import JobsCommands
    from matformer.interface.commands.runs import RunsCommands
    from matformer.interface.commands.base import format_result, present_result
    from matformer.utils.presentations.table import Table

    # Table wire payload round-trip
    tbl = Table(["id", "score"], [{"id": "a", "score": 0.91234}])
    payload = tbl.asdict()
    assert Table.is_payload(payload)
    rebuilt = present_result(payload)
    assert isinstance(rebuilt, Table) and rebuilt.columns == ["id", "score"] and len(rebuilt) == 1
    assert "0.9123" in format_result(payload)

    # Declarative views on JobsCommands.list & RunsCommands.query (keeps wire return unchanged)
    rows = [{"id": "j1", "kind": "training", "status": "running", "name": "demo", "project": "p", "machine": "local", "extra_blob": {"huge": 1}}]
    rendered = present_result(rows, cmd_cls=JobsCommands, method_name="list")
    assert isinstance(rendered, Table)
    assert {"id", "kind", "status", "name", "project", "started", "ended", "failure_reason", "machine"}.issubset(rendered.columns)
    assert "extra_blob" not in rendered.text() and "demo" in rendered.text()
    assert '"extra_blob"' in format_result(rows, cmd_cls=JobsCommands, method_name="list", raw_json=True)
    assert present_result([], cmd_cls=JobsCommands, method_name="list").text() == "no jobs"

    qrows = [{"id": "r1", "project": "p", "run": "r", "status": "done", "steps": 10, "total_steps": 10, "loss": 1.23, "dir": "/tmp"}]
    qrendered = present_result(qrows, cmd_cls=RunsCommands, method_name="query")
    assert isinstance(qrendered, Table) and "loss" in qrendered.columns and "dir" not in qrendered.columns

    # Flat scalar dict -> kv Table; scalar list -> newline text; remote.cli uses views unless --json
    assert isinstance(present_result({"a": 1, "b": "ok"}), Table)
    assert format_result(["proj_a", "proj_b"]) == "proj_a\nproj_b"
    assert "JOB" not in remote_cli.format_rpc_result(rows, method="jobs.list", raw_json=True)
    assert "STATUS" in remote_cli.format_rpc_result(rows, method="jobs.list", raw_json=False)


def test_vectors_and_store_server_jail(monkeypatch, tmp_path):
    from matformer.interface.commands.vectors import StoreCommands, VectorCommands

    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setattr(server_fs, "config", lambda: {"roots": [str(allowed)]})
    ctx = CommandContext(server_mode=True)

    with pytest.raises(PermissionError):
        VectorCommands().call("import_", {"path": "/etc/hosts"}, ctx=ctx)
    with pytest.raises(PermissionError):
        StoreCommands().call("inspect", {"filename": "/etc/hosts"}, ctx=ctx)


def test_slurm_control_alignment(monkeypatch, tmp_path):
    from matformer.training.control import CONTROL_FILE
    from matformer.utils import slurm

    job_folder = tmp_path / "job-1"
    job_folder.mkdir()
    monkeypatch.setattr(slurm, "resolve", lambda _j: {"matformer_id": "job-1", "slurm_id": "123"})
    monkeypatch.setattr(slurm, "job_dir", lambda _m: job_folder)
    res = slurm.command("job-1", "save")
    assert (job_folder / CONTROL_FILE).is_file()
    assert res["control"].endswith(CONTROL_FILE)
    assert "control.json" in slurm.TRAIN_BODY
    assert "control.channel" not in (REPO / "matformer" / "utils" / "slurm.py").read_text(encoding="utf-8")


def test_local_server_job_record_roundtrip_and_wait_until():
    from matformer.interface.server.client import LocalServer

    srv = LocalServer()
    names = {item["name"] for item in srv.result("rpc.list")}
    assert "rpc.list" in names and "slurm.fields" in names
    seen = []
    srv.call("__missing_rpc__", {}, cb=seen.append)
    assert seen and seen[0][0] == "error"

    job = Job("training", "exp", "proj", spec={"a": 1}, resources=Resources(gpus=2, devices=(0, 1), share=True),
              needs=("j0",), machine="cluster", folder="ablation")
    job.slurm_id, job.started_at, job.failure_reason = "42", "2026-01-01T00:00:00", "OOM"
    rt = Job.from_record(job.to_record())
    assert (rt.id, rt.slurm_id, rt.folder, rt.failure_reason, rt.resources) == (
        job.id, "42", "ablation", "OOM", job.resources
    )

    counter = {"n": 0}
    def _pred():
        counter["n"] += 1
        return "ready" if counter["n"] >= 2 else None
    assert remote_ssh.wait_until(_pred, 1.0, interval=0.01) == "ready"
    assert remote_ssh.wait_until(lambda: None, 0.03, interval=0.01) is None
    ev = threading.Event()
    ev.set()
    with pytest.raises(InterruptedError):
        remote_ssh.wait_until(lambda: None, 1.0, interval=0.01, cancel=ev)
