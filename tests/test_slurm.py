"""SLURM integration test suite (unit, destructive edge cases, bash signal traps, and live read-only checks).

Notes for cluster execution:
- Unit & simulated-cluster tests run everywhere without SLURM and submit zero cluster jobs.
- Live read-only tests run automatically when SLURM (`scontrol`) is installed and submit zero jobs.
- Some optional cluster features (`sacct` accounting, `sprio` multifactor priority, `scontrol requeue`,
  `--json` serializer plugins, or partition exclusivity) depend on site configuration and are checked
  gracefully when absent.
- Live job submission tests are strictly opt-in (`MATFORMER_SLURM_LIVE_TESTS=1`) so running pytest
  never spends compute allocation unexpectedly.
"""
from __future__ import annotations

import json
import os
import platform
import signal
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from matformer.interface.server import fleet
from matformer.interface.server.jobs import QUEUED, RUNNING, Job, Resources
from matformer.interface.server.machine import SlurmCluster
from matformer.training.control import CONTROL_FILE, SAVED_FILE, STATUS_FILE
from matformer.utils import preferences, slurm


# ── Helpers & fixtures ──────────────────────────────────────────────────────────────────────────

def _make_fake_venv(root: Path, name: str, *, arch_code: int = 62, torch_ver: str = "2.9.0", flash_ver: str = "2.8.0") -> Path:
    vdir = root / name
    site = vdir / "lib" / "python3.12" / "site-packages"
    (vdir / "bin").mkdir(parents=True, exist_ok=True)
    site.mkdir(parents=True, exist_ok=True)
    (vdir / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    # Minimal 20-byte ELF header with e_machine at bytes 18..19 (little-endian).
    elf = bytearray(20)
    elf[0:4] = b"\x7fELF"
    elf[18] = arch_code & 0xFF
    elf[19] = (arch_code >> 8) & 0xFF
    (vdir / "bin" / "python3").write_bytes(bytes(elf))
    (vdir / "bin" / "python").symlink_to("python3")
    if torch_ver:
        (site / "torch" / "lib").mkdir(parents=True, exist_ok=True)
        (site / "torch" / "lib" / "libtorch.so").write_bytes(bytes(elf))
        md = site / f"torch-{torch_ver}.dist-info"
        md.mkdir(parents=True, exist_ok=True)
        (md / "METADATA").write_text(f"Name: torch\nVersion: {torch_ver}\n", encoding="utf-8")
    if flash_ver:
        md = site / f"flash_attn-{flash_ver}.dist-info"
        md.mkdir(parents=True, exist_ok=True)
        (md / "METADATA").write_text(f"Name: flash-attn\nVersion: {flash_ver}\n", encoding="utf-8")
    return vdir


def _sample_nodes() -> list[dict]:
    return [
        {"node": "node-a01", "state": "idle", "flags": "IDLE", "down": False, "reserved": False, "usable": True,
         "arch": "aarch64", "os": "Linux 6.8", "partitions": ["gpu_arm", "gpu_arm_resv"],
         "gpu_model": "a100", "gpus": 2, "gpus_used": 0, "gpus_free": 2,
         "cpus": 80, "cpus_alloc": 0, "cpus_free": 80, "memory": 512000, "free_memory": 480000,
         "load": 0.1, "features": "", "reason": "", "reservation": ""},
        {"node": "node-a02", "state": "idle", "flags": "IDLE", "down": False, "reserved": False, "usable": True,
         "arch": "aarch64", "os": "Linux 6.8", "partitions": ["gpu_arm", "gpu_arm_resv"],
         "gpu_model": "a100", "gpus": 2, "gpus_used": 0, "gpus_free": 2,
         "cpus": 80, "cpus_alloc": 0, "cpus_free": 80, "memory": 512000, "free_memory": 480000,
         "load": 0.1, "features": "", "reason": "", "reservation": ""},
        {"node": "node-v01", "state": "idle", "flags": "IDLE+RESERVED", "down": False, "reserved": True, "usable": False,
         "arch": "x86_64", "os": "Linux 6.8", "partitions": ["gpu_v100"],
         "gpu_model": "v100", "gpus": 2, "gpus_used": 0, "gpus_free": 2,
         "cpus": 40, "cpus_alloc": 0, "cpus_free": 40, "memory": 256000, "free_memory": 200000,
         "load": 0.0, "features": "", "reason": "", "reservation": "maint"},
        {"node": "node-x01", "state": "idle", "flags": "IDLE", "down": False, "reserved": False, "usable": True,
         "arch": "x86_64", "os": "Linux 6.8", "partitions": ["gpu_x86"],
         "gpu_model": "h100", "gpus": 4, "gpus_used": 0, "gpus_free": 4,
         "cpus": 64, "cpus_alloc": 0, "cpus_free": 64, "memory": 512000, "free_memory": 500000,
         "load": 0.0, "features": "", "reason": "", "reservation": ""},
        {"node": "node-c01", "state": "idle", "flags": "IDLE", "down": False, "reserved": False, "usable": True,
         "arch": "x86_64", "os": "Linux 6.8", "partitions": ["cpu_std"],
         "gpu_model": "", "gpus": 0, "gpus_used": 0, "gpus_free": 0,
         "cpus": 36, "cpus_alloc": 0, "cpus_free": 36, "memory": 128000, "free_memory": 120000,
         "load": 0.0, "features": "", "reason": "", "reservation": ""},
    ]


def _sample_partitions(nodes_list: list[dict] | None = None) -> list[dict]:
    inv = nodes_list if nodes_list is not None else _sample_nodes()
    raw = [
        {"PartitionName": "gpu_arm", "Default": "NO", "State": "UP", "MaxTime": "04:00:00",
         "MaxNodes": "4", "Exclusive": "NODE", "Hidden": "NO", "ReqResv": "NO", "Nodes": "node-a[01-02]"},
        {"PartitionName": "gpu_arm_resv", "Default": "NO", "State": "UP", "MaxTime": "UNLIMITED",
         "MaxNodes": "UNLIMITED", "Exclusive": "NODE", "Hidden": "NO", "ReqResv": "YES", "Nodes": "node-a[01-02]"},
        {"PartitionName": "gpu_v100", "Default": "NO", "State": "UP", "MaxTime": "06:00:00",
         "MaxNodes": "UNLIMITED", "Exclusive": "NO", "Hidden": "NO", "ReqResv": "NO", "Nodes": "node-v01"},
        {"PartitionName": "gpu_x86", "Default": "NO", "State": "UP", "MaxTime": "06:00:00",
         "MaxNodes": "UNLIMITED", "Exclusive": "NO", "Hidden": "NO", "ReqResv": "NO", "Nodes": "node-x01"},
        {"PartitionName": "cpu_std", "Default": "YES", "State": "UP", "MaxTime": "06:00:00",
         "MaxNodes": "UNLIMITED", "Exclusive": "NO", "Hidden": "NO", "ReqResv": "NO", "Nodes": "node-c01"},
    ]
    return [slurm._normalize_partition(r, inv, False) for r in raw]


@pytest.fixture
def isolated_slurm(tmp_path, monkeypatch):
    """Sandbox all SLURM state, preferences, venvs, and caches into tmp_path."""
    slurm.clear_cache()
    slurm._JSON_OK.clear()
    slurm.ERRORS.clear()
    slurm._CONFIG = None

    assets = tmp_path / "assets"
    for sub in ("preferences", "venvs", "logs/slurm", "configs"):
        (assets / sub).mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MATFORMER_ASSETS", str(assets))
    from matformer.utils import matformer_assets
    matformer_assets.reload()

    _make_fake_venv(assets / "venvs", "torch_aarch64", arch_code=183)
    _make_fake_venv(assets / "venvs", "torch_x86_64", arch_code=62)
    _make_fake_venv(assets / "venvs", "torch_v100", arch_code=62)

    nodes_list = _sample_nodes()
    parts_list = _sample_partitions(nodes_list)
    monkeypatch.setattr(slurm, "available", lambda: True)
    monkeypatch.setattr(slurm, "nodes", lambda: nodes_list)
    monkeypatch.setattr(slurm, "partitions", lambda: parts_list)
    monkeypatch.setattr(slurm, "queue", lambda states="ALL", mine=False, user="": [])
    monkeypatch.setattr(slurm, "sprio", lambda job_ids=None: {})
    slurm.config(refresh=True)
    yield {"root": tmp_path, "assets": assets, "nodes": nodes_list, "partitions": parts_list}
    slurm.clear_cache()
    slurm._CONFIG = None
    matformer_assets.reload()


# ── 1. Multi-version SLURM parsing (JSON + legacy text fallback) ───────────────────────────────

def test_time_gres_scontrol_squeue_sacct_parsers(monkeypatch):
    # Walltime conversion across formats and SLURM JSON dicts
    assert slurm.to_seconds("01:30:00") == 5400
    assert slurm.to_seconds("2-00:00:00") == 172800
    assert slurm.to_seconds("45:00") == 2700
    assert slurm.to_seconds("90") == 5400
    assert slurm.to_seconds("UNLIMITED") == -1
    assert slurm.to_seconds({"set": True, "infinite": False, "number": 120}) == 7200
    assert slurm.to_seconds({"set": False, "infinite": True, "number": 0}) == -1
    assert slurm.from_seconds(90061) == "1-01:01:01"
    assert slurm.from_seconds(-1) == "-"

    # GRES parsing across SLURM versions & socket-affinity syntax
    assert slurm._parse_gres("gpu:a100:2") == ("a100", 2)
    assert slurm._parse_gres("gpu:a100:4(S:0-1)") == ("a100", 4)
    assert slurm._parse_gres("gpu:2(S:0)") == ("", 2)
    assert slurm._parse_gres("gres:gpu:v100:2") == ("v100", 2)
    assert slurm._parse_gres("cpu=40,mem=100G,gres/gpu:h100=8") == ("h100", 8)
    assert slurm._parse_gres("(null)") == ("", 0)

    # Multi-word scontrol values (Reason, OS) must not truncate on whitespace
    sc_line = (
        "NodeName=node-01 Arch=aarch64 CPUTot=80 CPUAlloc=20 CPULoad=1.25 "
        "OS=Linux 6.8.0-79-generic #79-Ubuntu SMP PREEMPT "
        "Gres=gpu:a100:2(S:0-1) AllocTRES=cpu=20,gres/gpu=1 "
        "RealMemory=514301 FreeMem=300000 State=MIXED+RESERVED "
        "Partitions=gpu_a,gpu_b Reason=Not responding [admin@2026-01-01] ReservationName=maint"
    )
    monkeypatch.setattr(slurm, "_slurm", lambda argv, timeout=None: sc_line)
    parsed = slurm._scontrol_text(["nodes"])
    assert len(parsed) == 1
    assert parsed[0]["Reason"] == "Not responding [admin@2026-01-01]"
    assert "6.8.0-79-generic" in parsed[0]["OS"]

    norm = slurm._normalize_node(parsed[0], from_json=False)
    assert norm["gpu_model"] == "a100" and norm["gpus"] == 2 and norm["gpus_free"] == 1
    assert norm["reserved"] is True and norm["usable"] is False and norm["load"] == 1.25

    # JSON node normalization (including 100x cpu_load scaling & list states)
    jnode = slurm._normalize_node({
        "name": "node-j1", "architecture": "x86_64", "state": ["ALLOCATED", "RESERVED"],
        "gres": "gpu:h200:2", "gres_used": "gpu:h200:1(IDX:0)", "cpus": 64, "alloc_cpus": 32,
        "real_memory": 500000, "free_mem": {"set": True, "infinite": False, "number": 400000},
        "cpu_load": 3145, "partitions": ["gpu_x86"], "reservation": "maint",
    }, from_json=True)
    assert jnode["load"] == 31.45 and jnode["gpus_free"] == 1 and jnode["reserved"] and not jnode["usable"]

    # squeue text parser uses `:|` delimiter and retries on refused columns
    calls = []
    def fake_run(argv, timeout=None):
        calls.append(argv)
        fmt = argv[argv.index("-O") + 1]
        assert ":|" in fmt
        if "BadCol" in fmt:
            return 0, "", "squeue: error: Invalid job format specification: BadCol"
        return 0, "101|alice|train|gpu_arm|PENDING|Resources|(Resources)|2|", ""

    monkeypatch.setattr(slurm, "_run", fake_run)
    qrows = slurm._squeue_text(["JobID", "UserName", "Name", "Partition", "State", "Reason", "ReasonList", "NumNodes", "BadCol"])
    assert len(calls) == 2 and qrows[0]["JobID"] == "101" and qrows[0]["Reason"] == "Resources"

    # sacct retries on refused columns
    sacct_calls = []
    def fake_sacct(argv, timeout=None):
        sacct_calls.append(argv)
        if "MaxRSS" in argv[-1]:
            return 1, "", 'Invalid field requested: "MaxRSS"'
        return 0, "101|COMPLETED|0:0|2026-01-01T00:10:00|00:10:00|00:05:00|node-01", ""

    monkeypatch.setattr(slurm, "_run", fake_sacct)
    monkeypatch.setattr(slurm.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")
    acc = slurm._sacct(["101"])
    assert len(sacct_calls) == 2 and acc["101"]["State"] == "COMPLETED"


# ── 2. Destructive edge cases: overlap, ID collisions, SlurmCluster sync, guards ───────────────

def test_overlap_guard_and_unique_ids(isolated_slurm, monkeypatch):
    submitted = []
    counter = {"n": 1000}
    def fake_sbatch(path):
        counter["n"] += 1
        submitted.append(path)
        return str(counter["n"])
    monkeypatch.setattr(slurm, "_sbatch_script", fake_sbatch)

    # First training submission succeeds
    alloc = slurm.Allocation.from_flat({"partition": "gpu_arm", "nodes": 1, "gpus": 2, "time": "01:00:00"})
    spec = {"name": "bert-run", "project": "proj1", "overrides": ["training.project_name=proj1", "training.run_name=bert-run"]}
    r1 = slurm.submit(alloc, spec, name="bert-run")
    assert r1["submitted"] and r1["slurm_id"] == "1001"

    # Make job 1001 appear RUNNING in live queue
    monkeypatch.setattr(slurm, "queue", lambda states="ALL", mine=False, user="": [
        {"JobID": "1001", "State": "RUNNING", "Partition": "gpu_arm", "Reason": "", "NodeList": "node-a01"}
    ])

    # Second overlapping submission targeting the EXACT same run MUST fail loudly!
    r2 = slurm.submit(alloc, spec, name="bert-run")
    assert not r2["submitted"] and "overlapping active job" in (r2["error"] or "")

    # Unique IDs even within the same second
    assert r2["matformer_id"] != r1["matformer_id"]

    # Chaining with depends_on=[r1.slurm_id] IS allowed (no overlap!)
    alloc_dep = slurm.Allocation.from_flat({"partition": "gpu_arm", "nodes": 1, "gpus": 2, "time": "01:00:00", "depends_on": ["1001"]})
    r3 = slurm.submit(alloc_dep, spec, name="bert-run")
    assert r3["submitted"] and r3["slurm_id"] == "1002"
    assert "#SBATCH --dependency=afterok:1001" in Path(r3["script"]).read_text("utf-8")

    # Explicit allow_overlap=True overrides the guard
    alloc_force = slurm.Allocation.from_flat({"partition": "gpu_arm", "nodes": 1, "gpus": 2, "time": "01:00:00", "allow_overlap": True})
    r4 = slurm.submit(alloc_force, spec, name="bert-run")
    assert r4["submitted"] and r4["slurm_id"] == "1003"


def test_slurm_cluster_id_alignment_no_duplicate_adopt(isolated_slurm, monkeypatch):
    monkeypatch.setattr(slurm, "_sbatch_script", lambda p: "2001")
    monkeypatch.setattr(slurm, "queue", lambda states="ALL", mine=False, user="": [
        {"JobID": "2001", "State": "RUNNING", "Partition": "gpu_arm", "Reason": "", "NodeList": "node-a01",
         "Timelimit": "01:00:00", "seconds_left": 3000, "wait_seconds": 0, "est_wait_seconds": -1}
    ])
    cluster = SlurmCluster(run_loop=False, persist=False)
    job = Job("training", "align-test", "proj", spec={"name": "align-test"},
              resources=Resources(gpus=2, nodes=1), machine="cluster", request={"partition": "gpu_arm"})
    cluster.submit(job)
    cluster.dispatch()
    assert job.slurm_id == "2001"
    assert job.id in slurm.tracked()
    # Polling must update the SAME job in place, never adopt a duplicate!
    cluster.poll()
    assert len(cluster.jobs) == 1
    assert cluster.get(job.id).status == RUNNING


def test_signal_warn_clamping_and_attach_venv_path(isolated_slurm, monkeypatch):
    short = slurm.Allocation.from_flat({"partition": "gpu_arm", "time": "00:02:00", "signal_warn": 180})
    warn = slurm.effective_signal_warn(short)
    assert 10 <= warn <= 40
    hdr = slurm.directives(short, "short-job", Path("/tmp/short.out"))
    assert f"#SBATCH --signal=B:USR1@{warn}" in hdr

    # attach() must resolve venv name to full path, never relative venv name
    monkeypatch.setattr(slurm, "status", lambda job="": [{
        "matformer_id": "m1", "slurm_id": "55", "host": "node-a01", "venv": "torch_aarch64",
    }])
    att = slurm.attach("m1")
    assert Path(att["python"]).is_absolute() and "torch_aarch64" in att["python"] or "venvs" in att["python"]


def test_pip_and_create_venv_safety_guardrails(isolated_slurm, monkeypatch):
    # pip() refuses protected packages even when upgrade=False
    for pkg in ("torch", "flash-attn==2.8.0", "triton", "nvidia-nccl-cu12"):
        res = slurm.pip("torch_x86_64", pkg, upgrade=False)
        assert res["code"] == 1 and "protected" in res["text"]

    # Cross-arch pip refuses silent cluster job submission unless run_on_compute=True
    other_arch = "aarch64" if platform.machine() == "x86_64" else "x86_64"
    other_venv = "torch_aarch64" if other_arch == "aarch64" else "torch_x86_64"
    res = slurm.pip(other_venv, "rich", run_on_compute=False)
    assert res.get("needs_compute_node") is True and res["code"] == 2

    # create_venv() refuses silent cluster submission on arch mismatch
    called_probe = []
    monkeypatch.setattr(slurm, "probe", lambda *a, **kw: (called_probe.append((a, kw)), {"code": 0, "slurm_id": "99", "text": "ok"})[1])
    cv = slurm.create_venv("new_env", arch=other_arch, run_on_compute=False)
    assert cv.get("needs_compute_node") is True and not cv["created"] and not called_probe

    # With run_on_compute=True it runs a non-exclusive CPU-only probe and recycles fleet.venv_setup_script
    cv2 = slurm.create_venv("new_env", arch=other_arch, run_on_compute=True, bind=True)
    assert cv2["created"] and called_probe and called_probe[0][1]["gpus"] == 0 and called_probe[0][1]["exclusive"] is False
    assert "uv venv" in cv2["script"]
    assert preferences.get("slurm", f"venv.by_arch.{other_arch}") == "new_env"


def test_probe_timeout_cancels_job_and_cpu_not_exclusive(isolated_slurm, monkeypatch):
    cancelled = []
    scripts = []
    def fake_run(argv, timeout=None):
        if argv[0] == "sbatch":
            scripts.append(Path(argv[1]).read_text("utf-8"))
            return 0, "Submitted batch job 7777", ""
        if argv[0] == "scancel":
            cancelled.append(argv[1:])
            return 0, "", ""
        return 0, "", ""

    monkeypatch.setattr(slurm, "_run", fake_run)
    monkeypatch.setattr(slurm, "queue", lambda states="ALL", mine=False, user="": [{"JobID": "7777", "State": "RUNNING"}])
    res = slurm.probe("cpu_std", gpus=0, timeout=0)
    assert res["timed_out"] is True and res["code"] == 124
    assert cancelled == [["7777"]]
    assert "#SBATCH --exclusive" not in scripts[0]


def test_requeue_waits_for_checkpoint_before_scontrol(isolated_slurm, monkeypatch):
    runtime = slurm.job_dir("rq-job")
    slurm._store({"matformer_id": "rq-job", "slurm_id": "3333", "name": "rq-job", "state": "RUNNING"})
    events = []

    def fake_run(argv, timeout=None):
        events.append(("scontrol", (runtime / SAVED_FILE).is_file()))
        return 0, "", ""

    monkeypatch.setattr(slurm, "_run", fake_run)

    # Simulate trainer saving saved.json shortly after control.json appears
    def trainer_sim():
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if (runtime / CONTROL_FILE).is_file():
                time.sleep(0.05)
                (runtime / SAVED_FILE).write_text(json.dumps({"step": 42}), encoding="utf-8")
                return
            time.sleep(0.02)

    t = threading.Thread(target=trainer_sim, daemon=True)
    t.start()
    res = slurm.requeue("rq-job", checkpoint=True, wait_seconds=5.0)
    t.join(timeout=2.0)
    assert res["checkpointed"] is True
    assert events == [("scontrol", True)]


# ── 3. Real bash execution of generated wrapper: SIGUSR1 trap, manual stop, crash loop, done ───

def _setup_fake_bin(tmp_path: Path, srun_body: str) -> tuple[Path, Path]:
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir(parents=True, exist_ok=True)
    log_calls = tmp_path / "slurm_calls.log"
    for tool in ("scontrol", "scancel"):
        p = fake_bin / tool
        p.write_text(
            f"#!/bin/bash\n"
            f"if [ \"$1\" = \"show\" ] && [ \"$2\" = \"hostnames\" ]; then echo 127.0.0.1; exit 0; fi\n"
            f"echo \"{tool} $*\" >> {log_calls}\n",
            encoding="utf-8",
        )
        p.chmod(0o755)
    srun_p = fake_bin / "srun"
    srun_p.write_text("#!/bin/bash\n" + srun_body, encoding="utf-8")
    srun_p.chmod(0o755)
    return fake_bin, log_calls


def test_wrapper_sigusr1_trap_fires_immediately_and_requeues(isolated_slurm, tmp_path):
    """Verify the generated bash wrapper handles SIGUSR1 WHILE srun is running, writes atomic
    control.json, lets srun checkpoint & exit cleanly, and calls scontrol requeue."""
    fake_bin, calls_log = _setup_fake_bin(tmp_path, r"""
# Fake trainer: wait for control.json, then write saved.json + stopped.json and exit 0
for _ in $(seq 1 100); do
  if [ -f "$MATFORMER_CONTROL" ]; then
    printf '{"step": 50, "reason": "time_limit"}' > "$RUNTIME/saved.json"
    printf '{"step": 50, "reason": "time_limit", "requeue": true, "saved": true}' > "$RUNTIME/stopped.json"
    exit 0
  fi
  sleep 0.05
done
exit 99
""")
    alloc = slurm.Allocation.from_flat({"partition": "gpu_x86", "nodes": 1, "gpus": 1, "requeue": True, "max_requeues": 5})
    mid = "sigusr1-live"
    runtime = slurm.job_dir(mid)
    (runtime / "spec.json").write_text(json.dumps({"name": mid}), encoding="utf-8")
    script = runtime / "job.sh"
    # Point VENV python to sys.executable so inline python snippets work reliably
    venv_link = tmp_path / "run_venv"
    (venv_link / "bin").mkdir(parents=True, exist_ok=True)
    (venv_link / "bin" / "python").symlink_to(sys.executable)
    alloc.venv = str(venv_link)
    script.write_text(slurm.script_text(alloc, mid, name=mid), encoding="utf-8")
    script.chmod(0o755)

    env = {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}", "SLURM_JOB_ID": "4242"}
    proc = subprocess.Popen(["bash", str(script)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        # Wait briefly for srun to start, then send SIGUSR1 to the batch shell
        time.sleep(0.35)
        proc.send_signal(signal.SIGUSR1)
        out, _ = proc.communicate(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()

    assert proc.returncode == 0, out
    ctrl = json.loads((runtime / CONTROL_FILE).read_text("utf-8"))
    assert ctrl["cmd"] == "save_and_stop" and ctrl["reason"] == "time_limit" and ctrl["id"]
    assert (runtime / SAVED_FILE).is_file()
    assert "scontrol requeue 4242" in calls_log.read_text("utf-8")


def test_wrapper_never_requeues_crash_loop_or_manual_stop(isolated_slurm, tmp_path):
    """Destructive edge cases: crash loops must NOT burn max_requeues, manual stops must NOT requeue."""
    venv_link = tmp_path / "run_venv2"
    (venv_link / "bin").mkdir(parents=True, exist_ok=True)
    (venv_link / "bin" / "python").symlink_to(sys.executable)

    # Case A: Deterministic crash (exit 1) with crash_requeue=False -> writes fatal.json, cancels chain, NO requeue!
    fake_bin_a, calls_a = _setup_fake_bin(tmp_path / "case_a", "exit 1\n")
    alloc_a = slurm.Allocation.from_flat({
        "partition": "gpu_x86", "nodes": 1, "gpus": 1, "venv": str(venv_link),
        "requeue": True, "crash_restarts": 0, "crash_requeue": False, "max_requeues": 5,
    })
    mid_a = "crash-loop"
    rt_a = slurm.job_dir(mid_a)
    (rt_a / "chain.json").write_text(json.dumps({"jobs": ["5001", "5002", "5003"]}), encoding="utf-8")
    sh_a = rt_a / "job.sh"
    sh_a.write_text(slurm.script_text(alloc_a, mid_a, name=mid_a), encoding="utf-8")
    env_a = {**os.environ, "PATH": f"{fake_bin_a}:{os.environ['PATH']}", "SLURM_JOB_ID": "5001"}
    p_a = subprocess.run(["bash", str(sh_a)], env=env_a, capture_output=True, text=True, timeout=15)
    assert p_a.returncode == 1
    assert (rt_a / "fatal.json").is_file()
    calls_text_a = calls_a.read_text("utf-8")
    assert "scontrol requeue" not in calls_text_a
    assert "scancel 5002 5003" in calls_text_a

    # Re-running the script after fatal.json must skip immediately with exit 0!
    p_skip = subprocess.run(["bash", str(sh_a)], env=env_a, capture_output=True, text=True, timeout=10)
    assert p_skip.returncode == 0 and "already terminated" in p_skip.stdout

    # Case B: Manual stop (stopped.json with requeue=False) -> writes cancelled.json, NO requeue!
    fake_bin_b, calls_b = _setup_fake_bin(
        tmp_path / "case_b",
        'printf \'{"step": 10, "reason": "manual", "requeue": false}\' > "$RUNTIME/stopped.json"\nexit 0\n',
    )
    mid_b = "manual-stop"
    rt_b = slurm.job_dir(mid_b)
    (rt_b / "chain.json").write_text(json.dumps({"jobs": ["6001", "6002"]}), encoding="utf-8")
    sh_b = rt_b / "job.sh"
    sh_b.write_text(slurm.script_text(alloc_a, mid_b, name=mid_b), encoding="utf-8")
    env_b = {**os.environ, "PATH": f"{fake_bin_b}:{os.environ['PATH']}", "SLURM_JOB_ID": "6001"}
    p_b = subprocess.run(["bash", str(sh_b)], env=env_b, capture_output=True, text=True, timeout=15)
    assert p_b.returncode == 0
    assert (rt_b / "cancelled.json").is_file()
    calls_text_b = calls_b.read_text("utf-8")
    assert "scontrol requeue" not in calls_text_b
    assert "scancel 6002" in calls_text_b


def test_resume_sanitization_prevents_restart_from_scratch(isolated_slurm, tmp_path, monkeypatch):
    """When a requeued/chained segment runs, start_from_scratch=true and one-shot initial checkpoints
    must be stripped so training resumes smoothly from its own latest checkpoint."""
    captured = []
    def fake_exec(spec):
        captured.append(spec)

    fake_mod = type(sys)("fake_resume_entry")
    fake_mod.execute = fake_exec
    monkeypatch.setitem(sys.modules, "fake_resume_entry", fake_mod)

    rt = tmp_path / "rt_resume"
    rt.mkdir()
    spec_path = rt / "spec.json"
    spec_path.write_text(json.dumps({
        "_entry": "fake_resume_entry:execute",
        "options": {"start_from_scratch": True, "checkpoint": "/init/base.ckpt"},
        "overrides": ["training.start_from_scratch=true", "training.checkpoint=/init/base.ckpt", "training.lr=1e-4"],
    }), encoding="utf-8")
    (rt / SAVED_FILE).write_text(json.dumps({"step": 100}), encoding="utf-8")

    monkeypatch.setenv("MATFORMER_STATUS", str(rt / STATUS_FILE))
    monkeypatch.setenv("MATFORMER_SLURM_RERUN", "2")
    monkeypatch.setenv("SLURM_PROCID", "0")
    slurm.run_spec(str(spec_path))

    assert len(captured) == 1
    s = captured[0]
    assert s["options"]["start_from_scratch"] is False
    assert "checkpoint" not in s["options"]
    assert "training.start_from_scratch=false" in s["overrides"]
    assert not any(ov.startswith("training.checkpoint=") for ov in s["overrides"])
    assert "training.lr=1e-4" in s["overrides"]
    assert (rt / "done.json").is_file()


# ── 4. Self-configuration assistant (discover & configure) ─────────────────────────────────────

def test_discover_and_configure_infers_all_sections_without_submitting(isolated_slurm, monkeypatch):
    sbatch_called = []
    monkeypatch.setattr(slurm, "_sbatch_script", lambda p: sbatch_called.append(p) or "9999")
    monkeypatch.setattr(slurm, "_discover_accounts", lambda: {
        "accounts": ["ml_lab"], "qos": ["normal", "high"], "default_account": "ml_lab", "default_qos": "normal",
    })

    preview = slurm.configure(apply=False)
    assert not preview["applied"] and not sbatch_called
    cfg = preview["config"]
    assert cfg["cluster"]["account"] == "ml_lab"
    assert cfg["cluster"]["qos"] == "normal"
    assert cfg["cluster"]["default_partition"] == "gpu_arm"
    assert cfg["venv"]["by_arch"]["aarch64"] == "torch_aarch64"
    assert cfg["venv"]["by_arch"]["x86_64"] == "torch_x86_64"
    # GPU-specific venv matched automatically to v100 partition, generic x86_64 to others
    assert cfg["venv"]["by_partition"]["gpu_v100"] == "torch_v100"
    assert cfg["venv"]["by_partition"]["gpu_x86"] == "torch_x86_64"
    assert cfg["venv"]["by_partition"]["gpu_arm"] == "torch_aarch64"
    assert cfg["venv"]["by_partition"]["cpu_std"] == "torch_x86_64"

    # Apply writes preferences/slurm.ini cleanly
    written = slurm.configure(apply=True, env={"WANDB_MODE": "offline"})
    assert written["applied"] and Path(written["path"]).is_file()
    assert slurm.config()["env"]["WANDB_MODE"] == "offline"

    # Per-partition helper
    p_res = slurm.configure_partition("gpu_x86", time="02:00:00", max_nodes=2, cost_weight=2.5)
    assert p_res["config"]["max_nodes"] == 2 and p_res["config"]["cost_weight"] == 2.5


# ── 5. Sequential job chains & maintain() top-up ───────────────────────────────────────────────

def test_sequential_chain_submission_top_up_and_completion_cancel(isolated_slurm, monkeypatch):
    next_id = {"n": 8000}
    sbatch_scripts = []
    cancelled = []

    def fake_sbatch(p):
        next_id["n"] += 1
        sbatch_scripts.append((str(next_id["n"]), Path(p).read_text("utf-8")))
        return str(next_id["n"])

    monkeypatch.setattr(slurm, "_sbatch_script", fake_sbatch)
    monkeypatch.setattr(slurm, "_run", lambda argv, timeout=None: (cancelled.append(argv) if argv[0] == "scancel" else None, (0, "", ""))[1])

    alloc = slurm.Allocation.from_flat({
        "partition": "gpu_arm", "nodes": 1, "gpus": 2, "time": "04:00:00",
        "chain_depth": 3, "chain_max": 5,
    })
    res = slurm.submit(alloc, {"name": "chained-train"}, name="chained-train")
    assert res["submitted"] and res["chain_jobs"] == ["8001", "8002", "8003"]
    assert "#SBATCH --dependency=afterany:8001" in sbatch_scripts[1][1]
    assert "#SBATCH --dependency=afterany:8002" in sbatch_scripts[2][1]

    # Segment 8001 finishes -> 8002 RUNNING, 8003 PENDING -> maintain() tops up 8004!
    monkeypatch.setattr(slurm, "queue", lambda states="ALL", mine=False, user="": [
        {"JobID": "8002", "State": "RUNNING", "Partition": "gpu_arm"},
        {"JobID": "8003", "State": "PENDING", "Partition": "gpu_arm"},
    ])
    m1 = slurm.maintain(apply_chains=True, apply_autotune=False, dry_run=False)
    assert m1["chains"] == [{"matformer_id": res["matformer_id"], "action": "top_up", "added": ["8004"]}]
    assert "#SBATCH --dependency=afterany:8003" in sbatch_scripts[3][1]

    # Once done.json is written, maintain() cancels all trailing chain jobs!
    (slurm.job_dir(res["matformer_id"]) / "done.json").write_text(json.dumps({"step": 999}), encoding="utf-8")
    monkeypatch.setattr(slurm, "queue", lambda states="ALL", mine=False, user="": [
        {"JobID": "8003", "State": "PENDING", "Partition": "gpu_arm"},
        {"JobID": "8004", "State": "PENDING", "Partition": "gpu_arm"},
    ])
    m2 = slurm.maintain(apply_chains=True, apply_autotune=False, dry_run=False)
    assert m2["chains"][0]["action"] == "cancel_trailing"
    assert cancelled and cancelled[-1] == ["scancel", "8003", "8004"]


# ── 6. REASON + sprio analysis, 'auto' allocation & opt-in guardrailed auto-tuner ──────────────

def test_reason_sprio_analysis_and_auto_allocation(isolated_slurm, monkeypatch):
    # 'auto' walltime & nodes recommendation
    auto_alloc = slurm.Allocation.from_flat({"partition": "gpu_arm", "nodes": "auto", "gpus": 2, "time": "auto"})
    rec, notes = slurm.recommend_allocation(auto_alloc)
    assert rec.time == "04:00:00" and rec.nodes_count == 2 and len(notes) == 2

    # Impossible walltime + priority/capacity classification
    part_arm = next(p for p in isolated_slurm["partitions"] if p["name"] == "gpu_arm")
    c_imp = slurm.classify_reason("PartitionTimeLimit", row={"nodes": 1, "gpus": 2, "limit": "12:00:00"}, partition_info=part_arm)
    assert c_imp["impossible"] is True and c_imp["category"] == "impossible"

    c_cap = slurm.classify_reason(
        "Resources", row={"nodes": 4, "gpus": 2, "limit": "02:00:00"},
        partition_info=part_arm, prio={"priority": 1, "fairshare": 0},
    )
    assert c_cap["category"] == "blocked_capacity"
    assert any("2 node(s) are free right now" in s for s in c_cap["suggestions"])

    part_v100 = next(p for p in isolated_slurm["partitions"] if p["name"] == "gpu_v100")
    c_resv = slurm.classify_reason("ReqNodeNotAvail", row={"nodes": 1, "gpus": 2, "limit": "01:00:00"}, partition_info=part_v100)
    assert c_resv["category"] == "blocked_reservation"


def test_autotune_opt_in_ladder_budget_guardrail_race_safety_and_observability(isolated_slurm, monkeypatch):
    # Default config has autotune disabled
    assert slurm.config()["autotune"]["enabled"] is False

    sid = {"n": 9000}
    monkeypatch.setattr(slurm, "_sbatch_script", lambda p: (sid.__setitem__("n", sid["n"] + 1), str(sid["n"]))[1])
    cancelled = []
    monkeypatch.setattr(slurm, "_run", lambda argv, timeout=None: (cancelled.append(argv) if argv[0] == "scancel" else None, (0, "", ""))[1])

    # Submit a job with autotune=False -> autotune_step must stay disabled
    a_off = slurm.Allocation.from_flat({"partition": "gpu_arm", "nodes": 2, "gpus": 2, "time": "04:00:00", "autotune": False})
    r_off = slurm.submit(a_off, {"name": "no-tune"}, name="no-tune")
    assert slurm.autotune_step(r_off["matformer_id"])["action"] == "disabled"

    # Submit a job with autotune=True (opt-in!)
    a_on = slurm.Allocation.from_flat({
        "partition": "gpu_arm", "nodes": 2, "gpus": 2, "time": "04:00:00",
        "autotune": True, "allow_overlap": True,
    })
    r_on = slurm.submit(a_on, {"name": "tune-me"}, name="tune-me")
    mid = r_on["matformer_id"]

    # Simulate pending > 20 min with Resources reason
    q_state = {"state": "PENDING", "wait": 1500}
    monkeypatch.setattr(slurm, "queue", lambda states="ALL", mine=False, user="": [{
        "JobID": slurm.tracked()[mid]["slurm_id"], "State": q_state["state"],
        "Partition": "gpu_arm", "Reason": "Resources", "NumNodes": "2", "gpus": 2,
        "Timelimit": slurm.tracked()[mid]["time"], "wait_seconds": q_state["wait"],
        "est_wait_seconds": 7200, "seconds_left": -1, "NodeList": "",
    }])
    monkeypatch.setattr(slurm, "sprio", lambda job_ids=None: {
        slurm.tracked()[mid]["slurm_id"]: {"job_id": slurm.tracked()[mid]["slurm_id"], "priority": 10, "age": 5, "fairshare": 5}
    })

    # Dry-run previews shrink along ladder (time 04:00:00 -> 02:00:00) without touching queue
    preview = slurm.autotune_step(mid, dry_run=True)
    assert preview["action"] == "would_shrink" and preview["new_alloc"]["time"] == "02:00:00"
    assert preview["new_budget"] < preview["orig_budget"] and not cancelled

    # Apply executes shrink, cancels old pending job, submits new job, logs observability record
    res = slurm.autotune_step(mid, dry_run=False)
    assert res["action"] == "shrink" and res["new_alloc"]["time"] == "02:00:00"
    assert len(cancelled) == 1
    logs = slurm.autotune_report(mid)
    assert len(logs) == 1 and logs[0]["action"] == "shrink" and logs[0]["budget_ok"] is True

    # Race-safety check: if job becomes RUNNING right before swap, MUST abort and NEVER cancel!
    # First mock analyze() returning PENDING, then fresh queue() returning RUNNING
    monkeypatch.setattr(slurm, "analyze", lambda job="": [{
        "matformer_id": mid, "slurm_id": slurm.tracked()[mid]["slurm_id"], "state": "PENDING",
        "partition": "gpu_arm", "nodes": 2, "gpus": 2, "limit": "02:00:00",
        "wait_seconds": 2000, "est_wait_seconds": 7200, "priority": 10, "sprio": {},
        "reason": "Resources", "category": "blocked_capacity", "impossible": False, "fix": "", "suggestions": [],
    }])
    q_state["state"] = "RUNNING"
    prev_cancels = len(cancelled)
    race_res = slurm.autotune_step(mid, dry_run=False)
    assert race_res["action"] == "skip_running" and len(cancelled) == prev_cancels


def test_slurm_config_dataclass_yaml_overrides_and_routing(isolated_slurm, tmp_path):
    from matformer.dataclasses.slurm_dataclasses import SlurmConfig
    from matformer.interface.server import jobs
    from matformer.matformer_configs import MatformerConfigs
    from matformer.utils.schema import fields_schema

    assert slurm.Allocation is SlurmConfig

    # Top-level `slurm:` YAML section parses through MatformerConfigs with zero clutter when omitted
    cfg_plain = MatformerConfigs.create_configs(stdin={"training": {"run_name": "local_run"}})
    assert not hasattr(cfg_plain, "slurm") and cfg_plain.training.slurm is None

    cluster_yaml = tmp_path / "cluster.yaml"
    cluster_yaml.write_text(
        "slurm:\n"
        "  partition: gpu_arm\n"
        "  nodes_count: 2\n"
        "  gpus_per_node: 2\n"
        "  time: '04:00:00'\n"
        "  chain_depth: 2\n"
        "  env:\n"
        "    FOO: bar\n",
        encoding="utf-8",
    )
    cfg = MatformerConfigs.create_configs(
        [str(cluster_yaml)],
        overrides=["slurm.time=02:00:00", "slurm.autotune=true"],
    )
    assert isinstance(cfg.slurm, SlurmConfig)
    assert cfg.slurm.partition == "gpu_arm" and cfg.slurm.time == "02:00:00"
    assert cfg.slurm.nodes_count == 2 and cfg.slurm.chain_depth == 2 and cfg.slurm.autotune is True

    # Lightweight extract_slurm_config + jobs routing picks cluster automatically
    extracted = slurm.extract_slurm_config({
        "config": [str(cluster_yaml)],
        "overrides": ["slurm.time=01:30:00"],
    })
    assert extracted["partition"] == "gpu_arm" and extracted["time"] == "01:30:00" and extracted["chain_depth"] == 2
    merged = jobs._merged_slurm_request({"config": [str(cluster_yaml)]}, {})
    assert merged["partition"] == "gpu_arm" and merged["slurm"]["chain_depth"] == 2

    # Schema separates basic vs advanced SlurmConfig fields cleanly for GUI
    schema = fields_schema(SlurmConfig, skip=("name",))
    by_name = {f["name"]: f for f in schema}
    assert by_name["partition"]["advanced"] is False
    assert by_name["chain_depth"]["advanced"] is False
    assert by_name["extra_sbatch"]["advanced"] is True
    assert by_name["crash_requeue"]["advanced"] is True


# ── 7. Live read-only SLURM cluster tests (zero jobs submitted, zero cost) ─────────────────────

@pytest.mark.skipif(not slurm.available(), reason="SLURM client not installed on this host")
def test_live_readonly_cluster_discovery_and_parsers():
    """Read-only smoke test against the real SLURM controller. Never submits any job."""
    slurm.clear_cache()
    cl = slurm.cluster()
    assert cl["available"] is True
    assert cl["reachable"] is True and cl["name"]

    parts = slurm.partitions()
    assert isinstance(parts, list) and len(parts) > 0
    for p in parts:
        assert p["name"] and p["avail"] in ("up", "down", "drain", "inactive", "unknown")

    nds = slurm.nodes()
    assert isinstance(nds, list) and len(nds) > 0
    assert all(n["node"] for n in nds)

    # Queue parsing must separate columns cleanly (no unsplit pipe rows)
    q = slurm.queue()
    assert isinstance(q, list)
    for row in q[:10]:
        assert row["JobID"].isdigit() and row["State"]

    # Self-configuration preview works cleanly and never writes or submits
    setup_preview = slurm.configure(apply=False)
    assert setup_preview["applied"] is False
    assert setup_preview["config"]["cluster"]["default_partition"]
    assert "[cluster]" in setup_preview["toml"]

    # Preflight on a dry-run allocation runs cleanly
    default_p = setup_preview["config"]["cluster"]["default_partition"]
    pf = slurm.preflight(slurm.Allocation.from_flat({"partition": default_p, "nodes": 1, "gpus": 1}))
    assert isinstance(pf, list)

    # Ensure tests did not submit any job for the current user
    assert slurm.queue(mine=True) == []


@pytest.mark.skipif(
    not (slurm.available() and os.environ.get("MATFORMER_SLURM_LIVE_TESTS") == "1"),
    reason="Opt-in live submission tests require SLURM and MATFORMER_SLURM_LIVE_TESTS=1",
)
def test_live_opt_in_cpu_probe_and_cancel_cleanup():
    """Opt-in live CPU probe test (only runs when MATFORMER_SLURM_LIVE_TESTS=1)."""
    parts = [p for p in slurm.partitions() if not p["hidden"] and not p["req_resv"] and p["nodes_usable"] > 0 and p["gpus"] == 0]
    if not parts:
        pytest.skip("No immediately usable non-GPU partition available for free CPU probe")
    res = slurm.probe(parts[0]["name"], gpus=0, exclusive=False, script="echo LIVE_PROBE_OK\n", time_limit="00:01:00", timeout=120)
    assert res["code"] == 0 and "LIVE_PROBE_OK" in res["text"]
    assert slurm.queue(mine=True) == []
