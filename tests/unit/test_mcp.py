"""Unit & integration tests for the Matformer MCP server."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from matformer.interface.mcp.memory import AgentMemory
from matformer.interface.mcp.protocol import MCPProtocol, build_http_server, try_http_call
from matformer.interface.mcp.tools import MatformerMCPBackend
from matformer.interface.mcp.tunnel import release_spec


class FakeRPC:
    """In-memory stub mirroring Matformer's NDJSON-RPC surface for fast unit tests."""

    def __init__(self):
        self.host, self.port = "127.0.0.1", 8765
        self.address = "127.0.0.1:8765"
        self.up = True
        self.calls: list[tuple[str, dict]] = []
        self.job_state = {
            "id": "demo-job-1", "kind": "training", "name": "demo", "project": "test",
            "status": "running", "progress": "50% (500/1000)", "progress_pct": 50.0,
            "progress_n": 500, "progress_total": 1000, "step": 500, "eta": "2m 0s",
            "created": "2026-12-10T10:00:00", "updated": "2026-12-10T10:05:00",
            "loss": 1.2345, "failure_reason": "",
        }
        self.hb_state = {"heartbeat": {"step": 500, "total": 1000, "loss": 1.2345, "paused": False}}

    def is_listening(self, timeout=0.25):
        return self.up

    def ensure_server(self, timeout=15.0):
        self.up = True
        return {"running": True, "started": False, "host": self.host, "port": self.port}

    def restart_server(self, timeout=20.0):
        return {"restarted": True, "host": self.host, "port": self.port, "pid": 9999}

    def call(self, method, params=None, **kwargs):
        params = dict(params or {})
        self.calls.append((method, params))
        if method == "rpc.list":
            return [{"name": "runs.list", "doc": "List runs"}, {"name": "train.start", "doc": "Queue training"}]
        if method == "sys.version":
            return {"pid": 1234, "branch": "main"}
        if method == "jobs.usage":
            return {"local": {"queued": 0}}
        if method == "jobs.list":
            return [dict(self.job_state)]
        if method == "jobs.get":
            return dict(self.job_state)
        if method == "train.heartbeat":
            return dict(self.hb_state)
        if method == "jobs.log":
            return {"text": "step 500 loss 1.2345\n"}
        if method == "jobs.kill":
            self.job_state["status"] = "cancelled"
            return {"cancelled": True}
        if method == "train.command":
            if params.get("cmd") == "pause":
                self.hb_state["heartbeat"]["paused"] = True
            return {"sent": params}
        if method == "train.task":
            return {"sent": params}
        if method == "train.start":
            return {"run": "demo-job-1", "jobs": ["demo-job-1"]}
        if method == "runs.list":
            return [{"id": "test/demo", "steps": 500}]
        if method == "runs.config":
            return {"training/lr": 1e-4}
        if method == "runs.tasks":
            return []
        if method == "runs.series":
            return {"series": {"train/loss": [[100, 2.0], [500, 1.23]]}}
        if method == "runs.status":
            return self.hb_state["heartbeat"]
        if method == "wizard.list":
            return [{"id": "train", "title": "Train a model"}]
        return {"echo": method, "params": params}


@pytest.fixture
def mcp_env(tmp_path: Path):
    rpc = FakeRPC()
    mem = AgentMemory(tmp_path / "memory")
    backend = MatformerMCPBackend(rpc=rpc, memory=mem, include_welcome=True)
    proto = MCPProtocol(backend)
    return rpc, mem, backend, proto


def test_initialize_and_stateless_discover(mcp_env):
    _, _, _, proto = mcp_env
    # MCP 2025-11-25 handshake
    r1 = proto.handle_message({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-11-25"},
    })
    assert r1["result"]["protocolVersion"] == "2025-11-25"
    assert r1["result"]["serverInfo"]["name"] == "matformer"
    assert r1["result"]["serverInfo"]["title"] == "Matformer"
    assert "instructions" in r1["result"]
    assert "tasks" in r1["result"]["capabilities"]

    # Unsupported future version negotiates down cleanly to 2025-11-25 (never claims unimplemented 2026-07-28)
    r_fut = proto.handle_message({
        "jsonrpc": "2.0", "id": 100, "method": "initialize",
        "params": {"protocolVersion": "2026-07-28"},
    })
    assert r_fut["result"]["protocolVersion"] == "2025-11-25"

    # Stateless 2026-07-28 discover (exact openai-mcp / ChatGPT payload)
    r2 = proto.handle_message({
        "jsonrpc": "2.0", "id": 2, "method": "server/discover",
        "params": {
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                "io.modelcontextprotocol/clientInfo": {"name": "openai-mcp", "version": "1.0.0"},
                "io.modelcontextprotocol/clientCapabilities": {},
            },
        },
    })
    disc = r2["result"]
    assert disc["resultType"] == "complete"
    assert "2026-07-28" in disc["supportedVersions"]
    assert "2025-11-25" in disc["supportedVersions"]
    assert disc["_meta"]["io.modelcontextprotocol/serverInfo"]["title"] == "Matformer"
    assert "subscribe" not in disc["capabilities"]["resources"]
    assert "tasks" not in disc["capabilities"]

    # 2026-07-28 tools/list includes resultType='complete', _meta.serverInfo, and omits 2025-11-25-only execution
    r_tl = proto.handle_message({
        "jsonrpc": "2.0", "id": 201, "method": "tools/list",
        "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
                             "io.modelcontextprotocol/clientCapabilities": {}}},
    })["result"]
    assert r_tl["resultType"] == "complete"
    assert r_tl["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "matformer"
    assert all("execution" not in t for t in r_tl["tools"])

    # 2026-07-28 tools/call includes resultType='complete'
    r_tc = proto.handle_message({
        "jsonrpc": "2.0", "id": 202, "method": "tools/call",
        "params": {
            "name": "server", "arguments": {"action": "status"},
            "_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
                      "io.modelcontextprotocol/clientCapabilities": {}},
        },
    })["result"]
    assert r_tc["resultType"] == "complete"
    assert r_tc["isError"] is False

    # Tools stay compact (no 200-tool prompt spam) and satisfy strict JSON Schema
    tools = proto.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})["result"]["tools"]
    names = {t["name"] for t in tools}
    assert len(tools) == 13
    assert {"server", "servers", "commands", "registry", "definition", "wizard", "jobs", "monitor", "memory", "docs", "repo"} <= names
    for t in tools:
        props = t["inputSchema"]["properties"]
        assert "max_chars" in props, f"{t['name']} missing max_chars"
        for pname, pspec in props.items():
            assert "type" in pspec, f"{t['name']}.{pname} missing JSON Schema type"
            if pspec["type"] == "array":
                assert "items" in pspec and "type" in pspec["items"], f"{t['name']}.{pname} array missing items.type"
    # Verify monitor.author intentionally carries no description/hint
    mon_tool = next(t for t in tools if t["name"] == "monitor")
    assert mon_tool["inputSchema"]["properties"]["author"] == {"type": "string"}

    # Earlier MCP 2025-03-26 negotiation omits 2025-11-25-only execution field
    tools_old = proto.handle_message(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/list"}, protocol_version="2025-03-26",
    )["result"]["tools"]
    assert all("execution" not in t for t in tools_old)


def test_ast_definition_and_registry(mcp_env):
    _, _, backend, _ = mcp_env
    defn = backend.call_tool("definition", {"category": "training", "yaml_skeleton": True})
    assert defn["category"] == "training"
    assert any(f["name"] == "lr" for f in defn["fields"])
    assert "training:" in defn["yaml_skeleton"]

    hits = backend.call_tool("registry", {"action": "search", "query": "swiglu"})
    assert any(h["variant"] == "swiglu" for h in hits)


def test_docs_and_repo_jailing(mcp_env):
    _, _, backend, _ = mcp_env
    idx = backend.call_tool("docs", {"action": "index"})
    assert "components/plugins.md" in idx["non_empty_pages"]

    page = backend.call_tool("docs", {"action": "read", "path": "components/plugins"})
    assert "Plugin" in page["content"]

    snippet = backend.call_tool("repo", {"action": "read", "path": "pyproject.toml", "start_line": 1, "end_line": 10})
    assert "matformer" in snippet["content"]

    with pytest.raises(PermissionError):
        backend.call_tool("repo", {"action": "read", "path": "/etc/passwd"})


def test_persistent_agent_memory(mcp_env):
    _, _, backend, _ = mcp_env
    backend.call_tool("memory", {
        "action": "write", "namespace": "proj/run1",
        "state": {"last_step": 500, "baseline_loss": 1.25}, "status": "watching",
    })
    backend.call_tool("memory", {
        "action": "append", "namespace": "proj/run1",
        "note": "Loss smooth at step 500; grad norm healthy.", "tags": ["check", "healthy"],
    })
    doc = backend.call_tool("memory", {"action": "read", "namespace": "proj/run1"})
    assert doc["state"]["last_step"] == 500
    assert len(doc["notes"]) == 1
    hits = backend.call_tool("memory", {"action": "search", "query": "healthy"})
    assert len(hits) == 1
    assert hits[0]["namespace"] == "proj/run1"


def test_mcp_tasks_backed_by_jobs_and_control(mcp_env):
    rpc, _, _, proto = mcp_env
    # Task-augmented tools/call creates an MCP Task bound to the queued Matformer job
    created = proto.handle_message({
        "jsonrpc": "2.0", "id": 10, "method": "tools/call",
        "params": {
            "name": "commands",
            "arguments": {"action": "call", "method": "train.start", "params": {"config": ["a.yaml"]}},
            "task": {},
        },
    })["result"]
    assert created["task"]["taskId"] == "demo-job-1"
    assert created["task"]["status"] == "working"

    # tasks/update sends a live Control command (pause) -> status becomes input_required
    updated = proto.handle_message({
        "jsonrpc": "2.0", "id": 11, "method": "tasks/update",
        "params": {"taskId": "demo-job-1", "input": {"cmd": "pause"}},
    })["result"]
    assert updated["status"] == "input_required"

    # tasks/list and tasks/result
    listed = proto.handle_message({"jsonrpc": "2.0", "id": 12, "method": "tasks/list"})["result"]
    assert listed["tasks"][0]["taskId"] == "demo-job-1"
    res = proto.handle_message({"jsonrpc": "2.0", "id": 13, "method": "tasks/result",
                                "params": {"taskId": "demo-job-1"}})["result"]
    assert res["isError"] is False
    assert "demo-job-1" in res["content"][0]["text"]

    # tasks/cancel kills the job
    cancelled = proto.handle_message({"jsonrpc": "2.0", "id": 14, "method": "tasks/cancel",
                                      "params": {"taskId": "demo-job-1"}})["result"]
    assert cancelled["status"] == "cancelled"


def test_http_transport_auth_and_sse_progress(mcp_env):
    rpc, _, _, proto = mcp_env
    token = "super-secret-token"
    srv = build_http_server(proto, host="127.0.0.1", port=0, auth_token=token)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # Unauthenticated request rejected with 401
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/mcp",
            data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req, timeout=5)
        assert exc.value.code == 401

        # Authenticated call succeeds
        ans = try_http_call(port, {"jsonrpc": "2.0", "id": 1, "method": "ping"}, token=token)
        assert ans == {"jsonrpc": "2.0", "id": 1, "result": {}}

        # SSE progress streaming on jobs(action='watch') when progressToken provided
        rpc.job_state["status"] = "done"
        sse_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/mcp?token={token}",
            data=json.dumps({
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {
                    "name": "jobs",
                    "arguments": {"action": "watch", "id": "demo-job-1", "timeout": 2},
                    "_meta": {"progressToken": "tok-1"},
                },
            }).encode(),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        with urllib.request.urlopen(sse_req, timeout=5) as resp:
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            body = resp.read().decode("utf-8")
        assert "notifications/progress" in body
        assert '"terminal": true' in body
    finally:
        srv.shutdown()
        srv.server_close()


def test_cloudflared_release_spec_includes_i386():
    assert release_spec("Linux", "i386")["asset"] == "cloudflared-linux-386"
    assert release_spec("Linux", "i686")["asset"] == "cloudflared-linux-386"
    assert release_spec("Linux", "x86_64")["asset"] == "cloudflared-linux-amd64"
    assert release_spec("Linux", "aarch64")["asset"] == "cloudflared-linux-arm64"
    assert release_spec("Windows", "x86")["asset"] == "cloudflared-windows-386.exe"
    assert release_spec("Darwin", "arm64")["format"] == "tgz"


def test_standalone_parser_formats():
    from matformer.interface.mcp.__main__ import _parse_standalone
    assert _parse_standalone("", [""]) is None
    j = _parse_standalone("", ['{"tool":"definition","arguments":{"category":"training"}}'])
    assert j["params"] == {"name": "definition", "arguments": {"category": "training"}}
    s = _parse_standalone("docs action=agents", [])
    assert s["params"] == {"name": "docs", "arguments": {"action": "agents"}}
    k = _parse_standalone("repo", ["action=read", "path=pyproject.toml", "start_line=1"])
    assert k["params"] == {"name": "repo", "arguments": {"action": "read", "path": "pyproject.toml", "start_line": 1}}


def test_memory_ephemeral_vs_persistent(tmp_path: Path):
    mem_eph = AgentMemory(persistent=False)
    mem_eph.write("ns1", key="k", value=42)
    assert mem_eph.read("ns1")["state"]["k"] == 42
    assert mem_eph.info()["persistent"] is False

    mem_disk = AgentMemory(tmp_path / "mem", persistent=True)
    mem_disk.write("ns1", key="k", value=99)
    assert (tmp_path / "mem" / "ns1.json").is_file()
    assert AgentMemory(tmp_path / "mem", persistent=True).read("ns1")["state"]["k"] == 99


def test_mcp_logger_console_and_persist(tmp_path: Path):
    import io
    from matformer.interface.mcp.log import MCPLogger
    buf = io.StringIO()
    log_file = tmp_path / "mcp.log"
    logger = MCPLogger(console=True, persist=True, log_path=log_file, stream=buf)
    rpc = FakeRPC()
    proto = MCPProtocol(MatformerMCPBackend(rpc=rpc, memory=AgentMemory(persistent=False)), logger=logger)
    proto.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                          "params": {"name": "server", "arguments": {"action": "status"}}}, source="http:127.0.0.1")
    shell_out = buf.getvalue()
    assert "tool:server" in shell_out
    assert "[http:127.0.0.1]" in shell_out
    assert "→" in shell_out and "✓" in shell_out
    assert "tool:server" in log_file.read_text(encoding="utf-8")


def test_audit_hardening_guards_logs_stale_and_mdat_default(mcp_env):
    rpc, _, backend, proto = mcp_env
    # 1. YAML skeleton cleans lambda defaults and tuples
    import yaml
    defn = backend.call_tool("definition", {"category": "training", "yaml_skeleton": True})
    parsed = yaml.safe_load(defn["yaml_skeleton"])
    assert parsed["training"]["learning_signals"] == ["masked"]
    assert parsed["training"]["betas"] == [0.9, 0.95]

    # 2. Global max_chars guard prevents megabyte payload dumps
    proto.max_output_chars = 400
    rpc.call = lambda m, p=None, **kw: {"big": ["x" * 200 for _ in range(20)], "meta": {"ok": True}}
    res = proto.handle_message({
        "jsonrpc": "2.0", "id": 20, "method": "tools/call",
        "params": {"name": "commands", "arguments": {"action": "call", "method": "runs.get"}},
    })["result"]
    assert res["structuredContent"]["truncated"] is True
    assert "keys" in res["structuredContent"]

    # 3. Projection via select/limit works before the guard
    res_sel = proto.handle_message({
        "jsonrpc": "2.0", "id": 21, "method": "tools/call",
        "params": {"name": "commands", "arguments": {"action": "call", "method": "runs.get", "select": "meta"}},
    })["result"]
    assert res_sel["structuredContent"] == {"ok": True}

    # 4. Log cleaner strips tqdm \r frames and extracts tracebacks
    from matformer.interface.mcp.shaping import clean_terminal_log
    raw_log = "10%|\r20%|\r100%| done\nTraceback (most recent call last):\n  File \"a.py\", line 1\nTypeError: boom\n"
    cleaned = clean_terminal_log(raw_log, errors_only=True)
    assert "10%|" not in cleaned["text"]
    assert "TypeError: boom" in cleaned["text"]

    # 5. mdat.open defaults readonly=True safely when omitted
    seen = {}
    def _cap(m, p=None, **kw):
        seen["method"], seen["params"] = m, p
        return "Opened"
    rpc.call = _cap
    out = backend.call_tool("commands", {"action": "call", "method": "mdat.open", "params": {"path": "/tmp/x"}})
    assert seen["params"]["readonly"] is True
    assert "readonly=True" in out["note"]

    # 6. Stale running run flagging
    from matformer.interface.mcp.shaping import is_stale_heartbeat
    assert is_stale_heartbeat({"status": None}) == (True, None)
    assert is_stale_heartbeat({"status": {"at": "2020-01-01T00:00:00"}})[0] is True


def test_round2_audit_fixes(mcp_env):
    rpc, _, backend, _ = mcp_env
    # 1. [rank0]: prefixed tracebacks preserve locating File/line frames and PyTorch hints
    from matformer.interface.mcp.shaping import clean_terminal_log
    rank_log = "\n".join([
        "step 1 ok",
        "[rank0]: Traceback (most recent call last):",
        '[rank0]:   File "/repo/matformer/tasks/evaluation.py", line 191, in _process_single',
        '[rank0]:     s["confusion"] = torch.zeros(n, n, device=targets.device)',
        "[rank0]:                      ~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
        "[rank0]: TypeError: zeros() invalid args",
        "[rank0]:  * (tuple of ints size, ...)",
    ])
    cleaned = clean_terminal_log(rank_log, errors_only=True)
    assert "evaluation.py" in cleaned["text"]
    assert "line 191" in cleaned["text"]
    assert "TypeError: zeros()" in cleaned["text"]
    assert "tuple of ints size" in cleaned["text"]

    # 2. Finished run in snapshot does NOT raise false-positive stale_heartbeat,
    #    skips full config by default, and flags merged duplicate steps
    def _fake_call(method, params=None, **kw):
        if method == "runs.list":
            return [{"id": "mega_integration/mega", "status": "finished", "elapsed": 73500}]
        if method == "runs.config":
            return {"training/lr": 1e-3, "model/hidden_size": 64, **{f"extra/{i}": i for i in range(100)}}
        if method == "runs.series":
            return {
                "keys": ["train/loss"],
                "series": {"mega_integration/mega": {"train/loss": [[0, 5.6], [1, 5.5]]}},
                "summary": {"mega_integration/mega": {"train/loss": {"last": 5.5, "count": 2}}},
            }
        if method == "runs.metrics":
            return {"train/loss": [[0, 5.6], [0, 5.6], [0, 5.7], [1, 5.5], [1, 5.5], [1, 5.5]]}
        if method == "runs.tasks":
            return []
        if method == "runs.status":
            return {"status": None}
        if method == "jobs.list":
            return []
        return {}

    rpc.call = _fake_call
    sn = backend.call_tool("monitor", {"action": "snapshot", "run": "mega_integration/mega"})
    assert sn["stale_heartbeat"] is False
    assert "config" not in sn
    assert sn["config_total_keys"] == 102
    assert sn["key_params"]["training/lr"] == 1e-3
    assert "duplicate_steps_warning" in sn
    assert "6 raw metric rows for 2 unique steps" in sn["duplicate_steps_warning"]

    sn_full = backend.call_tool("monitor", {"action": "snapshot", "run": "mega_integration/mega", "include_config": True})
    assert "config" in sn_full and len(sn_full["config"]) == 102

    # 3. parse_failure_reason trims on word boundary with ellipsis
    from matformer.interface.server.jobs import _clip_reason
    clipped = _clip_reason("RuntimeError: could not be constructed: optimizer_state_dict mismatch", 48)
    assert clipped.endswith("…")
    assert not clipped.endswith("optimi…")

    # 4. RPCClient prefers project .venv when launched outside a venv
    from matformer.interface.mcp.rpc_client import RPCClient
    py, is_venv = RPCClient()._server_python()
    assert py and is_venv is True


def test_key_templates_and_collapsed_weight_analysis(mcp_env, monkeypatch, tmp_path):
    rpc, _, backend, _ = mcp_env
    # 1. Shared key_templates preserves CheckpointHolder semantics & avoids mangling metric suffixes
    from matformer.utils.key_templates import collapse_key, collapse_metrics, expand_template
    from matformer.loading.checkpoint_holder import CheckpointHolder
    assert CheckpointHolder.expand_template(["layers.N.attn"], 2) == ["layers.0.attn", "layers.1.attn"]
    assert expand_template(["layers.N.attn"], 2) == ["layers.0.attn", "layers.1.attn"]
    assert collapse_key("weights/encoder/blocks/layers/3/attn/o_proj/weight/sparsity_1e-6") == (
        "weights/encoder/blocks/layers/N/attn/o_proj/weight/sparsity_1e-6", "3"
    )
    assert collapse_key("weights/all/top10_share") == ("weights/all/top10_share", None)

    # 2. Collapse multi-layer static_model_analysis summary (live Control & RunDB)
    big_summary = {
        "model/parameters": 82139776,
        "weights/all/rms": 0.0399,
        **{f"weights/encoder/blocks/layers/{i}/attn/o_proj/weight/condition_number": v
           for i, v in enumerate([693.0, 380.0, 492.0, 3948.0])},
        **{f"weights/encoder/blocks/layers/{i}/mlp/gate_proj/weight/rms": 0.039 + i * 0.001
           for i in range(4)},
    }
    collapsed = collapse_metrics(big_summary)
    cn = collapsed["weights/encoder/blocks/layers/N/attn/o_proj/weight/condition_number"]
    assert cn["count"] == 4 and cn["max"] == 3948.0 and cn["argmax"] == "3" and cn["argmin"] == "1"

    # 3. Live jobs(status) deduplicates job dict and compacts control_result summary
    from datetime import datetime
    fresh_ts = datetime.now().isoformat(timespec="seconds")
    def _live_rpc(method, params=None, **kw):
        if method == "jobs.get":
            return dict(rpc.job_state)
        if method == "jobs.list":
            return [{"id": "demo-job-1", "run": "mcp_demo/live", "name": "live", "project": "mcp_demo", "status": "running"}]
        if method == "train.heartbeat":
            return {
                "job": dict(rpc.job_state),
                "heartbeat": {"step": 105, "loss": 5.1, "at": fresh_ts},
                "result": {"step": 105, "result": {"cmd": "task", "task": "live_static", "summary": big_summary}},
                "saved": {}, "control": {},
            }
        if method == "runs.list":
            return [{"id": "mcp_demo/live", "status": "running", "db": "/tmp/x.db"}]
        if method == "runs.status":
            return {"run": "mcp_demo/live", "status": None}
        if method == "runs.config":
            return {"training/lr": 5e-4}
        if method == "runs.series":
            return {"keys": ["train/loss"], "series": {"mcp_demo/live": {"train/loss": [[1, 5.1]]}}, "summary": {}}
        if method == "runs.metrics":
            return {"train/loss": [[1, 5.1]]}
        if method == "runs.tasks":
            return [{"id": 1, "task": "live_static", "step": 105, "summary": big_summary}]
        return {}

    rpc.call = _live_rpc
    st = backend.call_tool("jobs", {"action": "status", "id": "demo-job-1", "metric": "condition_number"})
    assert "job" not in st["heartbeat"]
    cr_sum = st["control_result"]["result"]["summary"]
    assert "weights/encoder/blocks/layers/N/attn/o_proj/weight/condition_number" in cr_sum
    assert cr_sum["weights/encoder/blocks/layers/N/attn/o_proj/weight/condition_number"]["argmax"] == "3"

    # 4. monitor(snapshot) falls back to active matched job's heartbeat -> stale_heartbeat=False
    sn = backend.call_tool("monitor", {"action": "snapshot", "run": "mcp_demo/live"})
    assert sn["stale_heartbeat"] is False
    assert sn["live_status"]["source"] == "job:demo-job-1"

    # 5. monitor(tasks) supports metric filter + collapse
    mt = backend.call_tool("monitor", {"action": "tasks", "run": "mcp_demo/live", "last_only": True, "metric": "condition_number"})
    assert mt["tasks"][0]["summary"]["weights/encoder/blocks/layers/N/attn/o_proj/weight/condition_number"]["max"] == 3948.0

    # 6. Server jobs root prefers MATFORMER_ASSETS over .matformer_server
    from matformer.utils import matformer_assets
    from matformer.interface.server.jobs import default_jobs_root
    monkeypatch.setenv("MATFORMER_ASSETS", str(tmp_path))
    matformer_assets.reload()
    assert default_jobs_root() == tmp_path / "server" / "jobs"
    matformer_assets.reload()


def test_http_chatgpt_compliance_wellknown_405_cors_and_path_token(mcp_env):
    _, _, _, proto = mcp_env
    token = "path-auth-secret"
    srv = build_http_server(proto, host="127.0.0.1", port=0, auth_token=token, allow_remote_origin=True)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # 1. Unauthenticated /.well-known/* returns 404 (not 401)
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/.well-known/oauth-protected-resource", timeout=5)
        assert exc.value.code == 404

        # 2. GET /mcp returns 405 Method Not Allowed with Allow header
        req_get = urllib.request.Request(
            f"http://127.0.0.1:{port}/mcp/{token}",
            headers={"Accept": "text/event-stream"},
            method="GET",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req_get, timeout=5)
        assert exc.value.code == 405
        assert "POST" in (exc.value.headers.get("Allow") or "")

        # 3. OPTIONS CORS preflight returns 204
        req_opt = urllib.request.Request(
            f"http://127.0.0.1:{port}/mcp",
            headers={"Origin": "https://chatgpt.com"},
            method="OPTIONS",
        )
        with urllib.request.urlopen(req_opt, timeout=5) as resp:
            assert resp.status == 204
            assert resp.headers.get("Access-Control-Allow-Origin") == "https://chatgpt.com"

        # 4. Path-token URL /mcp/<token> works for initialize and returns Mcp-Session-Id & MCP-Protocol-Version
        req_init = urllib.request.Request(
            f"http://127.0.0.1:{port}/mcp/{token}",
            data=json.dumps({
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2025-06-18"},
            }).encode(),
            headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
            method="POST",
        )
        with urllib.request.urlopen(req_init, timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Mcp-Session-Id")
            assert resp.headers.get("MCP-Protocol-Version") == "2025-06-18"
            body = json.loads(resp.read().decode("utf-8"))
        assert body["result"]["serverInfo"]["title"] == "Matformer"
        assert "tasks" not in body["result"]["capabilities"]

        # 5. Full ChatGPT openai-mcp 2026-07-28 stateless discover over HTTP with matching header
        req_disc = urllib.request.Request(
            f"http://127.0.0.1:{port}/mcp/{token}",
            data=json.dumps({
                "jsonrpc": "2.0", "id": 1, "method": "server/discover",
                "params": {
                    "_meta": {
                        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                        "io.modelcontextprotocol/clientInfo": {"name": "openai-mcp", "version": "1.0.0"},
                        "io.modelcontextprotocol/clientCapabilities": {},
                    }
                },
            }).encode(),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                "MCP-Protocol-Version": "2026-07-28",
                "Mcp-Method": "server/discover",
            },
            method="POST",
        )
        with urllib.request.urlopen(req_disc, timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("MCP-Protocol-Version") == "2026-07-28"
            assert not resp.headers.get("Mcp-Session-Id")
            disc_body = json.loads(resp.read().decode("utf-8"))
        assert disc_body["result"]["resultType"] == "complete"
        assert "2026-07-28" in disc_body["result"]["supportedVersions"]
        assert disc_body["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["title"] == "Matformer"
    finally:
        srv.shutdown()
        srv.server_close()


def test_multimodal_plots_table_graph_and_uncapped_max_chars(mcp_env):
    import base64
    from matformer.utils.presentations.table import Table
    from matformer.utils.presentations.viz_objects import Graph, Plot, PlotSeries

    rpc, _, _, proto = mcp_env

    # 1. monitor(action='plot') renders viz_objects.Plot into a real PNG image block
    rpc.call = lambda m, p=None, **kw: {
        "keys": ["train/loss"],
        "series": {"p/r1": {"train/loss": [[0, 3.0], [50, 1.5], [100, 0.8]]}},
        "summary": {"p/r1": {"train/loss": {"last": 0.8, "min": 0.8, "max": 3.0}}},
        "x_axis": "step",
    }
    res_plot = proto.handle_message({
        "jsonrpc": "2.0", "id": 30, "method": "tools/call",
        "params": {"name": "monitor", "arguments": {"action": "plot", "run": "p/r1", "metric": "train/loss"}},
    })["result"]
    assert res_plot["isError"] is False
    img_blocks = [b for b in res_plot["content"] if b.get("type") == "image"]
    assert len(img_blocks) == 1
    assert img_blocks[0]["mimeType"] == "image/png"
    assert base64.b64decode(img_blocks[0]["data"]).startswith(b"\x89PNG")

    # 2. Nested Plot wire payload (e.g. store.reduce) renders PNG & omits raw points unless render_plots=false
    p = Plot(kind="scatter", title="PCA", x_label="PC1", y_label="PC2")
    p.series.append(PlotSeries(name="cls0", x=[0.0, 1.0], y=[1.0, 2.0]))
    rpc.call = lambda m, params=None, **kw: {
        "plot": p.asdict(), "reduction_id": "pca-1",
        "points": [{"id": 0, "x": 0.0, "y": 1.0}], "coords": [[0.0, 1.0]],
    }
    res_red = proto.handle_message({
        "jsonrpc": "2.0", "id": 31, "method": "tools/call",
        "params": {"name": "commands", "arguments": {"action": "call", "method": "store.reduce"}},
    })["result"]
    assert any(b.get("type") == "image" for b in res_red["content"])
    assert "points" not in res_red["structuredContent"]

    res_raw = proto.handle_message({
        "jsonrpc": "2.0", "id": 32, "method": "tools/call",
        "params": {"name": "commands", "arguments": {
            "action": "call", "method": "store.reduce", "render_plots": False, "max_chars": 0,
        }},
    })["result"]
    assert not any(b.get("type") == "image" for b in res_raw["content"])
    assert "points" in res_raw["structuredContent"]

    # 3. Table wire payload renders aligned text and respects max_chars=0 to remove truncation
    tbl = Table(["id", "text"], [[i, f"row-{i}-" + "x" * 60] for i in range(40)])
    rpc.call = lambda m, params=None, **kw: tbl.asdict()
    proto.max_output_chars = 400
    res_tbl_cap = proto.handle_message({
        "jsonrpc": "2.0", "id": 33, "method": "tools/call",
        "params": {"name": "commands", "arguments": {"action": "call", "method": "mdat.peek"}},
    })["result"]
    assert "showing" in res_tbl_cap["content"][0]["text"]
    assert "max_chars=0" in res_tbl_cap["content"][0]["text"]

    res_tbl_full = proto.handle_message({
        "jsonrpc": "2.0", "id": 34, "method": "tools/call",
        "params": {"name": "commands", "arguments": {"action": "call", "method": "mdat.peek", "max_chars": 0}},
    })["result"]
    assert "row-39-" in res_tbl_full["content"][0]["text"]

    # 4. Graph wire payload renders DOT
    g = Graph(title="flow")
    g.add_node("a", "Input")
    g.add_node("b", "Output")
    g.add_edge("a", "b", "proj")
    rpc.call = lambda m, params=None, **kw: g.asdict()
    res_g = proto.handle_message({
        "jsonrpc": "2.0", "id": 35, "method": "tools/call",
        "params": {"name": "commands", "arguments": {"action": "call", "method": "graph.show"}},
    })["result"]
    assert "digraph" in res_g["content"][0]["text"] and "->" in res_g["content"][0]["text"]


def test_rundb_annotations_and_mcp_monitor_integration(tmp_path: Path, mcp_env):
    from matformer.logging.run_db import RunDB, SPECIAL_ANNOTATION_TYPES

    # 1. Real SQLite RunDB annotations CRUD & filtering
    db_path = tmp_path / "proj.db"
    with RunDB(db_path) as store:
        rid = store.start_run({"project": "proj", "name": "run1", "version": 1, "started": "2026-12-11T00:00:00"})
        a1 = store.add_annotation(
            rid, "Baseline SwiGLU run with Muon", kind="before_training",
            author="matteo", author_kind="human", tags=["baseline"],
        )
        a2 = store.add_annotation(
            rid, "Lowered lr from 5e-4 to 2e-4 after norm spike", kind="intervention",
            author="watcher-1", author_kind="agent", step=120, epoch=0,
        )
        a3 = store.add_annotation(
            rid, "Converged cleanly at val_loss=2.14", kind="after_training",
            author=None, author_kind="program",
        )
        assert set(SPECIAL_ANNOTATION_TYPES) == {"before_training", "after_training", "intervention", "anomaly"}
        assert a1["step"] is None and a1["tags"] == ["baseline"]
        assert a2["step"] == 120 and a2["epoch"] == 0 and a2["author_kind"] == "agent"
        assert a3["author"] is None
        assert store.annotation_count(rid) == 3
        assert len(store.annotations(rid, kind="intervention")) == 1
        assert len(store.annotations(rid, author_kind="human")) == 1
        assert len(store.annotations(rid, step_min=100, step_max=150)) == 1

        with pytest.raises(ValueError):
            store.add_annotation(rid, "bad", author_kind="robot")

        assert store.delete_annotation(a2["id"], ref=rid) is True
        assert store.annotation_count(rid) == 2

        # Cascade delete when run is removed
        assert store.delete_run(rid) is True
        assert store.con.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 0

    # 2. MCP monitor annotate / annotations / snapshot / delete_annotation
    rpc, _, backend, _ = mcp_env
    saved = []
    def _ann_rpc(method, params=None, **kw):
        params = dict(params or {})
        if method == "runs.annotate":
            row = {"id": len(saved) + 1, **params}
            saved.append(row)
            return row
        if method == "runs.annotations":
            return list(saved)
        if method == "runs.delete_annotation":
            saved[:] = [x for x in saved if x["id"] != params["annotation_id"]]
            return {"removed": True}
        if method == "runs.list":
            return [{"id": "proj/run1", "status": "finished", "annotations": len(saved)}]
        if method == "runs.config":
            return {"training/lr": 5e-4}
        if method == "runs.series":
            return {"keys": ["train/loss"], "series": {"proj/run1": {"train/loss": [[0, 2.0]]}}, "summary": {}}
        if method == "runs.metrics":
            return {"train/loss": [[0, 2.0]]}
        if method == "runs.tasks":
            return []
        if method == "runs.status":
            return {"status": None}
        if method == "jobs.list":
            return []
        return {}

    rpc.call = _ann_rpc
    created = backend.call_tool("monitor", {
        "action": "annotate", "run": "proj/run1", "kind": "before_training",
        "text": "Testing warmup length", "author": "mystery-entity",
    })
    assert created["author_kind"] == "agent" and created["author"] == "mystery-entity"

    listed = backend.call_tool("monitor", {"action": "annotations", "run": "proj/run1"})
    assert listed["count"] == 1

    snap = backend.call_tool("monitor", {"action": "snapshot", "run": "proj/run1"})
    assert snap["annotations"]["total"] == 1
    assert snap["annotations"]["items"][0]["kind"] == "before_training"

    deleted = backend.call_tool("monitor", {"action": "delete_annotation", "run": "proj/run1", "annotation_id": 1})
    assert deleted["removed"] is True


def test_luna_audit_shaping_select_and_train_preflight(mcp_env):
    rpc, _, _, proto = mcp_env

    # 1. Auto-collapse large flat 'summary' dicts from standalone task.run (unless max_chars=0)
    big_summary = {
        "weights/lm_head/weight/rms": 0.045,
        **{f"weights/encoder/blocks/layers/{i}/attn/o_proj/weight/condition_number": 100.0 + i * 50.0 for i in range(6)},
        **{f"weights/encoder/blocks/layers/{i}/mlp/gate_proj/weight/rms": 0.03 + i * 0.002 for i in range(6)},
        **{f"weights/encoder/blocks/layers/{i}/attn/q_proj/weight/spectral_norm": 1.5 + i * 0.1 for i in range(6)},
        **{f"weights/encoder/blocks/layers/{i}/attn/k_proj/weight/spectral_norm": 1.2 + i * 0.1 for i in range(6)},
        **{f"weights/encoder/blocks/layers/{i}/attn/v_proj/weight/spectral_norm": 1.1 + i * 0.1 for i in range(6)},
        **{f"weights/encoder/blocks/layers/{i}/mlp/up_proj/weight/rms": 0.04 + i * 0.001 for i in range(6)},
        **{f"weights/encoder/blocks/layers/{i}/mlp/down_proj/weight/rms": 0.05 + i * 0.001 for i in range(6)},
    }
    assert len(big_summary) > 40
    rpc.call = lambda m, p=None, **kw: {"summary": big_summary, "text": "x" * 10000}
    res = proto.handle_message({
        "jsonrpc": "2.0", "id": 50, "method": "tools/call",
        "params": {"name": "commands", "arguments": {"action": "call", "method": "task.run"}},
    })["result"]
    sc = res["structuredContent"]
    assert sc["summary_collapsed"] is True
    assert "weights/encoder/blocks/layers/N/attn/o_proj/weight/condition_number" in sc["summary"]
    assert sc["summary"]["weights/encoder/blocks/layers/N/attn/o_proj/weight/condition_number"]["argmax"] == "5"
    assert "omitted" in sc["text"]

    # max_chars=0 keeps raw uncollapsed summary and full text
    res_raw = proto.handle_message({
        "jsonrpc": "2.0", "id": 51, "method": "tools/call",
        "params": {"name": "commands", "arguments": {"action": "call", "method": "task.run", "max_chars": 0}},
    })["result"]
    assert "summary_collapsed" not in res_raw["structuredContent"]
    assert len(res_raw["structuredContent"]["summary"]) == len(big_summary)

    # 2. Comma-separated select="accuracy,train_accuracy,margin" works ergonomically like fields=[...]
    rpc.call = lambda m, p=None, **kw: {"accuracy": 0.85, "train_accuracy": 0.99, "margin": 1.2, "extra": [1, 2, 3]}
    res_sel = proto.handle_message({
        "jsonrpc": "2.0", "id": 52, "method": "tools/call",
        "params": {"name": "commands", "arguments": {
            "action": "call", "method": "store.linear_probe", "select": "accuracy,train_accuracy,margin",
        }},
    })["result"]
    assert res_sel["structuredContent"] == {"accuracy": 0.85, "train_accuracy": 0.99, "margin": 1.2}

    # 3. Fail-fast config path validation in submit_training before queueing
    from matformer.interface.server import jobs
    with pytest.raises(FileNotFoundError, match="Training config not found"):
        jobs.submit_training({"config": ["does_not_exist_12345.yaml"], "name": "bad", "project": "test"})


def test_shared_servers_module_mcp_tool_and_configure_cli(tmp_path, monkeypatch, mcp_env):
    import os
    import subprocess
    import sys
    from matformer.interface.server import fleet as srv_mod
    from matformer.utils import matformer_assets

    _, _, backend, _ = mcp_env
    assets_dir = tmp_path / "mf_assets"
    assets_dir.mkdir()
    monkeypatch.setenv("MATFORMER_ASSETS", str(assets_dir))
    matformer_assets.reload()
    try:
        assert srv_mod.servers_file() == assets_dir / "preferences" / "servers.json"
        assert srv_mod.gui_preferences_file() == assets_dir / "preferences" / "gui_preferences.json"

        # GUI prefs never leak "servers" key
        srv_mod.save_gui_preferences({"theme": "classic", "servers": [{"name": "leak"}]})
        prefs = srv_mod.load_gui_preferences()
        assert prefs == {"theme": "classic"}

        # Self-discoverable MCP servers tool works without RPC calls
        help_doc = backend.call_tool("servers", {"action": "help"})
        assert "actions" in help_doc and "install" in help_doc["actions"]
        assert "spawn" in help_doc["actions"]

        saved = backend.call_tool("servers", {
            "action": "save",
            "name": "gpu-box",
            "params": {
                "address": "alice@gpu.example.org",
                "auth_mode": "ssh_key",
                "key_path": "~/.ssh/id_ed25519",
                "remote_port": 8766,
                "root": "~/matformer",
                "assets": "~/matformer_assets",
                "role": "cluster",
            },
        })
        assert saved["saved"] is True
        assert saved["server"]["cluster"] is True
        assert saved["server"]["ssh"]["host"] == "alice@gpu.example.org"
        assert srv_mod.servers_file().is_file()

        listed = backend.call_tool("servers", {"action": "list"})
        assert [s["name"] for s in listed["servers"]] == ["gpu-box"]

        fetched = backend.call_tool("servers", {"action": "get", "name": "gpu-box"})
        assert fetched["ssh"]["remote_port"] == 8766

        # Build install & sync steps cleanly from shared module
        rsync_steps = srv_mod.build_install_steps("gpu-box", method="rsync", create_venv=True)
        assert len(rsync_steps) == 3
        assert any("rsync" in cmd[0] for _lbl, cmd in rsync_steps)
        git_sync_steps = srv_mod.build_sync_steps("gpu-box", method="git")
        assert len(git_sync_steps) == 1
        assert "git" in git_sync_steps[0][1][-1]

        # Duplicate / blocked instance detection prevents double spawning unless force_respawn=True
        monkeypatch.setattr(
            srv_mod, "server_status",
            lambda *a, **kw: {
                "name": "local", "kind": "local", "host": "127.0.0.1", "port": 8765,
                "state": "blocked", "running": False, "blocked": True,
                "pid": 42424, "pids": [{"pid": 42424, "port": 8765, "cmd": "python -m matformer.interface.server"}],
                "version": None,
            },
        )
        res_blocked = backend.call_tool("servers", {"action": "spawn"})
        assert res_blocked["blocked"] is True
        assert res_blocked["started"] is False
        assert "force_respawn" in res_blocked["hint"]

        # Configure CLI servers subcommand operates on the same servers.json
        env = {**os.environ, "MATFORMER_ASSETS": str(assets_dir)}
        r_add = subprocess.run(
            [sys.executable, "configure", "servers", "add", "direct-box",
             "--address", "127.0.0.1:9123", "--auth", "direct"],
            capture_output=True, text=True, check=True, env=env,
        )
        assert "Saved server 'direct-box'" in r_add.stdout

        r_list = subprocess.run(
            [sys.executable, "configure", "servers", "list"],
            capture_output=True, text=True, check=True, env=env,
        )
        assert "gpu-box" in r_list.stdout and "direct-box" in r_list.stdout

        # Connect MCP client to direct-box (no auto-start)
        conn = backend.call_tool("servers", {
            "action": "connect", "name": "direct-box", "params": {"auto_start": False},
        })
        assert conn["connected"] is True and conn["port"] == 9123

        deleted = backend.call_tool("servers", {"action": "delete", "name": "gpu-box"})
        assert deleted["deleted"] is True
        assert [s["name"] for s in srv_mod.list_servers()] == ["direct-box"]
    finally:
        monkeypatch.delenv("MATFORMER_ASSETS", raising=False)
        matformer_assets.reload()


def test_host_wide_duplicate_detection_and_port_fallback(monkeypatch):
    import socket
    from matformer.interface.server import fleet as srv_mod

    # 1. Host-wide detection: a local server running on a random non-8765 port is detected
    #    by server_status('local') and spawn_server('local') refuses to spawn a duplicate.
    monkeypatch.setattr(
        srv_mod, "find_local_server_processes",
        lambda port=None: [{"pid": 51515, "port": 49123, "cmd": "python -m matformer.interface.server --port 49123"}],
    )
    monkeypatch.setattr(
        srv_mod, "probe_rpc",
        lambda host, port, api_key="", timeout=2.0: ({"pid": 51515, "branch": "main"} if port == 49123 else None),
    )
    spawn_called = []
    monkeypatch.setattr(srv_mod, "spawn_local_process", lambda **kw: spawn_called.append(kw))

    st = srv_mod.server_status("local")
    assert st["state"] == "running"
    assert st["running"] is True
    assert st["port"] == 49123
    assert st["pid"] == 51515

    res = srv_mod.spawn_server("local", force_respawn=False)
    assert res["already_running"] is True
    assert res["started"] is False
    assert res["port"] == 49123
    assert spawn_called == []

    # 2. pick_bind_port falls back to an OS-assigned free port when preferred port is occupied
    blocker = socket.socket()
    blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    busy_port = blocker.getsockname()[1]
    try:
        chosen = srv_mod.pick_bind_port("127.0.0.1", busy_port)
        assert chosen != busy_port and chosen > 0
    finally:
        blocker.close()


