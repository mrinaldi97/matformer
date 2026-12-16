"""CLI entrypoint for the Matformer MCP server.

Usage:
    python -m matformer.interface.mcp                          # Streamable HTTP on 127.0.0.1:3000/mcp
    python -m matformer.interface.mcp --port 1234              # Custom port
    python -m matformer.interface.mcp --stdio                  # MCP stdio transport (Claude/Cursor/etc.)
    python -m matformer.interface.mcp --tunnel                 # Cloudflare tunnel + safe Bearer token
    python -m matformer.interface.mcp --persistent-memory      # Persist agent memory under $MATFORMER_ASSETS
    python -m matformer.interface.mcp --persist-logs           # Persist request logs under $MATFORMER_ASSETS/logs/mcp.log
    python -m matformer.interface.mcp --disable-log            # Disable live formatted shell logging
    python -m matformer.interface.mcp --standalone '<json>'    # Fast one-shot tool call (reuses local MCP if up)
    python -m matformer.interface.mcp --no-welcome-prompt      # Omit agents_new.md welcome instructions
"""
from __future__ import annotations

import argparse
import json
import secrets
import shlex
import signal
import sys
from typing import Any, Optional

from matformer.interface.mcp.log import MCPLogger
from matformer.interface.mcp.memory import AgentMemory
from matformer.interface.mcp.protocol import MCPProtocol, serve_http, serve_stdio, try_http_call
from matformer.interface.mcp.rpc_client import RPCClient
from matformer.interface.mcp.tools import MatformerMCPBackend


def _parse_standalone(raw: str, rest: list[str]) -> Optional[dict[str, Any]]:
    parts = [p.strip() for p in ([raw] + list(rest)) if p and p.strip()]
    if not parts:
        return None
    if len(parts) == 1 and parts[0].startswith("{"):
        obj = json.loads(parts[0])
        if "jsonrpc" in obj:
            return obj
        tool = obj.get("tool") or obj.get("name")
        args = obj.get("arguments") or obj.get("args") or {
            k: v for k, v in obj.items() if k not in ("tool", "name", "arguments", "args")
        }
        return {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": tool, "arguments": args}}
    tokens = shlex.split(parts[0]) if len(parts) == 1 else parts
    tool = tokens[0]
    args: dict[str, Any] = {}
    for tok in tokens[1:]:
        if "=" not in tok:
            raise ValueError(f"Expected key=value in standalone mode, got '{tok}'")
        k, _, v = tok.partition("=")
        try:
            args[k] = json.loads(v)
        except json.JSONDecodeError:
            args[k] = v
    return {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": tool, "arguments": args}}


def _run_standalone(protocol: MCPProtocol, raw: str, rest: list[str],
                    host: str, port: int, token: Optional[str]) -> int:
    req = _parse_standalone(raw, rest)
    if req is None:
        overview: dict[str, Any] = {
            "tools": [{"name": t["name"], "description": t["description"]}
                      for t in protocol.backend.tools_schema()],
        }
        instr = protocol.backend.instructions()
        if instr:
            overview["instructions"] = instr
        print(json.dumps(overview, indent=2, ensure_ascii=False))
        return 0

    resp = try_http_call(port, req, host=host, token=token, timeout=120.0)
    if resp is None:
        resp = protocol.handle_message(req, source="standalone")

    if isinstance(resp, dict) and "error" in resp:
        print(json.dumps(resp["error"], indent=2, ensure_ascii=False), file=sys.stderr)
        return 1
    result = (resp or {}).get("result", resp)
    if isinstance(result, dict) and isinstance(result.get("content"), list):
        for item in result["content"]:
            if item.get("type") == "text":
                print(item["text"])
        return 1 if result.get("isError") else 0
    print(json.dumps(result, indent=2, default=str, ensure_ascii=False))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="matformer-mcp", description="Matformer MCP server")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=3000, help="HTTP port (default: 3000)")
    parser.add_argument("--stdio", action="store_true", help="Serve MCP over stdin/stdout")
    parser.add_argument("--tunnel", action="store_true", help="Expose via Cloudflare Quick Tunnel with auth token")
    parser.add_argument("--token", default=None, help="Optional Bearer auth token for HTTP mode")
    parser.add_argument("--standalone", nargs="?", const="", default=None,
                        help="One-shot CLI mode: JSON payload or tool name (prints output and exits)")
    parser.add_argument("--no-welcome-prompt", action="store_true",
                        help="Do not include agents_new.md in initialize/standalone output")
    parser.add_argument("--persistent-memory", action="store_true",
                        help="Persist agent memory to $MATFORMER_ASSETS/agent_memory (default: in-memory)")
    parser.add_argument("--persist-logs", action="store_true",
                        help="Also write MCP request logs to $MATFORMER_ASSETS/logs/mcp.log")
    parser.add_argument("--disable-log", action="store_true",
                        help="Disable live formatted request logs in the MCP shell")
    parser.add_argument("--max-output-chars", type=int, default=32_000,
                        help="Default max chars per tool response before structured truncation (0 = unlimited)")
    parser.add_argument("--rpc-host", default=None, help="Matformer RPC server host override")
    parser.add_argument("--rpc-port", type=int, default=None, help="Matformer RPC server port override")
    parser.add_argument("--server", default=None,
                        help="Configured server name (from preferences/servers.json) to connect to on startup")
    args, extra = parser.parse_known_args(argv)

    is_standalone = args.standalone is not None
    console_log = (not args.disable_log) and (not is_standalone)
    logger = MCPLogger(console=console_log, persist=args.persist_logs) if (console_log or args.persist_logs) else None

    rpc = RPCClient(host=args.rpc_host, port=args.rpc_port)
    if args.server:
        rpc.use_server(args.server)
    memory = AgentMemory(persistent=args.persistent_memory)
    backend = MatformerMCPBackend(rpc=rpc, memory=memory, include_welcome=not args.no_welcome_prompt)
    protocol = MCPProtocol(backend, logger=logger, max_output_chars=args.max_output_chars)

    if is_standalone:
        return _run_standalone(protocol, args.standalone, extra, args.host, args.port, args.token)

    if args.stdio:
        serve_stdio(protocol)
        return 0

    auth_token = args.token or (secrets.token_urlsafe(32) if args.tunnel else None)
    tunnel = None
    mem_desc = f"persistent ({memory.root})" if memory.persistent else "ephemeral (in-memory; pass --persistent-memory to save)"
    log_desc = ("shell" if console_log else "shell:off") + (f" + file ({logger.log_path})" if (logger and logger.persist) else "")

    if args.tunnel:
        from matformer.interface.mcp.tunnel import CloudflareTunnel
        tunnel = CloudflareTunnel(port=args.port, host=args.host)
        public_url = tunnel.start()
        mcp_url = f"{public_url}/mcp"
        print("\n=== Matformer MCP Tunnel Ready ===", flush=True)
        print(f"MCP Endpoint : {mcp_url}", flush=True)
        print(f"Auth Header  : Authorization: Bearer {auth_token}", flush=True)
        print(f"Path URL     : {mcp_url}/{auth_token}   (ChatGPT / no-header clients)", flush=True)
        print(f"Query URL    : {mcp_url}?token={auth_token}", flush=True)
        print(f"Memory       : {mem_desc}", flush=True)
        print(f"Logging      : {log_desc}", flush=True)
        print("Client JSON  :", json.dumps({
            "mcpServers": {
                "matformer": {
                    "url": mcp_url,
                    "headers": {"Authorization": f"Bearer {auth_token}"},
                }
            }
        }, indent=2), flush=True)
        print("==================================\n", flush=True)
    else:
        print(f"matformer-mcp listening on http://{args.host}:{args.port}/mcp", flush=True)
        print(f"  memory : {mem_desc}", flush=True)
        print(f"  logging: {log_desc}", flush=True)
        if auth_token:
            print(f"  auth   : Authorization: Bearer {auth_token}", flush=True)

    def _on_term(_sig, _frame):
        if tunnel is not None:
            tunnel.stop()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _on_term)
    try:
        serve_http(protocol, host=args.host, port=args.port,
                   auth_token=auth_token, allow_remote_origin=bool(args.tunnel))
    except KeyboardInterrupt:
        pass
    finally:
        if tunnel is not None:
            tunnel.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
