"""Zero-dependency MCP protocol engine (JSON-RPC 2.0 + Streamable HTTP/SSE + stdio).

Fully compliant with MCP Streamable HTTP (2025-11-25, 2025-06-18, 2025-03-26, 2024-11-05):
strict JSON Schema tool definitions, version-aware capabilities, session/protocol headers,
CORS preflight, path/query/Bearer auth, chunked request bodies, multimodal image blocks,
and job-backed MCP Tasks.
"""
from __future__ import annotations

import hmac
import json
import secrets
import sys
import threading
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional

from matformer.interface.mcp.log import MCPLogger
from matformer.interface.mcp.shaping import DEFAULT_MAX_OUTPUT_CHARS, format_tool_response
from matformer.interface.mcp.tools import MatformerMCPBackend

SUPPORTED_VERSIONS = ("2026-07-28", "2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
MODERN_VERSION = "2026-07-28"
DEFAULT_VERSION = "2025-11-25"
SERVER_INFO = {
    "name": "matformer",
    "title": "Matformer",
    "version": "0.1.0",
    "description": "Matformer deep learning and mechanistic interpretability workbench",
}


def _meta_protocol_version(msg: Any) -> Optional[str]:
    if not isinstance(msg, dict):
        return None
    params = msg.get("params")
    if isinstance(params, dict):
        meta = params.get("_meta")
        if isinstance(meta, dict):
            ver = meta.get("io.modelcontextprotocol/protocolVersion")
            if isinstance(ver, str) and ver.strip():
                return ver.strip()
    return None


def _jsonrpc_ok(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_err(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


class MCPProtocol:
    """Stateless-capable JSON-RPC 2.0 dispatcher for MCP."""

    def __init__(self, backend: Optional[MatformerMCPBackend] = None,
                 logger: Optional[MCPLogger] = None,
                 max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS):
        self.backend = backend or MatformerMCPBackend()
        self.logger = logger
        self.max_output_chars = int(max_output_chars)

    def _capabilities(self, protocol_version: str = DEFAULT_VERSION) -> dict[str, Any]:
        if protocol_version >= MODERN_VERSION:
            return {
                "tools": {"listChanged": False},
                "resources": {"listChanged": False},
                "prompts": {"listChanged": False},
            }
        caps: dict[str, Any] = {
            "tools": {"listChanged": False},
            "resources": {"subscribe": False, "listChanged": False},
            "prompts": {"listChanged": False},
        }
        if protocol_version == "2025-11-25":
            caps["tasks"] = {
                "list": {},
                "cancel": {},
                "requests": {"tools": {"call": {}}},
            }
        return caps

    def _server_info(self, protocol_version: str = DEFAULT_VERSION) -> dict[str, Any]:
        info: dict[str, Any] = {"name": SERVER_INFO["name"], "version": SERVER_INFO["version"]}
        if protocol_version >= "2025-06-18":
            info["title"] = SERVER_INFO["title"]
        if protocol_version >= "2025-11-25":
            info["description"] = SERVER_INFO["description"]
        return info

    def _stamp_modern(self, result: Any, protocol_version: str) -> Any:
        """Attach required MCP 2026-07-28 resultType + _meta.serverInfo to every modern result."""
        if protocol_version < MODERN_VERSION or not isinstance(result, dict):
            return result
        out = dict(result)
        out.setdefault("resultType", "complete")
        meta = dict(out.get("_meta") or {})
        meta.setdefault("io.modelcontextprotocol/serverInfo", self._server_info(protocol_version))
        out["_meta"] = meta
        return out

    def handle_message(
        self,
        msg: Any,
        *,
        emit_notification: Optional[Callable[[dict[str, Any]], None]] = None,
        source: str = "local",
        protocol_version: str = DEFAULT_VERSION,
    ) -> Optional[dict[str, Any]]:
        """Process one JSON-RPC message. Returns response dict, or None for notifications."""
        started_kind = self.logger.request_start(source, msg) if self.logger else None

        def _finish(resp: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
            if self.logger and started_kind is not None:
                self.logger.request_end(source, started_kind[1], started_kind[0], resp)
            return resp

        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return _finish(_jsonrpc_err(None, -32600, "Invalid Request: expected JSON-RPC 2.0 object"))

        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}
        is_notification = "id" not in msg

        if not isinstance(method, str):
            return _finish(None if is_notification else _jsonrpc_err(req_id, -32600, "Missing method"))

        if method.startswith("notifications/"):
            return _finish(None)

        meta_ver = _meta_protocol_version(msg)
        if meta_ver is not None:
            if meta_ver not in SUPPORTED_VERSIONS:
                return _finish(None if is_notification else _jsonrpc_err(
                    req_id,
                    -32001,
                    f"Unsupported protocol version '{meta_ver}'",
                    {"supportedVersions": list(SUPPORTED_VERSIONS)},
                ))
            effective_ver = meta_ver
        elif method == "server/discover":
            effective_ver = MODERN_VERSION
        else:
            effective_ver = protocol_version

        try:
            result = self._dispatch(
                method, params, emit_notification=emit_notification, protocol_version=effective_ver,
            )
            result = self._stamp_modern(result, effective_ver)
            return _finish(None if is_notification else _jsonrpc_ok(req_id, result))
        except KeyError as exc:
            return _finish(None if is_notification else _jsonrpc_err(req_id, -32601, f"Method not found: {exc}"))
        except (ValueError, TypeError) as exc:
            return _finish(None if is_notification else _jsonrpc_err(req_id, -32602, str(exc)))
        except Exception as exc:
            return _finish(None if is_notification else _jsonrpc_err(req_id, -32000, f"{type(exc).__name__}: {exc}"))

    def _dispatch(self, method: str, params: dict[str, Any],
                  emit_notification: Optional[Callable[[dict[str, Any]], None]] = None,
                  protocol_version: str = DEFAULT_VERSION) -> Any:
        if method == "initialize":
            req_ver = params.get("protocolVersion")
            legacy_versions = tuple(v for v in SUPPORTED_VERSIONS if v < MODERN_VERSION)
            ver = req_ver if req_ver in legacy_versions else DEFAULT_VERSION
            out: dict[str, Any] = {
                "protocolVersion": ver,
                "capabilities": self._capabilities(ver),
                "serverInfo": self._server_info(ver),
            }
            instr = self.backend.instructions()
            if instr:
                out["instructions"] = instr
            return out

        if method == "server/discover":
            out = {
                "resultType": "complete",
                "supportedVersions": list(SUPPORTED_VERSIONS),
                "capabilities": self._capabilities(MODERN_VERSION),
                "_meta": {"io.modelcontextprotocol/serverInfo": self._server_info(MODERN_VERSION)},
            }
            instr = self.backend.instructions()
            if instr:
                out["instructions"] = instr
            return out

        if method == "ping":
            return {}

        if method == "tools/list":
            return {"tools": self.backend.tools_schema(protocol_version=protocol_version)}

        if method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if not name:
                raise ValueError("tools/call requires 'name'")
            if params.get("task") is not None:
                return self.backend.create_task(name, arguments)

            meta = params.get("_meta") or {}
            progress_token = meta.get("progressToken") or meta.get("progress_token")
            progress_cb = None
            if progress_token is not None and emit_notification is not None:
                def progress_cb(progress: float, total: Optional[float], message: str) -> None:
                    p_obj: dict[str, Any] = {
                        "progressToken": progress_token,
                        "progress": progress,
                        "message": message,
                    }
                    if total is not None:
                        p_obj["total"] = total
                    emit_notification({
                        "jsonrpc": "2.0",
                        "method": "notifications/progress",
                        "params": p_obj,
                    })

            try:
                call_args = dict(arguments)
                req_max = call_args.pop("max_chars", None)
                render_plots = True if call_args.get("render_plots") is None else bool(call_args.pop("render_plots"))
                cap = self.max_output_chars if req_max is None else int(req_max)
                raw = self.backend.call_tool(name, call_args, progress_cb=progress_cb)
                content, structured = format_tool_response(
                    raw,
                    max_chars=cap,
                    render_plots=render_plots,
                    allowed_roots=self.backend._allowed_roots(),
                )
                out: dict[str, Any] = {"content": content, "isError": False}
                if structured is not None and protocol_version >= "2025-06-18":
                    out["structuredContent"] = structured
                return out
            except Exception as exc:
                return {
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                    "isError": True,
                }

        if method == "resources/list":
            return {"resources": self.backend.list_resources()}
        if method == "resources/templates/list":
            return {"resourceTemplates": self.backend.list_resource_templates()}
        if method == "resources/read":
            uri = params.get("uri")
            if not uri:
                raise ValueError("resources/read requires 'uri'")
            return {"contents": [self.backend.read_resource(uri)]}

        if method == "prompts/list":
            return {"prompts": self.backend.list_prompts()}
        if method == "prompts/get":
            pname = params.get("name")
            if not pname:
                raise ValueError("prompts/get requires 'name'")
            return self.backend.get_prompt(pname, params.get("arguments"))

        if method == "tasks/get":
            return self.backend.get_task(params["taskId"])
        if method == "tasks/list":
            return self.backend.list_tasks()
        if method == "tasks/cancel":
            return self.backend.cancel_task(params["taskId"])
        if method == "tasks/result":
            return self.backend.task_result(params["taskId"])
        if method == "tasks/update":
            return self.backend.update_task(params["taskId"], params.get("input") or params)

        raise KeyError(method)


# ── stdio transport ────────────────────────────────────────────────────────────

def serve_stdio(protocol: MCPProtocol) -> None:
    """Line-delimited JSON-RPC over stdin/stdout (MCP stdio transport)."""
    write_lock = threading.Lock()
    negotiated = [DEFAULT_VERSION]

    def _emit(payload: dict[str, Any]) -> None:
        line = json.dumps(payload, default=str, ensure_ascii=False) + "\n"
        with write_lock:
            sys.stdout.write(line)
            sys.stdout.flush()

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError as exc:
            _emit(_jsonrpc_err(None, -32700, f"Parse error: {exc}"))
            continue
        resp = protocol.handle_message(msg, emit_notification=_emit, source="stdio",
                                       protocol_version=negotiated[0])
        if isinstance(msg, dict) and msg.get("method") == "initialize" and isinstance(resp, dict):
            ver = (resp.get("result") or {}).get("protocolVersion")
            if isinstance(ver, str):
                negotiated[0] = ver
        if resp is not None:
            _emit(resp)


# ── Streamable HTTP transport (with SSE progress, CORS & Bearer/query/path auth) ──

def _origin_allowed(origin: Optional[str], allow_remote: bool) -> bool:
    if not origin or allow_remote:
        return True
    parsed = urllib.parse.urlparse(origin)
    return parsed.hostname in ("127.0.0.1", "localhost", "::1")


def _parse_route_and_token(raw_path: str) -> tuple[str, Optional[str]]:
    """Return (canonical_route, optional_path_token).

    Accepts `/mcp` as well as `/mcp/<token>` so clients without custom-header support
    (such as ChatGPT custom connectors) can authenticate cleanly via the URL path.
    """
    route = urllib.parse.urlparse(raw_path).path.rstrip("/") or "/"
    if route.startswith("/mcp/") and route.count("/") == 2:
        _, _, tok = route.partition("/mcp/")
        if tok:
            return "/mcp", urllib.parse.unquote(tok)
    return route, None


def _read_http_body(headers, rfile) -> bytes:
    te = (headers.get("Transfer-Encoding") or "").lower()
    if "chunked" in te:
        chunks = []
        while True:
            line = rfile.readline().strip()
            if not line:
                break
            size = int(line.split(b";", 1)[0], 16)
            if size == 0:
                while rfile.readline().strip():
                    pass
                break
            chunks.append(rfile.read(size))
            rfile.readline()
        return b"".join(chunks)
    length = int(headers.get("Content-Length") or "0")
    return rfile.read(length) if length > 0 else b""


def build_http_server(
    protocol: MCPProtocol,
    host: str = "127.0.0.1",
    port: int = 3000,
    auth_token: Optional[str] = None,
    allow_remote_origin: bool = False,
) -> ThreadingHTTPServer:
    """Build a Streamable HTTP MCP server on /mcp (plus /api/status health check)."""
    sessions: dict[str, str] = {}   # session_id -> negotiated protocol_version

    class MCPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            pass

        def _source(self) -> str:
            cf_ip = (self.headers.get("CF-Connecting-IP") or "").strip()
            if cf_ip:
                return f"cf:{cf_ip}"
            xff = (self.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
            if xff:
                return f"http:{xff}"
            return f"http:{self.client_address[0]}"

        def _cors_headers(self) -> dict[str, str]:
            origin = self.headers.get("Origin")
            if not origin or not _origin_allowed(origin, allow_remote_origin):
                return {}
            return {
                "Access-Control-Allow-Origin": origin,
                "Vary": "Origin",
                "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
                "Access-Control-Allow-Headers": (
                    "Content-Type, Accept, Authorization, Mcp-Session-Id, "
                    "MCP-Protocol-Version, Mcp-Method, Mcp-Name, Last-Event-ID"
                ),
                "Access-Control-Expose-Headers": "Mcp-Session-Id, MCP-Protocol-Version",
            }

        def _authorized(self, path_token: Optional[str] = None) -> bool:
            if not auth_token:
                return True
            header = self.headers.get("Authorization", "")
            if header.startswith("Bearer "):
                return hmac.compare_digest(header[7:].strip(), auth_token)
            if path_token and hmac.compare_digest(path_token, auth_token):
                return True
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            tok = (qs.get("token") or [""])[0]
            return bool(tok) and hmac.compare_digest(tok, auth_token)

        def _session_protocol_version(self) -> str:
            hdr = (self.headers.get("MCP-Protocol-Version") or "").strip()
            if hdr in SUPPORTED_VERSIONS:
                return hdr
            sid = self.headers.get("Mcp-Session-Id")
            if sid and sid in sessions:
                return sessions[sid]
            return DEFAULT_VERSION

        def _send_empty(self, code: int, extra_headers: Optional[dict[str, str]] = None) -> None:
            self.send_response(code)
            self.send_header("Content-Length", "0")
            for k, v in {**self._cors_headers(), **(extra_headers or {})}.items():
                self.send_header(k, v)
            self.end_headers()

        def _send_json(self, code: int, body: Any, extra_headers: Optional[dict[str, str]] = None) -> None:
            data = json.dumps(body, default=str, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            for k, v in {**self._cors_headers(), **(extra_headers or {})}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _log_http(self, method: str, route: str, status: int, note: str = "") -> None:
            if protocol.logger is not None:
                protocol.logger.http_event(self._source(), method, route, int(status), note)

        def do_OPTIONS(self) -> None:
            route, _ = _parse_route_and_token(self.path)
            if not _origin_allowed(self.headers.get("Origin"), allow_remote_origin):
                self._log_http("OPTIONS", route, HTTPStatus.FORBIDDEN, "origin rejected")
                return self._send_empty(HTTPStatus.FORBIDDEN)
            self._log_http("OPTIONS", route, HTTPStatus.NO_CONTENT)
            self._send_empty(HTTPStatus.NO_CONTENT, {"Access-Control-Max-Age": "600"})

        def do_GET(self) -> None:
            route, path_token = _parse_route_and_token(self.path)
            # Unauthenticated OAuth discovery probes (ChatGPT/MCP clients) expect 404 when no OAuth is configured.
            if route.startswith("/.well-known/"):
                self._log_http("GET", route, HTTPStatus.NOT_FOUND)
                return self._send_empty(HTTPStatus.NOT_FOUND)
            if not _origin_allowed(self.headers.get("Origin"), allow_remote_origin):
                self._log_http("GET", route, HTTPStatus.FORBIDDEN, "origin rejected")
                return self._send_json(HTTPStatus.FORBIDDEN, {"error": "Origin not allowed"})
            if not self._authorized(path_token):
                self._log_http("GET", route, HTTPStatus.UNAUTHORIZED, "auth rejected")
                return self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
            if route == "/api/status":
                self._log_http("GET", route, HTTPStatus.OK)
                return self._send_json(HTTPStatus.OK, {
                    "status": "online", "server": SERVER_INFO,
                    "mcp_versions": list(SUPPORTED_VERSIONS),
                    "matformer_rpc": protocol.backend.rpc.address,
                    "memory": protocol.backend.memory.info(),
                })
            accept = self.headers.get("Accept") or ""
            # MCP Streamable HTTP spec: GET /mcp MUST either open text/event-stream or return 405.
            if route == "/mcp" or (route == "/" and "text/event-stream" in accept):
                self._log_http("GET", route, HTTPStatus.METHOD_NOT_ALLOWED, "no standalone SSE stream")
                return self._send_empty(HTTPStatus.METHOD_NOT_ALLOWED, {"Allow": "POST, DELETE, OPTIONS"})
            if route == "/":
                self._log_http("GET", route, HTTPStatus.OK)
                return self._send_json(HTTPStatus.OK, {
                    "status": "online", "endpoint": "/mcp", "server": SERVER_INFO,
                })
            self._log_http("GET", route, HTTPStatus.NOT_FOUND)
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_DELETE(self) -> None:
            route, path_token = _parse_route_and_token(self.path)
            if not _origin_allowed(self.headers.get("Origin"), allow_remote_origin):
                self._log_http("DELETE", route, HTTPStatus.FORBIDDEN, "origin rejected")
                return self._send_json(HTTPStatus.FORBIDDEN, {"error": "Origin not allowed"})
            if not self._authorized(path_token):
                self._log_http("DELETE", route, HTTPStatus.UNAUTHORIZED, "auth rejected")
                return self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
            sid = self.headers.get("Mcp-Session-Id")
            if sid:
                sessions.pop(sid, None)
            self._log_http("DELETE", route, HTTPStatus.NO_CONTENT, "session closed" if sid else "")
            self._send_empty(HTTPStatus.NO_CONTENT)

        def do_POST(self) -> None:
            route, path_token = _parse_route_and_token(self.path)
            if route not in ("/", "/mcp"):
                self._log_http("POST", route, HTTPStatus.NOT_FOUND)
                return self._send_json(HTTPStatus.NOT_FOUND, {"error": "Use POST /mcp"})
            if not _origin_allowed(self.headers.get("Origin"), allow_remote_origin):
                self._log_http("POST", route, HTTPStatus.FORBIDDEN, "origin rejected")
                return self._send_json(HTTPStatus.FORBIDDEN, {"error": "Origin not allowed"})
            if not self._authorized(path_token):
                self._log_http("POST", route, HTTPStatus.UNAUTHORIZED, "auth rejected")
                return self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})

            raw = _read_http_body(self.headers, self.rfile)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._log_http("POST", route, HTTPStatus.BAD_REQUEST, "invalid JSON")
                return self._send_json(HTTPStatus.BAD_REQUEST, _jsonrpc_err(None, -32700, f"Parse error: {exc}"))

            source = self._source()
            messages = payload if isinstance(payload, list) else [payload]
            accept = self.headers.get("Accept") or ""
            wants_sse = "text/event-stream" in accept
            sse_only = wants_sse and "application/json" not in accept
            has_progress = any(
                isinstance(m, dict)
                and isinstance(m.get("params"), dict)
                and isinstance(m["params"].get("_meta"), dict)
                and (m["params"]["_meta"].get("progressToken") or m["params"]["_meta"].get("progress_token"))
                for m in messages
            )

            hdr_ver = (self.headers.get("MCP-Protocol-Version") or "").strip()
            msg_meta_ver = next((v for m in messages if (v := _meta_protocol_version(m))), None)
            if hdr_ver and msg_meta_ver and hdr_ver != msg_meta_ver:
                self._log_http("POST", route, HTTPStatus.BAD_REQUEST, "protocol version header mismatch")
                return self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    _jsonrpc_err(None, -32020, f"Header mismatch: MCP-Protocol-Version '{hdr_ver}' != _meta '{msg_meta_ver}'"),
                )

            proto_ver = msg_meta_ver or (
                MODERN_VERSION if any(isinstance(m, dict) and m.get("method") == "server/discover" for m in messages)
                else self._session_protocol_version()
            )
            extra_headers: dict[str, str] = {"MCP-Protocol-Version": proto_ver}
            init_msg = next((m for m in messages if isinstance(m, dict) and m.get("method") == "initialize"), None)

            if (wants_sse and has_progress or sse_only) and len(messages) == 1:
                if init_msg is not None:
                    req_ver = (init_msg.get("params") or {}).get("protocolVersion")
                    proto_ver = req_ver if req_ver in SUPPORTED_VERSIONS else DEFAULT_VERSION
                    sid = secrets.token_urlsafe(24)
                    sessions[sid] = proto_ver
                    extra_headers["Mcp-Session-Id"] = sid
                    extra_headers["MCP-Protocol-Version"] = proto_ver

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                for k, v in {**self._cors_headers(), **extra_headers}.items():
                    self.send_header(k, v)
                self.end_headers()

                sse_lock = threading.Lock()
                event_id = [0]

                def _send_sse(obj: dict[str, Any]) -> None:
                    with sse_lock:
                        event_id[0] += 1
                        chunk = f"id: {event_id[0]}\nevent: message\ndata: {json.dumps(obj, default=str, ensure_ascii=False)}\n\n"
                        try:
                            self.wfile.write(chunk.encode("utf-8"))
                            self.wfile.flush()
                        except OSError:
                            pass

                resp = protocol.handle_message(
                    messages[0], emit_notification=_send_sse, source=source, protocol_version=proto_ver,
                )
                if resp is not None:
                    _send_sse(resp)
                self.close_connection = True
                return

            responses = []
            for m in messages:
                r = protocol.handle_message(m, source=source, protocol_version=proto_ver)
                if isinstance(m, dict) and m.get("method") == "initialize" and isinstance(r, dict):
                    neg = (r.get("result") or {}).get("protocolVersion") or DEFAULT_VERSION
                    sid = secrets.token_urlsafe(24)
                    sessions[sid] = neg
                    extra_headers["Mcp-Session-Id"] = sid
                    extra_headers["MCP-Protocol-Version"] = neg
                    proto_ver = neg
                if r is not None:
                    responses.append(r)

            if not responses:
                return self._send_empty(HTTPStatus.ACCEPTED, extra_headers=extra_headers)
            body = responses if isinstance(payload, list) else responses[0]
            self._send_json(HTTPStatus.OK, body, extra_headers=extra_headers)

    return ThreadingHTTPServer((host, int(port)), MCPHandler)


def serve_http(protocol: MCPProtocol, host: str = "127.0.0.1", port: int = 3000,
               auth_token: Optional[str] = None, allow_remote_origin: bool = False) -> None:
    srv = build_http_server(protocol, host=host, port=port,
                            auth_token=auth_token, allow_remote_origin=allow_remote_origin)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()


def try_http_call(port: int, payload: dict[str, Any], host: str = "127.0.0.1",
                  token: Optional[str] = None, timeout: float = 120.0) -> Optional[dict[str, Any]]:
    """Forward a JSON-RPC request to a running local MCP HTTP server; returns None if not up."""
    url = f"http://{host}:{port}/mcp"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
