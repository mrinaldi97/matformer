"""Matformer Model Context Protocol (MCP) server.

Zero extra dependencies; thin translation layer over Matformer's NDJSON-RPC server,
AST registry, documentation, wizards, job queue (exposed as MCP Tasks), Control
mailbox, RunDB telemetry, and an optional persistent agent memory store.
"""
from matformer.interface.mcp.log import MCPLogger
from matformer.interface.mcp.memory import AgentMemory
from matformer.interface.mcp.protocol import MCPProtocol, serve_http, serve_stdio
from matformer.interface.mcp.rpc_client import RPCClient
from matformer.interface.mcp.tools import MatformerMCPBackend

__all__ = [
    "AgentMemory",
    "MCPLogger",
    "MCPProtocol",
    "MatformerMCPBackend",
    "RPCClient",
    "serve_http",
    "serve_stdio",
]
