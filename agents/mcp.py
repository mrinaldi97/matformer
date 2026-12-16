#!/usr/bin/env python3
"""Matformer MCP launcher.

    ./agents/mcp.py                                        # Streamable HTTP on :3000/mcp
    ./agents/mcp.py --port 1234                            # Custom port
    ./agents/mcp.py --stdio                                # MCP stdio transport
    ./agents/mcp.py --tunnel                               # Cloudflare tunnel + auth token
    ./agents/mcp.py --standalone '{"tool":"registry","arguments":{"action":"categories"}}'
    ./agents/mcp.py --standalone --no-welcome-prompt ""    # List tools without welcome prompt
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO = str(Path(__file__).resolve().parents[1])
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from matformer.interface.mcp.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
