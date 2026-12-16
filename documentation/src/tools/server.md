---
title: Server
short_description: The Matformer RPC server, remote connections, and unified job queue.
sources:
  - matformer/interface/server/__init__.py
  - matformer/interface/server/core.py
  - matformer/interface/server/jobs/__init__.py
---
# Server

Matformer is designed so that the same operations work identically whether you sit at a Python prompt, run the CLI, click through the GUI, or drive experiments from an agent through the [[intro/agents_mcp | MCP server]]. The piece that ties all of those frontends together is the **Matformer server**.

## Protocol and command namespaces

The server is a lightweight asynchronous TCP server speaking line-delimited JSON (NDJSON-RPC). Every action it exposes comes from the [[components/registry#commands-and-gui-panel-registries | commands registry]]: any `MatformerCommands` class decorated with `@registry.register_commands(namespace)` is automatically discovered and published as dotted `<namespace>.<method>` endpoints (see [[tools/commands | Commands]] for the full auto-generated reference). Heavy calls run on worker threads so the event loop stays responsive and can push streaming progress events, tokens, tables, and plots back to connected clients.

On localhost, the server needs no configuration; when exposed beyond loopback or over a tunnel, per-connection API key authentication gates the connection on the first message with zero per-call overhead. From Python inside the same process, the same command surface can also be called directly without opening a socket.

## Local and remote workflows

A common research setup is running your editor, GUI, or MCP client on a laptop while the GPUs live on a lab workstation or an HPC cluster. Matformer's remote layer manages server profiles, automatic SSH tunneling, reconnection, and remote synchronization so a client with no PyTorch or GPU installed can control a remote Matformer server transparently, inspecting datasets, launching trainings, monitoring `RunDB` metrics, and even rendering remote [[components/plugins#commands-and-gui-panels | plugin GUI panels]].

## The unified job queue

Long-running work, training runs (with [[components/configuration#sweeps | sweeps]] expanding into one queued job per point), offline tasks, activation collection, and heavy data preprocessing, is managed through a single **job queue** abstraction.

Every job declares its required resources (such as GPU count or specific devices), owns an isolated process, log, and [[training/control | Control]] mailbox, and streams status updates to clients without caring *where* it will run. Depending on the machine configuration or request options, the same job is dispatched either to the local standalone GPU queue or to a [[tools/cluster | SLURM cluster]]. Interactive model sessions loaded on the server also register a resource reservation on the queue so background jobs do not collide with a GPU currently held by an interactive session.
