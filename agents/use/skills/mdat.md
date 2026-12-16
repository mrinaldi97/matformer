# Skill: MDAT Datasets & Containers (SCOP1)

Pointer guide for inspecting, building, linking, pretokenizing, and creating views on MDAT datasets via MCP.

## Docs to Read First (if needed)
- `docs(action="read", path="data/mdat")`
- `docs(action="read", path="data/mdat-tutorial-text-corpus")`
- `docs(action="read", path="data/mdat-tutorial-labels-multimodal")`

## Safety & Conventions
- **Read-only by default via MCP:** `commands(action="call", method="mdat.open", params={"path": "..."})` automatically sets `readonly=True` unless you explicitly pass `readonly=False` (or `create=True`).
- **Shared server state:** Only one MDAT container is open at a time on the RPC server — always call `mdat.close` when finished inspecting.
- **Discovery without spam:** `mdat` has 70+ commands; filter with `commands(action="list", namespace="mdat", query="view"|"strat"|"peek"|"pretok")` and `commands(action="inspect", method="mdat.<cmd>")`.

## Common Flows
- **Inspect a container/dataset:** `mdat.open` → `mdat.summary` / `mdat.check` / `mdat.peek` → `mdat.close`.
- **Long CPU operations (ingest, pretokenize, distributed precompute, export):** Use `mdat.start` (queues an abortable background CPU job visible in `jobs`) or the guided `wizard(action="list", category="mdat")` workflows (`mdat_prepare`, `mdat_pretokenize`, `mdat_view`, `mdat_link`).
- **Use in training YAML:** Check `definition(category="data", variant="mdat", yaml_skeleton=True)` (`type: mdat`, `mdat_view`, `mdat_strategy`, `iteration_modality: chunked_tokens`).
