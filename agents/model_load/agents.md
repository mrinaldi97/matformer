# Scope IV: Adding Support for a Pre-trained Model (SCOP4)

Workflow for verifying or adding Matformer compatibility for an external (typically HuggingFace) model architecture.

## Docs to Read First
- `docs(action="read", path="loading/checkpoint-holder")`
- `docs(action="read", path="loading/pretrained-models")`
- `agents/code_style.md` (if any core library extension is required)

## Step-by-Step Procedure

1. **Check existing adapters first:**
   - Inspect `matformer/loading/adapters/huggingface/*.yaml`. The adapter filename matches HuggingFace `config.json`'s `"model_type"` exactly (e.g., `qwen3.yaml`, `llama.yaml`, `gemma3_text.yaml`, `modernbert.yaml`).
   - If the YAML already exists, test loading via `load_model(path="hf://<org>/<repo>", ...)` and check `missing` / `unexpected` keys!

2. **Generate model-specific conversion instructions:**
   - Via MCP tool: `convert_adapter_prompt(model_id="<org>/<repo>")`
   - Or standalone from terminal:
     ```bash
     ./agents/mcp.py --standalone --no-welcome-prompt '{"tool":"convert_adapter_prompt","arguments":{"model_id":"<org>/<repo>"}}'
     ```
   - This inspects the target repo's `config.json` and weight index and returns the exact checklist and template.

3. **Write the minimal YAML adapter (`matformer/loading/adapters/huggingface/<model_type>.yaml`):**
   - **Identical to an existing family?** Use a one-line alias file: `alias: mistral` (with built-in cycle detection).
   - **Config conversion:** Use `defaults:`, `<section>_mapping:` (dotted paths supported, including `text_config.*`), and `derived:` (Python expressions evaluated over `source_config`).
   - **Weight mapping:** Use `weight_mapping:` with `N` as a whole dot-separated segment for layer indices (`"encoder.blocks.layers.N.attn.q_proj.weight": "model.layers.N.self_attn.q_proj.weight"`). Use `source_key_aliases:` (e.g. `["model.", "transformer."]`) for optional prefixes.
   - **Weight transforms:** Use `weight_transforms:` with `einx` ops (`op: rearrange`, `pattern: ...`, `axes: ...`, optional `stack: true`), or omit `pattern` to call a plain `torch` op (`exp`, `sqrt`, ...). Multiple outputs from one tensor unbind along axis 0.
   - **Never** hardcode architecture-specific `if model_type == ...` branches in Python! If a genuinely new neural primitive is required (new norm style, activation, sequence mixer, or RoPE scaling), follow `agents/develop/agents.md` and `agents/code_style.md` to add it cleanly via `MatformerRegistry` and `ModelConfig`/`LayerConfig`.

4. **Verify parity:**
   - Check `missing == set()` and `unexpected == []` from `load_model(...)`.
   - Run numerical forward-pass parity tests against the reference HuggingFace `transformers` model (logits max abs diff & cosine similarity on both padded and unpadded batches, plus generation/chat template if causal).
   - Check `tests/` for existing HuggingFace parity test suites and add the new model family.
