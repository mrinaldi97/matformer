# Skill: HuggingFace Loading, Adapters & Publishing (SCOP1 / SCOP4)

Pointer guide for loading HuggingFace models into Matformer, adding missing adapters, and publishing Matformer checkpoints back to HuggingFace format.

## Docs to Read First
- `docs(action="read", path="loading/pretrained-models")`
- `docs(action="read", path="loading/checkpoint-holder")`
- `docs(action="read", path="loading/huggingface")`
- `docs(action="read", path="tutorials/use-matformer-model")`

## Loading & Fine-Tuning HF Models
- Prefix repo IDs with `hf://` (e.g. `hf://Qwen/Qwen3-0.6B`, `hf://sapienzanlp/Minerva-350M-base-v1.0`); `modelscope://`, `gguf://`, `sae://`, and `latest://project/run` work through the same `make_holder` path.
- **Before loading an unfamiliar architecture:** check `matformer/loading/adapters/huggingface/*.yaml` or call `convert_adapter_prompt(model_id="org/model")`. See `agents/model_load/agents.md` if an adapter must be written.
- **Fine-tuning in YAML:** set `model.base_model: "hf://..."` so the trainer inherits model + tokenizer configs via `HuggingFaceCheckpointHolder`; use `training.freeze: ["backbone"]` + `training.unfreeze: ["plugin:classification"]` for head-only training.

## Publishing Back to HuggingFace & Caveats
- **CPU-only CLI export / Hub push (no GPU or model instantiation needed):**
  `python3 -m matformer.loading.huggingface_publish --checkpoint latest://proj/run (--out dir/ | --repo_id org/repo)`
- **From a loaded `MatformerPreTrainedModel` shell:** `model.save_pretrained(dir)` writes a dual-loadable repo (`model.safetensors`, `matformer.yaml`, `config.json` with `model_type: "matformer"` and `auto_map`, `modeling_matformer.py`, plus tokenizer & `chat_template.jinja`).
- **Caveats:**
  - `device_map` is ignored (no model parallelism) — pass `device="cuda"` or `.to()`. Default dtype is `torch.bfloat16`.
  - Consumers using `AutoModel*.from_pretrained(..., trust_remote_code=True)` need `matformer` installed (or `MATFORMER_ROOT` set).
  - Custom modules under `$MATFORMER_ASSETS/extra_plugins/` are **NOT** bundled into published HF repos (and training/data/task/weights sections are stripped from `matformer.yaml`).
  - `MatformerForCausalLM.generate()` does not support beam search, KV-cache kwargs, or padded `attention_mask` (warns and drops them).
