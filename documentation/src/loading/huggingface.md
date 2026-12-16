---
title: HuggingFace integration
short_description: Wrap Matformer models in the transformers PreTrainedModel API and publish dual-loadable repositories to the HuggingFace Hub.
sources:
  - matformer/loading/huggingface_integration.py
  - matformer/loading/huggingface_publish.py
tutorial: use-matformer-model
---
# HuggingFace integration

> [!TIP]
> Looking to **load an existing HuggingFace model into Matformer** (e.g. `hf://Qwen/Qwen3-0.6B`)? That is covered in [[loading/pretrained-models | Loading pre-trained models]] and [[loading/checkpoint-holder | CheckpointHolder & adapters]]. This page covers the opposite direction: exposing a Matformer model through the `transformers` API and publishing checkpoints to the HuggingFace Hub.

When you finish training or adapting a model in Matformer, you often want collaborators, or downstream evaluation harnesses written for HuggingFace `transformers`, to load it with standard `from_pretrained(...)` calls without rewriting their code, while still keeping the repository natively loadable by Matformer itself.

## The `PreTrainedModel` shell

[[file:matformer/loading/huggingface_integration.py | matformer/loading/huggingface_integration.py]] wraps any [[components/wrapper | MatformerModelWrapper]] inside a standard `transformers.PreTrainedModel` subclass (`MatformerPreTrainedModel`). Under the hood, `from_pretrained` delegates to `load_model`, every `forward()` converts `(input_ids, attention_mask)` into a [[components/tensors | TensorDC]] (`PaddedTensor` when padding is present, `NormalTensor` otherwise) and forwards through the wrapper, and outputs return standard `transformers` model output objects.

Five task classes are provided (and registered with `AutoModel*` via `register_matformer()`):

| Class | Role |
|-------|------|
| `MatformerModel` | Base encoder/decoder returning hidden states (`BaseModelOutputWithPast`) |
| `MatformerForCausalLM` | Causal language model with shifted cross-entropy loss and `generate()` |
| `MatformerForMaskedLM` | Masked language model (`MaskedLMOutput`) |
| `MatformerForSequenceClassification` | Sequence-level classification using Matformer's [[components/plugins | ClassificationPlugin]] |
| `MatformerForTokenClassification` | Token-level classification |

```python
from matformer.loading.huggingface_integration import MatformerForSequenceClassification

model = MatformerForSequenceClassification.from_pretrained(
    "org/my-matformer-checkpoint",
    num_labels=7,
    pooling_type="mean",
    device="cuda",
)
```

You can also wrap an already-loaded `MatformerModelWrapper` directly with `MatformerForCausalLM.from_matformer(wrapper)`.

A few differences from native `transformers` models are worth keeping in mind:

* `device_map` is accepted for API compatibility but does not shard across GPUs (Matformer does not implement model parallelism); pass `device="cuda"` or call `.to(...)`.
* The default dtype is `torch.bfloat16` (including when `dtype="auto"`).
* When loading a non-classification checkpoint with `MatformerForSequenceClassification` or `MatformerForTokenClassification`, `_apply_task` switches the model variant to Matformer's `classification` model and mounts `ClassificationPlugin` automatically.
* `MatformerForCausalLM.generate()` delegates to Matformer's native `generate` implementation (sampling controls, streaming callbacks, and `output_scores` work; beam search and padded `attention_mask` during generation are not used).

## Saving and publishing to the HuggingFace Hub

There are two ways to produce a self-contained, dual-loadable HuggingFace repository:

1. **From a loaded shell**: `model.save_pretrained("out/my-model")` exports the deduplicated CPU `stable_state_dict()` to `model.safetensors`, writes `matformer.yaml` (stripping training-only sections like `data`, `training`, `validation`, `task`, and `weights`), writes `config.json` with `model_type: "matformer"` and `auto_map`, generates the tiny `modeling_matformer.py` shim, and saves the tokenizer.
2. **Directly from a checkpoint on disk (no GPU required)**: [[file:matformer/loading/huggingface_publish.py | huggingface_publish.py]] reads any checkpoint via `make_holder` straight on CPU, deduplicates tied weights, auto-detects the task type (`causal`, `masked`, `sequence`, or `token`), copies tokenizer files and `chat_template.jinja`, generates a `README.md`, and either writes a local folder (`build_hub_payload`) or uploads directly to the Hub (`push_to_hub`):

```bash
python3 -m matformer.loading.huggingface_publish \
    --checkpoint latest://my_project/my_run \
    --repo_id my-org/my-matformer-model
```

The resulting repository works in both worlds:

* **In Matformer**: `load_model("hf://my-org/my-matformer-model")` sees `model_type: "matformer"` in `config.json`, bypasses HF adapters, and loads `matformer.yaml` + `model.safetensors` natively through `MatformerCheckpointHolder`.
* **In `transformers`**: `AutoModelForCausalLM.from_pretrained("my-org/my-matformer-model", trust_remote_code=True)` executes the `modeling_matformer.py` shim, which imports the shell classes from the installed `matformer` package (or `MATFORMER_ROOT`).

> [!NOTE]
> Neither `save_pretrained` nor `build_hub_payload` bundles custom Python files from `$PLUGIN_ASSETS` (`MATFORMER_ASSETS/extra_plugins`) into the Hub repository. If your published model relies on custom registered modules or plugins referenced in `matformer.yaml`, make sure those modules are installed or present in the consumer's `extra_plugins` folder.
