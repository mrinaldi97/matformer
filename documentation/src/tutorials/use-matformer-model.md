---
title: Use a Matformer model with HuggingFace
short_description: Load HF checkpoints into Matformer, fine-tune them, wrap Matformer checkpoints for transformers, and publish to the Hub.
sources:
  - matformer/loading/huggingface_integration.py
  - matformer/loading/huggingface_publish.py
  - matformer/loading/huggingface_holder.py
---
# Use a Matformer model with HuggingFace

Matformer speaks HuggingFace in both directions: you can pull any supported HuggingFace checkpoint into Matformer for fine-tuning or interpretability, and you can publish any Matformer checkpoint back to the Hub so `transformers` users can load it with `AutoModel*.from_pretrained(..., trust_remote_code=True)`.

## 1. Load a HuggingFace model into Matformer

Prefix the repository ID with `hf://` (a local HF folder works the same way):

```python
import torch
from matformer.matformer_wrapper import load_model

result = load_model(
    path="hf://sapienzanlp/Minerva-350M-base-v1.0",
    map_location="cuda",
    dtype=torch.bfloat16,
    inference=True,
)
model, configs = result["model"], result["configs"]
print("missing:", result["missing"], "unexpected:", result["unexpected"])
```

The [[loading/checkpoint-holder | HuggingFaceCheckpointHolder]] converts `config.json` into a standard `MatformerConfigs` tree via its YAML adapter, streams the weights into Matformer's stable names, and attaches the tokenizer and chat template. From that moment on, it behaves identically to a native Matformer model, sockets, plugins, `VirtualModel`, and `ParameterEditor` all work out of the box.

## 2. Fine-tune from a HuggingFace checkpoint

Point `model.base_model` at the `hf://` URI in YAML so the trainer inherits the architecture and tokenizer automatically, then swap the model type or mount plugins on top:

```yaml
model:
  type: classification
  base_model: "hf://sapienzanlp/Minerva-350M-base-v1.0"
  num_classes: 3
  pooling_type: mean

data:
  - name: train
    type: lazy
    data_root: data/sentiment.jsonl
    file_format: jsonl
    text_column: text
    label_column: label
    task: sentence-level
    precompute_len: true

training:
  ref_data: train
  project_name: hf_finetune
  run_name: minerva_cls
  learning_signals: [sequence_classification]
  optimizer: adamw
  lr: 2e-5
  max_epochs: 3
  freeze: ["backbone"]
  unfreeze: ["plugin:classification"]
```

Drop `freeze`/`unfreeze` to fine-tune the full backbone instead of only the classification head.

## 3. Publish a Matformer checkpoint to HuggingFace

You do not even need to load the model onto a GPU to export a trained checkpoint: `huggingface_publish` reads the `.ckpt` directly on CPU, deduplicates tied weights into `model.safetensors`, strips training sections from `matformer.yaml`, writes `config.json` with `auto_map`, generates `modeling_matformer.py`, and copies the tokenizer and `chat_template.jinja`:

```bash
# Build a local dual-loadable folder first to inspect it
python3 -m matformer.loading.huggingface_publish \
    --checkpoint latest://hf_finetune/minerva_cls \
    --out out/minerva-cls-hf

# Or push straight to the HuggingFace Hub
python3 -m matformer.loading.huggingface_publish \
    --checkpoint latest://hf_finetune/minerva_cls \
    --repo_id my-org/minerva-cls
```

If you already have a `MatformerPreTrainedModel` shell in Python, `model.save_pretrained("out/my-model")` writes the exact same layout.

## 4. Load a published Matformer model from `transformers`

Anyone with `matformer` installed can now load the published repo directly through the `transformers` API:

```python
from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained(
    "my-org/minerva-cls",
    trust_remote_code=True,
)
```

Or import the shell directly when working locally:

```python
from matformer.loading.huggingface_integration import MatformerForCausalLM

lm = MatformerForCausalLM.from_pretrained("org/my-matformer-lm", device="cuda")
tok = lm.get_tokenizer()
out = lm.generate(input_ids=tok("Hello", return_tensors="pt")["input_ids"].to("cuda"), max_new_tokens=32)
```

And if you later load that same Hub repo back into Matformer via `load_model("hf://my-org/minerva-cls")`, Matformer recognizes `model_type: "matformer"` and reads `matformer.yaml` + `model.safetensors` natively without going through an adapter. Remember that if your model uses custom modules from `$PLUGIN_ASSETS`, those `.py` files are not bundled into the Hub repo and must be installed or placed in the consumer's `extra_plugins` folder.
