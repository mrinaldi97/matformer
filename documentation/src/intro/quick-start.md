---
title: Quick start
collapse_sections: true
---

# Quick start

For more advanced examples, you should check out the [[tutorials/index | tutorials]] page, however here you can find very simple use cases to immediately start.

## Launch the GUI
Despite the GUI is still in development, many options are already nicely accessed and implemented. You can immediately have fun just by typing:

```bash
./launch_matformer_gui
```
Don't worry if you don't plan to execute the models directly on your computer: the GUI will allow you to set up and launch a remote Matformer instance on your favourite server.

## Launch a task
[[MatformerTask | Tasks]] can be used for any evaluation/analysis/interpretability scenario, as explained in their documentation page. 
To launch them without using the [[GUI]] you can use the entry point run_task.py
```bash
python3 run_task.py --model hf://Qwen/Qwen3-0.6B --cfg my_task.yaml
```
Launches a task defined in the my_task.yaml file. 
The run_task entry point support [[commands/cli_entry_points | more advanced options]], such as the possibility to run [[sweeps]]. A nice way to immediately get started with Matformer is to launch an interactive session with a generative model: 
```bash
python3 run_task.py --model hf://Qwen/Qwen3-0.6B --task generation -i
```
The -i flag indeed launches a nice interactive console, while the --task flag allow to choose a registered task, that is instantiated with the default configuration. All the parameters can be changed at runtime, using the /set and /show command of the interactive session. Ask the interactive session itself with the /help commands for the many possible options.

## Load a model

In the typical Matformer workflow, you will rarely be required to load a model directly in Python because [[MatformerTask | MatfomerTask]] can be used to exactly define what you want to do with a model (generate text? annotate a dataset? perform an interpretability analysis) or, even simpler, you can launch an automatic [[tools/wizards | Wizard]]. However, it is good to know how to get a model loaded also directly in Python, useful for example if you are experimenting with a Jupyter notebook.

```python
from matformer.matformer_wrapper import load_model 
model_path="/home/user/models/a_matformer_checkpoint.ckpt" # For a local model
model_path="hf://Qwen/Qwen3-0.6B" # Prepend hf:// to load an HuggingFace model
model_dict=load_model(path=model_path,map_location='cuda', dtype=torch.bfloat16, inference=True)
model=model_dict['model']
configs=model_dict['configs']
```

You will find the desired model, already inside the [[MatformerWrapper | MatfomerWrapper]] in the "model" variable, and a [[MatformerConfigs]] configuration tree in the "configs" variable.

If you

```python
print(configs.model)
print(model)
```

If the model has an associated tokenizer (typical for [[registry:model.language_model | language models]]), the model object will have its tokenizer ready to be used in `model.tokenizer`

```python
tokens=torch.Tensor(model.tokenizer.encode("Hello world!")['input_ids']).to(torch.int32)
output=model(tokens)
```

You now have the model's output for this simple prompt in the "output" variable! Careful, any Matformer model will always output a [[TensorDC]] object. If you want to access the underlying torch tensor, write `output.tensor`

```python
output.shape
>> torch.Size([1, 3, 151936]) # Batch size 1, Sequence length 3, Vocab size 151936 (Qwen3)
output.tensor[0][2]
>> tensor([6.4688, 4.7812, 4.7812,  ..., 0.4688, 0.4688, 0.4688], device='cuda:0',dtype=torch.bfloat16) # The output!
```

Autoregressive language models expose a nice "generate" methods that autoregressively generate text:

```python
tokens=torch.Tensor(model.tokenizer.encode("The capital of Italy is")['input_ids']).to(torch.int32)
output=model.model.generate(tokens) #This double model.model is antiesthetic and will be soon fixed
model.tokenizer.decode(output)
>> ["The capital of Italy is Rome, which is the world's most renowned city. ] # Actual Qwen3-0.6B output (lol!)
```

Now that you arrived here, imagine that this is **NOT** the nice, user friendly way to use Matformer! However, it's a way to immediately expose to you the inner core of Matformer, useful if you want to understand at a glance what's behind the interface.

To actually generate text, or classify it through a classification model, you should use [[MatformerTask]], which provide a comfortable interface do use models, either interactively or annotating datasets. If you need to expand Matformer for your purposes, it is highly suggested that you write a [[MatformerTask]] instead of relying on direct python scripting, as in this way you will inherit a lot of nice methods and systems to make the experience smoother.

## Train a model

1. Prepare the dataset. For a real pretraining, you should use an [[MDAT]] but, for now, we'll simply use a [[LazyDataset]]
2. Write one or more YAML defining what kind of model you want. Explore the [[components/configuration | configuration]] page to learn all the options you can use
3. Start the training!

This simple procedure will allow you to train a very simple GPT-like model in minutes

```yaml
model:
  hidden_size: 256
  num_hidden_layers: 4
  ffn_factor: 4
  num_attention_heads: 8
  vocab_size: 151936
  max_position_embeddings: 512
  is_causal: true
  default_layer:
    normalization: rmsnorm
    ffn_activation: swiglu
    sequence_mixer: attention
tokenizer:
  type: huggingface
  pretrained_name: Qwen/Qwen3-0.6B
training:
  data: train
  learning_signals: [autoregressive]
  optimizer: muon
  lr: 5e-4
  batch_size: auto
data:
  - name: train
    type: lazy
    data_root: roneneldan/TinyStories
    file_format: hf
    max_seq_len: 512
    head_samples: 32000
```

Save this file with the name `stupid_model.yaml`
Then run:

```bash
python3 train_model.py --cfg stupid_model.yaml --gpu 4 --start-from-scratch
```

The [[training/trainer | trainer]] will use 4 GPUs and will restart regardless if there is a partial checkpoint saved (start from scratch). By setting the batch size to "auto", a [[training/trainer#the-memory-probe | fast probe]] will try to determine the best batch size for your configuration. By writing an integer in place of "auto", such as 16 or 32, the trainer will use that value.

This is a very basic configuration: logging is poor, no learning rate scheduling, no validation... You can follow the [[tutorials/index | tutorials]] for more advanced examples, and don't forget to explore all the [[configuration/index | configuration]]'s settings, expecially for dataclasses "[[dataclass:model.default | model]]" and "[[dataclass:training.default | training]]"! You can also use an automatic [[tools/wizards | Wizard]] to train or finetune a model. Have fun!

