

# Matformer

Be sure to read the [Documentation](https://mrinaldi97.github.io/matformer/)!

Matformer is a library designed to train, finetune and execute state-of-the-art transformer models. Its modular design allows for an easy modification or expansion of components and its structure is designed also to facilitate interpretability experiments.
To learn more about the design principles of Matformer, check the [[intro/matformer | "About"]] page.

# How to install
You can use pip:
```bash
pip install "matformer[full] @ git+https://github.com/mrinaldi97/matformer"
```
Or, even better uv:
```bash
uv venv && source .venv/bin/activate
uv pip install "matformer[full] @ git+https://github.com/mrinaldi97/matformer"
```
It is always possible also to just clone the repo
```bash
git clone https://github.com/mrinaldi97/matformer
pip install "./matformer[full]"
```
and, provided that your environment contains all the required packages, just start to use Matformer
The above commands will install the full set of dependencies. Given the amount of different features of the library, designed for diverse use cases, we also kept the dependencies grouped: you can replace `full` with one of the groups below, or combine them (for example `pip install "matformer[core,interpretability]"`). Installing without any group gives a working, tiny client. The library, in most cases, will fail gracefully if some package is missing, disabling that functionality.
The table below shows the different groups (present in both uv and pip configuration) that you can choose to install or not depending by your needs.

| Group | What you get |
|---|---|
| `full` | Everything below. The recommended default |
| `client` | GUI and CLI driving a remote Matformer server; no torch required |
| `core` | Training, model loading, tokenizers, MDAT data pipeline |
| `kernels` | Fused CUDA kernels (flash-attention, Liger, TransformerEngine). Highly recommended |
| `extra-kernels` | Alternative sequence mixers and fast inference attention (FLA, xLSTM, FlashInfer) |
| `interpretability` | Plots, projections, clustering, activation stores |
| `huggingface` | Load, convert and publish Hugging Face (and ModelScope) models |
| `prolog` | Logic-based generative datasets (needs SWI-Prolog on the machine) |
| `tracking` | Weights & Biases logging |

## Flash attention
To guarantee the best possible performances, it is highly suggested to install flash-attention as, if your GPU is supported, it can greatly improve speed and memory usage, for both training and inference. Because installing flash attention can be annoying or slow on some system, we didn't put it in the required packages, but as an optional group. Be sure to install it before using Matformer. When no prebuilt wheel matches your torch/CUDA/Python combination, pip compiles it from source, which can take hours: in that case, grab a matching wheel from the [flash-attention releases](https://github.com/Dao-AILab/flash-attention/releases) and install it directly, or just drop the `kernels` group, as Matformer falls back to PyTorch SDPA. Matformer was also tested with the "unofficial" V100-compatible FlashAttention: it works!

# Configuring Matformer
## The matformer_assets folder
As soon as you have installed matformer, you can set your [[matformer_assets | matformer_assets]] folder by editing the configuration.ini file. If not, the program will create by default the matformer_assets folder in the user's home directory. Even though many parts of the framework can work even without this folder, the matformer_assets folder is structured to allow for a good organization of all the work that will be done with Matformer, avoding the risk of scattering files all around.
## Other configuration
See the [[configuration]] page for advanced configurations settings (such as choising the preferred implementations)
# Quick start
[[intro/quick-start | Click here]] to start getting into the Matformer world.
Or just start the [[GUI | gui]], as it is the best way to visually understand what Matformer can do:
```bash
./matformer_gui
```
## The server
By default, Matformer launches a [[tools/server | server]] process. This allow for advanced logging and control of all aspect of a training or a tasks, and it is necessary to use the GUI or for agentic interaction. If for security or debuggin reasons (ex. you are on an untrusted network) you prefer not to use the server,
launch the commands with MATFORMER_SERVER=0 variable.
If instead you plan a long session with Matformer and you want to use all its functionalities, we suggest you to launch a standalone server before using the other commands, or launch it from the [[GUI]]. You can do it simply with the command
```bash
./launch_server
```
