---
title: Preferences
collapse_sections: false
---

## MatformerAssets folder
You are strongly encouraged to use the matformer assets folder.
To instruct your matformer's instance which folder to use, edit configuration.yaml in the Matformer's root before starting matformer for the first time.
Ex:
'''yaml
assets: /home/username/matformer_assets
'''

```
/home/username/matformer_assets
├── checkpoints [contains all the trained models and checkpoints]
├── configs [put here your YAML configs]
├── dataset [put all your data here, also using symbolic links]
├── experiments [DSL for interpretability experiments (wip)]
├── extra_plugins [This folder is automatically scanned by the [[MatformerRegistry]]! ]
├── logs [All logs will be saved here]
├── preferences
│   ├── registry.ini [Favourite registry's implementations]
│   ├── server.ini 
│   ├── slurm.ini
│   └── env_vars.ini [Default configuration variables]
├── stores [The ActivationStore and VectorStore will be placed here]
├── programs [Put here Prolog and python programs for GenerativeDataset]
```

## Environment variables
Matformer reads a small set of environment variables. They are optional and keep their defaults when unset.

Apart from the ones defined in the table below, `MATFORMER_<CATEGORY>_<VARIANT>` forces a [[components/registry | registry implementation]]. For example, `MATFORMER_ATTENTION_NORMAL=sdpa` forces SDPA attention implementation, which overrides the default (ex. flash_attn).

The table is generated from `matformer/utils/env_variables.py`

{{ env_vars }}

## Configuration files
All the configuration files are modifiable using the "configure" helper script in the repo's root.
Those files are:
* assets.yaml => The only file that must stay in the repo root, sets the default MATFORMER_ASSETS location;
* registry.ini => Set default registry implementation for this machine
* default_env_vars.ini => Set the default environment variables (see below) for this machine
* server.ini => Configure the default server's options
* slurm.ini => Configure the slurm cluster if this machine is a login node
* servers.json => All the configured server reachable from this machine

