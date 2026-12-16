AGENTS
Task 0 => if your request is to install the library, follow agents/install.md

Understand the scope of your task:
* Use the library (training/inference/simple interpretability) [SCOP1 - "agents/use"]
* Perform experimentations on neural network through the library [SCOP2 - "agents/experiment"]
* Develop and extend the library [SCOP3 - "agents/develop"]
* Add the support to load an unsupported model [SCOP4 - "model_load"]
They are additive: if you do SCOP3, you probably need to take a look at SCOP2 ans SCOP1. Read the folder (ex. agents/use) for skills and prompts.
# Library
Matformer, designed to train, finetune and execute transformer models. Strict DRY and modular design: easy modification/expansion of components, many options for interpretability experiments. 
See agents/architecture.md
and, if you plan to perform any kind of code modification or writing
agents/code_style.md

Remember to USE THE REGISTRY AT YOUR ADVANTAGE.
You can indeed directly ask the registry for registered category/variants/implementations as well as getting dataclasses references (you MUST read the appropriate dataclass everytime you issue a configuration, to avoid key mismatch and other stupid errors) and command references. This can save you from the ingestion of unuseful context.

```python
from matformer.matformer_registry import registry
registry.list_categories(defined_only=False)         # all categories (True = YAML-configurable only)
registry.get_registry_info(category="plugin")        # variants, dataclasses, implementations, file/line ranges
registry.get_definition("training", "default")       # dataclass class (or ast_dataclass_fields("TrainingConfig") without torch)
registry.list_commands()                             # all registered RPC command namespaces
```
Via MCP, prefer `registry(action="inspect", ...)`, `definition(category=..., variant=..., yaml_skeleton=True)`, and `commands(action="list", namespace=...)`.

# MCP
MCP provides easy access and navigation to commands, docs, tools and skills. If the mcp is disabled, you can reach it for short commands even if it's not launched as an actual server
./mcp --port 3000 (starts the MCP at port 3000)
./mcp --standalone "" (directly use the MCP from the terminal, even if not started)
If you want to peek at the MCP without re-receiving this exact same file (you already seen it) add --no-welcome-prompt
# Server
All your interactions will happen through RPC commands sent to the server. Launch it
./launch_server (default port: 8765)
commands documentation is automatic. 

[SCOP1] 
- Everything should be doable through commands/dataclasses. It's unlikely you have to write python hacks or direct access to the underlying framework. Question yourself if it happens
- Check which skills is more suitable for your prompt

[SCOP2]
- You must respect the hierarchical organization of the library and its modularity
- Try to write as few LOCs as possible, inspect the relevant parts of the library: it will probably contain helpful methods and syntactic sugars to perform the experiment easily and cleanly
- Pytorch's hooks are not needed: plugins cover this. Everything is configurable through expressive dataclasses. 
- It is unlikely you need to monkeypatch or other kind of hacks. Question yourself if it happens
- Use the skills to write plugins and tasks, put in assets folder, rescan the registry
- Explain to the user how to use the newly created assets

[SCOP3]
- This is the most advanced use-case and you must read instructions in agents/develop/agents.md

[SCOP4]
- First, use the ls tool on matformer/loading/adapters/huggingface/*yaml. Maybe the implementation is already there. Yaml file name is hf's config.json "model_type"
- If not, use the tool `convert_adapter_prompt` (MCP, or standalone: `./agents/mcp.py --standalone --no-welcome-prompt '{"tool":"convert_adapter_prompt","arguments":{"model_id":"org/model"}}'`) to get model specific instructions. See `agents/model_load/agents.md`.
- Be sure to run the parity tests.



