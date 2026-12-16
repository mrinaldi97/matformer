# Scope I: Using Matformer (SCOP1)

Guide for running training, fine-tuning, evaluation, interactive inference, data preparation, and standard interpretability workflows through Matformer's configs, wizards, and RPC/MCP commands.

## Golden Rules
1. **Wizards and commands first, custom scripts last.** Almost every common workflow (training, fine-tuning, MDAT preparation, evaluation, annotation, activation collection, MultiProbe, SAE training, contrastive steering, top-activating examples, word embeddings, batch projections) is already covered by a wizard (`wizard(action="list")`) or an RPC command (`commands(action="list")`).
2. **Never guess YAML keys.** Always inspect the live dataclass schema before writing or editing YAML:
   - MCP: `definition(category="<cat>", variant="<var>", yaml_skeleton=True)`
   - Python (no torch required): `registry.ast_dataclass_fields("<DataclassName>")`
3. **Use `$*_ASSETS` tokens** (`$DATA_ASSETS`, `$CHECKPOINT_ASSETS`, `$LOG_ASSETS`, `$STORE_ASSETS`, `$CONFIG_ASSETS`) so configs stay portable across local and remote machines (`docs(action="read", path="intro/preferences")`).
4. **Mind GPU reservations & shared server state:**
   - A loaded interactive model (`task.load`) holds a GPU reservation in the job queue — call `task.unload` when done so queued training/task jobs can run.
   - Always close detached stores (`store.forget`) and MDAT containers (`mdat.close`) when finished inspecting.
5. **Preview sweeps before running:** Always run `config(action="sweep_preview", ...)` (or `--sweeps`) before launching any config containing `|`. Always set explicit `training.project_name` and `training.run_name` so `RunDB` separates runs cleanly.

## Skills Index (`agents/use/skills/`)
Read only the skill matching the user's request:
- [train_model.md](skills/train_model.md) — configuring, probing memory, launching, supervising, and stopping training runs
- [sweeps_and_configs.md](skills/sweeps_and_configs.md) — YAML composition, `includes`, overrides, `|` sweeps, and `$*_ASSETS`
- [control_and_monitoring.md](skills/control_and_monitoring.md) — live `Control` interventions, `RunDB` queries, `latest://` checkpoints, memory probe
- [evaluation.md](skills/evaluation.md) — interactive inference (generation, masking, classification), batch evaluation, and model/activation analysis
- [data.md](skills/data.md) — choosing and configuring `lazy` vs `mdat` vs `generative` data modules
- [mdat.md](skills/mdat.md) — inspecting, building, pretokenizing, and creating views on MDAT containers
- [generative_dataset.md](skills/generative_dataset.md) — Prolog/Python synthetic datasets, `@var`/`@pack`/`@env`, and `to_mdat()`
- [interpretability.md](skills/interpretability.md) — ActivationStore / VectorStore exploration, probing, SAEs (`sae://`), and steering
- [huggingface_publish.md](skills/huggingface_publish.md) — loading `hf://` checkpoints and publishing Matformer checkpoints to the Hub
