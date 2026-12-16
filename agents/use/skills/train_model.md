# Skill: Train a Model (SCOP1)

Pointer guide for configuring, launching, supervising, and cleanly stopping training runs via Matformer MCP.

## Docs to Read First (if needed)
- `docs(action="read", path="tutorials/train-and-run")`
- `docs(action="read", path="training/trainer")`
- `docs(action="read", path="training/control")`
- Related skills: `agents/use/skills/sweeps_and_configs.md`, `agents/use/skills/control_and_monitoring.md`

## Standard Workflow
1. **Check server & GPUs:** `server(action="info")` — ensure no live inference session is holding GPUs (`task.unload` if needed).
2. **Inspect schemas before writing YAML:**
   - `definition(category="training", yaml_skeleton=True)`
   - `definition(category="model", yaml_skeleton=True)`
   - `definition(category="data", variant="lazy"|"mdat"|"generative", yaml_skeleton=True)`
   - Or use guided builders first: `wizard(action="list", category="training")`.
3. **Create / edit config safely:** Use `config(action="write"|"save"|"derive")` (preserves `includes`) and validate sweeps with `config(action="sweep_preview", path=...)`.
   - When training probes/SAEs/adapters on a frozen backbone, set `training.freeze: ["backbone"]`, `training.unfreeze: ["plugins"]` (or `"plugin:<kind>"`), and `training.save_what: plugins` to avoid duplicating backbone weights.
   - For **LoRA / weight-space parametrizations**, set `model.base_model: "hf://..."` (or a `.ckpt`), add a `parametrization:` section (`type: lora`, `name`, `targets`, `rank`, `lora_alpha`), use `training.freeze: ["backbone"]` (optional), and `training.save_what: parametrizations` to save only the `.pt` adapter bundle (`model.merge_parametrization()` bakes it back into base weights).
4. **Optional memory probe (or `training.batch_size: auto`):** `commands(action="call", method="train.probe", params={...})`.
5. **Launch training:**
   - `commands(action="call", method="train.start", params={"config": [...], "gpus": "0,1,2,3", "options": {"device_count": 4, "start_from_scratch": true}, "overrides": ["training.project_name=...", "training.run_name=..."], "name": "...", "project": "..."})`.
   - Always pass explicit `training.project_name` and `training.run_name` so `RunDB` separates runs cleanly.
6. **Supervise live without interrupting:**
   - `jobs(action="watch", id=..., timeout=30)` or `jobs(action="status", id=...)`
   - `jobs(action="log", id=..., tail_lines=60)` (or `errors_only=True` on failure)
   - `monitor(action="snapshot", run="project/run")` / `monitor(action="metrics", run="project/run", prefix="train/")`
7. **Live interventions via `Control`:**
   - Adjust hyperparameters / pause / save / stop: `jobs(action="control", id=..., cmd="set"|"pause"|"resume"|"save"|"save_and_stop"|"stop", ...)`
   - Mid-training diagnostics: `jobs(action="launch_task", id=..., task_type="static_model_analysis"|"activation_analysis"|"evaluation"|"sandbox_train", task_name=..., task_fields={...})`
   - Inspect diagnostic summaries (auto-collapsed across layers): `jobs(action="status", id=..., metric="condition_number")` or `monitor(action="tasks", run="project/run", last_only=True, metric="spectral_norm")`.
