#!/usr/bin/env python3
"""run_task: drive the tasks of a Matformer model from the command line.

    python3 run_task.py --model checkpoint.ckpt -i
    python3 run_task.py --model hf://Qwen/Qwen3-0.6B --text "Ciao"
    python3 run_task.py --model checkpoint.ckpt --task masking --text "Ciao a tutti"
    python3 run_task.py --model checkpoint.ckpt --input data.jsonl --column text
    python3 run_task.py --cfg exp.yaml --sweeps            # what the sweep would run
    python3 run_task.py --cfg exp.yaml                     # every point of the sweep
    python3 run_task.py --server localhost:8765 --model hf://Qwen/Qwen3-0.6B -i

Everything that happens after the model is built lives in matformer.tasks.session: this file
decides what to load and whether to open the console, run one text, annotate a file or run every
task declared in the configs -- and, since a config may declare a sweep, how many times to do it.
A `checkpoint` section can name the model too, so a YAML alone can drive a task. With `--server`
the same flow runs against a model already loaded on a remote server.
"""
import argparse
import os
import signal

import torch

from matformer.matformer_configs import MatformerConfigs, iter_sweep_models, summarize_sweep
from matformer.interface.commands.tasks import TaskCommands
from matformer.interface.server.client import remote_commands, submit_task_remote
from matformer.interface.server import announce, hosting, is_distributed_worker
from matformer.tasks.console import TaskConsole, stream_token
from matformer.tasks.launch import execute as execute_task_job, resolve_runtime_settings
from matformer.tasks.session import PRESENTATIONS, TaskSession, format_summary


def parser():
    argp = argparse.ArgumentParser(
        prog="run_task", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argp.add_argument('--model', default=None,
                      help="model checkpoint; omit to build the model described by the configs, untrained")
    argp.add_argument('--tokenizer', default=None,
                      help="HF tokenizer id; default: the one the checkpoint was trained with")
    argp.add_argument('--cfg', action='append', default=None, metavar='YAML',
                      help="config file(s), merged left to right; each may hold any section")
    argp.add_argument('--override', action='append', default=None, metavar='SECTION.FIELD=VALUE',
                      help="override applied after the YAMLs, ex. task.test.topk=false; "
                           "it can address the task selected with --task, even if new")
    argp.add_argument('--device', default=None, help="cuda/cpu/mps (default: cuda if available)")
    argp.add_argument('--num_devices', '--gpu', dest='num_devices', type=int, default=None,
                      help="number of devices for task execution (default: from config or 1)")
    argp.add_argument('--num_nodes', '--nodes', dest='num_nodes', type=int, default=None,
                      help="number of nodes for distributed task execution")
    argp.add_argument('--strategy', default=None, help="parallel strategy (default: from config or ddp)")
    argp.add_argument('--precision', default=None, help="precision string (default: from config or bf16-mixed)")
    argp.add_argument('--gpus', default=None, help="pin the run to these devices, e.g. '2,3' (CUDA_VISIBLE_DEVICES)")
    argp.add_argument('--backend', default=None, help="queue backend when submitting to a server (local or cluster)")
    argp.add_argument('--partition', default=None, help="target SLURM partition (routes to cluster backend)")
    argp.add_argument('--server', default=None, metavar='HOST:PORT',
                      help="drive the model loaded on a running server instead of building one here")
    argp.add_argument('--task', default=None,
                      help="task entry or task type to drive (default: the first one declared)")
    argp.add_argument('--present', choices=PRESENTATIONS, default=None,
                      help="how a prediction is shown: label with its probability (default), "
                           "the label alone, or everything the task computed")
    argp.add_argument('--attention', default=None, metavar='IMPLEMENTATION',
                      help="attention implementation to build the model with, ex. flashinfer "
                           "(paged KV cache) or sdpa; same as MATFORMER_ATTENTION_NORMAL")
    argp.add_argument('--sweep', default=None, metavar='POINTS',
                      help="only these points of the config's sweep: numbers (1-based) or name "
                           "globs, comma separated. Default: every point of it.")
    argp.add_argument('--sweeps', action='store_true',
                      help="print the sweep the configs declare -- every point, and what it "
                           "changes -- and run nothing")
    one_shot = argp.add_argument_group('one-shot modes (default: run every task of the config)')
    one_shot.add_argument('-i', '--interactive', action='store_true', help="interactive console")
    one_shot.add_argument('--text', help="run the task on this text and print the result")
    one_shot.add_argument('--input', help="annotate this jsonl/csv file")
    one_shot.add_argument('-o', '--output', help="where to annotate (default: <input>.annotated.jsonl)")
    one_shot.add_argument('--column', default='text', help="column holding the text")
    one_shot.add_argument('--label', default=None, help="column holding the gold label, if any")
    one_shot.add_argument('-n', '--limit', type=int, help="process only the first N rows")
    return argp


def show_model(commands):
    state = commands.call("state") or {}
    print(f"Model: {state.get('source') or 'the configured model'}\n"
          f"Task: {state.get('task')} ({state.get('task_type')}) on {state.get('device')}")


def drive(commands, configs, args):
    """One run of one model: whichever of the four things `run_task` knows how to do, through the
    same commands object whether it is local or remote."""
    if args.interactive:
        state = commands.call("state") or {}
        TaskConsole(commands).cmdloop(
            f"'{state.get('task')}' on {state.get('source') or 'the configured model'}: "
            f"type a text to run it, 'help -v' for the commands, 'model' to see what is loaded.")
    elif args.input:
        summary = commands.call("annotate", {
            "input": args.input, "output": args.output, "column": args.column,
            "label": args.label, "limit": args.limit})
        print(f"{summary.pop('rows')} rows -> {summary.pop('output')}")
        print(format_summary(summary.pop("summary", summary)))
    elif args.text is not None:
        result = commands.call("feed", {"text": args.text}, on_event=stream_token)
        if result.get("streamed"):
            print()
        if result.get("rendered"):
            print(result["rendered"])
        if result.get("status"):
            print(result["status"])
    else:
        names = (configs.task.list_configs() if configs is not None
                 else (commands.call("state") or {}).get("tasks", []))
        for name in names:
            commands.call("use", {"name": name})
            fields = commands.call("fields") or {}
            print(f"\n=== {name} ({fields.get('type', 'task')}) ===")
            print((commands.call("run") or {}).get("text") or "")


def _task_job_spec(args, overrides: list, rt_cfg: dict) -> dict:
    mode = "annotate" if args.input else ("text" if args.text is not None else "run")
    spec = {
        "mode": mode,
        "model": args.model,
        "tokenizer": args.tokenizer,
        "cfg": list(args.cfg or []),
        "overrides": overrides,
        "task": args.task,
        "all_tasks": mode == "run" and args.task is None,
        "presentation": args.present,
        "attention": args.attention,
        "sweep": args.sweep,
        "device": args.device,
        "gpus": args.gpus,
        "device_count": rt_cfg["device_count"],
        "num_nodes": rt_cfg["num_nodes"],
        "parallel_strategy": rt_cfg["parallel_strategy"],
        "precision": rt_cfg["precision"],
    }
    if rt_cfg.get("seed") is not None:
        spec["seed"] = rt_cfg["seed"]
    if args.backend:
        spec["backend"] = args.backend
    if args.partition:
        spec["partition"] = args.partition
    if args.input:
        spec.update(input=args.input, output=args.output, column=args.column,
                    label=args.label, limit=args.limit)
    if args.text is not None:
        spec["text"] = args.text
    return {k: v for k, v in spec.items() if v is not None}


def main():
    args = parser().parse_args()
    if args.attention:
        os.environ['MATFORMER_ATTENTION_NORMAL'] = args.attention
    configs = MatformerConfigs.create_configs(args.cfg)
    overrides = list(args.override or [])
    if args.tokenizer:
        configs.import_config({"tokenizer": {"pretrained_name": args.tokenizer}})
    points = configs.sweep_points(args.sweep)
    if args.sweeps:
        summarize_sweep(points)
        return
    if args.interactive and len(points) > 1:
        raise SystemExit("the console drives one model at a time: pick a point with --sweep "
                         f"({', '.join(point.name for point in points)})")

    cli_rt = {
        "device_count": args.num_devices,
        "num_nodes": args.num_nodes,
        "parallel_strategy": args.strategy,
        "precision": args.precision,
    }
    rt_cfg = resolve_runtime_settings(cli_rt, configs, task_name=args.task)
    wants_cluster = (
        str(args.backend or "").lower() in ("cluster", "slurm")
        or bool(args.partition)
        or getattr(configs, "slurm", None) is not None
    )
    is_multi = rt_cfg["device_count"] > 1 or rt_cfg["num_nodes"] > 1 or wants_cluster or is_distributed_worker()

    if is_multi:
        if args.interactive:
            raise SystemExit("interactive console (-i) is not supported under multi-device data-parallel execution")
        spec = _task_job_spec(args, overrides, rt_cfg)
        if not is_distributed_worker():
            address = announce("task", args.server)
            if address:
                owns_server = hosting()
                if owns_server:
                    def _on_term(signum, _frame):
                        from matformer.interface.server import jobs
                        jobs.shutdown_all()
                        raise SystemExit(128 + signum)
                    signal.signal(signal.SIGTERM, _on_term)
                try:
                    raise SystemExit(submit_task_remote(spec, address))
                except KeyboardInterrupt:
                    if owns_server:
                        from matformer.interface.server import jobs
                        jobs.shutdown_all()
                    else:
                        print("\ndetached from server; job continues running", flush=True)
                    raise SystemExit(130)
                except OSError as problem:
                    raise SystemExit(f"no server answering: {problem}")
                finally:
                    if owns_server:
                        from matformer.interface.server import jobs
                        jobs.shutdown_all()
        execute_task_job(spec)
        return

    # Single-device path: unchanged interactive / live-session flow.
    args.server = announce("task", args.server)
    if args.server:
        commands = remote_commands("task", args.server)
        common = dict(model=args.model, cfg=args.cfg, overrides=overrides, task=args.task,
                      presentation=args.present, tokenizer=args.tokenizer, attention=args.attention)
        for index, point in enumerate(points or [None], 1):
            if point is not None and len(points) > 1:
                print(f"\n=== Run {index}/{len(points)} of the sweep ===  {point.describe()}", flush=True)
            commands.call("load", {**common, "sweep": point.name if point else None})
            show_model(commands)
            drive(commands, None, args)
        return
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    for _index, _total, _point, loaded, run in iter_sweep_models(
        configs, model=args.model, selection=args.sweep,
        map_location=device, dtype=torch.bfloat16, inference=True,
    ):
        model = loaded['model']
        session = TaskSession(model, run, task=args.task, overrides=overrides,
                              num_devices=rt_cfg["device_count"],
                              source=args.model or run.checkpoint_path(),
                              presentation=args.present)
        commands = TaskCommands()
        commands.attach(session, source=session.source)
        show_model(commands)
        drive(commands, run, args)


if __name__ == '__main__':
    main()
