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

import torch

from matformer.matformer_configs import MatformerConfigs, iter_sweep_models, summarize_sweep
from matformer.interface.commands.tasks import TaskCommands
from matformer.interface.server.client import remote_commands
from matformer.interface.server import announce
from matformer.tasks.console import TaskConsole, stream_token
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
    argp.add_argument('--num_devices', type=int, default=1, help="devices for the data loaders")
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


def main():
    args = parser().parse_args()
    if args.attention:
        os.environ['MATFORMER_ATTENTION_NORMAL'] = args.attention
    # One flow, wherever it runs. Importing the framework has already started a server in this
    # process unless it was disabled, so a reachable one is the normal case: drive the model on the
    # server (the same `--server` path) and it is visible and steerable from any client. Building the
    # model here is the fallback, for a box that is serving nothing -- a plain, standalone run.
    args.server = announce("task", args.server)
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
                              num_devices=args.num_devices,
                              source=args.model or run.checkpoint_path(),
                              presentation=args.present)
        commands = TaskCommands()
        commands.attach(session, source=session.source)
        show_model(commands)
        drive(commands, run, args)


if __name__ == '__main__':
    main()
