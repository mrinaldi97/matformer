"""`python train_model.py --cfg exp.yaml …` — the repository's command line for a training.

Argument parsing lives here; the work is `matformer/training/launch.py`. When a server is reachable
(importing the framework starts one, so this is the normal case) the same spec is handed to its queue
through `matformer/interface/remote/cli.py` and the job's output streamed live; only with no server at all does
the trainer run here, standalone. `cli.py train` reuses this parser.
"""
import argparse

from matformer.training.spec_fields import CLI_TO_TRAINING_FIELD, DEVICES, RESET_CHOICES, probe_settings


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="train_model", description="Train a Matformer model")
    p.add_argument("--cfg", action="append", metavar="YAML",
                   help="One or more YAMLs; they merge left to right.")
    p.add_argument("--override", action="append",
                   help="In-line overrides (ex. data.batch_size=48), merged left to right.")
    p.add_argument("--gpu", type=int, default=None, help="Number of GPU(s)")
    p.add_argument("--nodes", type=int, default=None, help="Number of Node(s)")
    p.add_argument("--checkpoint", help="Checkpoint to resume from (see --reset)")
    p.add_argument("--reset", help="What to reset: " + ", ".join(RESET_CHOICES))
    p.add_argument("--start-from-scratch", action="store_true",
                   help="Ignore the checkpoint's weights, advance the version")
    p.add_argument("--max-steps", type=int, help="Train one epoch over this many steps")
    p.add_argument("--ckpt-version", type=int, help="Resume a specific checkpoint version")
    p.add_argument("--compile", action="store_true", help="torch.compile the whole model")
    p.add_argument("--device", default="auto", choices=DEVICES, help="Accelerator (default: detect)")
    p.add_argument("--no-save-model", action="store_true", help="Skip model saving")
    p.add_argument("--no-save-plugins", action="store_true", help="Skip plugins saving")
    p.add_argument("--sweep", metavar="POINTS",
                   help="Only these points of the config's sweep: numbers (1-based) or name globs, "
                        "comma separated. Default: every point.")
    p.add_argument("--sweeps", action="store_true",
                   help="Print the sweep the configs declare -- every point, and what it changes -- "
                        "and run nothing")
    p.add_argument("--gpus", help="Pin the run to these devices, e.g. '2,3' (CUDA_VISIBLE_DEVICES)")
    p.add_argument("--probe", nargs="*", default=None, metavar="KEY=VALUE",
                   help="Measure the largest batch the GPUs fit and how fast it runs (knobs: fill, "
                        "max_rows, steps, keep_weights); without --then-train nothing is trained")
    p.add_argument("--then-train", action="store_true",
                   help="After probing, train at the batch size the probe found")
    p.add_argument("--backend", default=None, help="Queue backend when submitting to a server (local or cluster)")
    p.add_argument("--partition", default=None, help="Target SLURM partition (routes to cluster backend)")
    return p


def validate(args) -> None:
    if args.reset is not None:
        unknown = [one for one in args.reset.split(",") if one.strip() not in RESET_CHOICES]
        if unknown:
            raise SystemExit(f"--reset accepts {list(RESET_CHOICES)}, not {unknown}")


def options_from_args(args) -> dict:
    defaults = parser().parse_args([])
    return {CLI_TO_TRAINING_FIELD[dest]: getattr(args, dest)
            for dest in CLI_TO_TRAINING_FIELD if getattr(args, dest) != getattr(defaults, dest)}


def spec_from_args(args) -> dict:
    probe = probe_settings(args.probe) if args.probe is not None else ({} if args.then_train else None)
    if probe is not None and args.then_train:
        probe["apply"] = True
    spec = {"config": list(args.cfg or []), "overrides": list(args.override or []),
            "options": options_from_args(args), "device": None if args.device == "auto" else args.device,
            "save_model": not args.no_save_model, "save_plugins": not args.no_save_plugins,
            "sweep": args.sweep, "gpus": args.gpus, "probe": probe}
    if args.backend:
        spec["backend"] = args.backend
    if args.partition:
        spec["partition"] = args.partition
    return spec


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    validate(args)
    if args.sweeps:
        from matformer.matformer_configs import summarize_sweep
        from matformer.training.launch import build_configs
        configs = build_configs(args.cfg, args.override, options_from_args(args))
        summarize_sweep(configs.sweep_points(args.sweep))
        return 0
    spec = spec_from_args(args)
    from matformer.interface.server import announce, hosting, is_distributed_worker
    if not is_distributed_worker():
        address = announce("training")
        if address:
            import signal
            from matformer.interface.server.client import submit_training_remote

            owns_server = hosting()
            if owns_server:
                def _on_term(signum, _frame):
                    from matformer.interface.server import jobs
                    jobs.shutdown_all()
                    raise SystemExit(128 + signum)
                signal.signal(signal.SIGTERM, _on_term)
            try:
                return submit_training_remote(spec, address)
            except KeyboardInterrupt:
                if owns_server:
                    from matformer.interface.server import jobs
                    jobs.shutdown_all()
                else:
                    print("\ndetached from server; job continues running", flush=True)
                return 130
            except OSError as problem:
                raise SystemExit(f"no server answering: {problem}")
            finally:
                if owns_server:
                    from matformer.interface.server import jobs
                    jobs.shutdown_all()
    from matformer.training.launch import execute
    execute(spec)
    print("Training complete.  Bye.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
