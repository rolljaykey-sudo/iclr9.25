"""Command-line entry points for validation work and the explicit test release."""
import argparse

from . import stage16_io as io
from .stage16_pipeline import drain, task_keys


def main(command):
    parser = argparse.ArgumentParser(description={
        "worker":"Drain all validation tasks using shared filesystem claims",
        "oof":"Fit nested text experts and merge the train OOF table",
        "fit":"Fit decision-space routes from the sealed train table",
        "evaluate":"Evaluate the paired deployment experts and interventions",
        "profile":"Measure actual inference time and memory on an allocated GPU",
        "aggregate":"Produce a paired, source-video-level summary"}[command])
    parser.add_argument("--protocol", metavar="SHA256", help="require this exact input and code identity")
    if command!="aggregate":
        parser.add_argument("--dataset", choices=io.DATASETS)
    if command=="oof":
        parser.add_argument("--role", choices=("inner","T1","T2","merge"))
        parser.add_argument("--fold", type=int, choices=range(5))
    if command=="evaluate":
        parser.add_argument("--seed", type=int, choices=io.SEEDS)
    if command in ("aggregate","evaluate"):
        parser.add_argument("--unlock-test", action="store_true",
                            help="explicitly request test only after the full validation protocol is sealed")
    parser.add_argument("--poll-seconds", type=float, default=10.)
    args = parser.parse_args()
    if getattr(args,"unlock_test",False) and not args.protocol:
        parser.error("--unlock-test requires the validation --protocol SHA256")
    if command=="oof" and args.fold is not None and args.role not in ("inner","T1","T2"):
        parser.error("--fold requires --role inner, T1, or T2")
    datasets = (args.dataset,) if getattr(args,"dataset",None) else io.DATASETS
    split = "test" if getattr(args,"unlock_test",False) else "valid"
    if command in ("worker","oof"):
        keys = list(task_keys(datasets))
        if command=="oof":
            roles = [args.role] if args.role else ["inner","T1","T2","merge"]
            keys = [k for k in keys if "/" in k and k.split("/")[1] in roles
                    and (args.fold is None or k.endswith(f"/{args.fold}"))]
    elif command in ("fit","profile"):
        keys = [f"{d}/{command}" for d in datasets]
    elif command=="evaluate":
        seeds = (args.seed,) if args.seed else io.SEEDS
        keys = [f"{d}/{split}/{s}" for d in datasets for s in seeds]
    else:
        keys = ["summary" if split=="valid" else "summary_test"]
    root = io.open_protocol(args.protocol)
    print(f"Stage 1.6A protocol {root.name}\n{root}", flush=True)
    drain(root,keys,args.poll_seconds,unlock_test=getattr(args,"unlock_test",False))
