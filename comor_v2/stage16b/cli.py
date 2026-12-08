"""Phase-specific commands. Only dedicated release commands may access the test split."""
import argparse
from . import io
from .pipeline import drain,full_keys,lock_pilot,pilot_keys


def main(command):
    parser=argparse.ArgumentParser(description=f"Stage 1.6B {command}")
    parser.add_argument("--protocol",metavar="SHA256")
    if command!="aggregate":
        parser.add_argument("--dataset",choices=io.DATASETS,required=command=="lock")
    if command=="worker":
        parser.add_argument("--phase",choices=("pilot","full"),required=True)
    if command in ("worker","preflight","lock"):
        grp=parser.add_mutually_exclusive_group(required=command=="lock")
        grp.add_argument("--aux-vision-weight",type=float,choices=(0.,.2))
        if command!="lock":
            grp.add_argument("--all-aux",action="store_true")
    if command in ("evaluate","aggregate"):
        parser.add_argument("--unlock-test",action="store_true")
    if command=="evaluate":
        parser.add_argument("--seed",type=int,choices=io.SEEDS)
    if command!="lock":
        parser.add_argument("--poll-seconds",type=float,default=10.)
    args=parser.parse_args()
    release=getattr(args,"unlock_test",False)
    if release and not args.protocol:
        parser.error("--unlock-test also requires --protocol SHA256")
    if command=="worker" and args.phase=="full" and (args.aux_vision_weight is not None or args.all_aux):
        parser.error("Full workers load the promoted configuration for each dataset")
    datasets=(args.dataset,) if getattr(args,"dataset",None) else io.DATASETS
    root=io.open_protocol(args.protocol)
    print(f"Stage 1.6B protocol {root.name}\n{root}",flush=True)
    if command=="lock":
        lock_pilot(root,args.dataset,args.aux_vision_weight)
        return
    if command=="worker" and args.phase=="full":
        keys=full_keys(datasets)
    elif command in ("worker","preflight"):
        all_aux=list(io.AUX) if args.all_aux else [io.aux_key(args.aux_vision_weight or 0.)]
        keys=pilot_keys(datasets,all_aux) if command=="worker" else [
            f"{d}/preflight/{key}" for key in all_aux for d in datasets]
    elif command=="evaluate":
        split="test" if release else "valid"
        keys=[f"{d}/{split}/{s}" for d in datasets for s in ((args.seed,) if args.seed else io.SEEDS)]
    elif command=="aggregate":
        keys=["summary_test" if release else "summary"]
    elif command=="profile":
        keys=[f"{d}/profile" for d in datasets]
    else:
        raise ValueError(command)
    drain(root,keys,unlock_test=release,poll_seconds=args.poll_seconds)
