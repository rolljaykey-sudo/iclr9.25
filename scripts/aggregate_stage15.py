"""Summarize committed Stage 1.5 pilots and paired controls without opening any data labels."""
from _stage15_environment import local_runtime15

local_runtime15()
import argparse

from comor_v2.stage15_summary import write_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-loss-weight", type=float, default=0.)
    args = parser.parse_args()
    for dataset, report in write_summary(args.joint_loss_weight).items():
        print(dataset, report["decision"]["status"])
