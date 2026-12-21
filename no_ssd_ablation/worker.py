"""Prioritize ready assessments, then unclaimed CH-SIMS fits, then MOSI."""
import argparse
import gc
import os
import socket
import time
import traceback

import torch
from comor_v2.stage3.training import _device
from . import assess, fit, report
from .common import ARMS, DATA, FITS, check_base, claim, folder, save


def done(key):
    return (folder(key) / 'fit.json').is_file()


def datasets(dataset):
    return (dataset,) if dataset else DATA


def jobs(dataset=None):
    for ds in datasets(dataset):
        for arm in ARMS:
            key = arm, ds, 'assess', 0
            if not done(key) and all(done((arm, ds, *k)) for k in FITS):
                yield key
    for ds in datasets(dataset):
        if all(done((arm, ds, 'assess', 0)) for arm in ARMS):
            continue
        for kind, i in FITS:
            for arm in ARMS:
                key = arm, ds, kind, i
                if not done(key):
                    yield key


def summarize(dataset):
    for ds in datasets(dataset):
        if all(done((arm, ds, 'assess', 0)) for arm in ARMS):
            with claim('interaction-' + ds, blocking=True):
                assess.interaction(ds)
    report.write()


def once(device, dataset=None):
    for key in jobs(dataset):
        name = '-'.join(map(str, key))
        path = folder(key)
        with claim(name) as mine:
            if not mine or done(key):
                continue
            info = dict(job=os.environ.get('SLURM_JOB_ID', 'local'), host=socket.gethostname(), started=time.time())
            save(path / 'owner.json', info)
            failure = path / 'failure.json'
            failure.unlink(missing_ok=True)
            print('start', name, info, flush=True)
            try:
                if key[2] == 'assess':
                    assess.run(key[0], key[1], device)
                else:
                    fit.fit(key, device)
            except Exception:
                save(failure, dict(**info, error=traceback.format_exc()))
                raise
            print('done', name, flush=True)
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true', help='claim at most one ready task')
    parser.add_argument('--dataset', choices=DATA, help='restrict this worker to one dataset')
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error('worker requires one visible GPU')
    check_base()
    device = _device()
    # Recover a summary if the last assessment was preempted after publishing its receipt.
    summarize(args.dataset)
    while once(device, args.dataset):
        gc.collect()
        torch.cuda.empty_cache()
        summarize(args.dataset)
        if args.once:
            break


if __name__ == '__main__':
    main()
