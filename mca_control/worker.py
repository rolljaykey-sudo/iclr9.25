"""Independent one-GPU workers on a finite dependency queue."""
import argparse
import gc
import os
import socket
import time
import traceback

import torch
from comor_v2.stage3.training import _device
from . import assess, bench, fit, report
from .common import BENCH, DATA, FITS, check_base, claim, folder, save


def done(key):
    return (folder(key) / 'fit.json').is_file()


def jobs(bench_only=False):
    if all(done((ds, 'deploy', 1111)) for ds in DATA):
        yield BENCH
    if bench_only:
        return
    for ds in DATA:
        if all(done((ds, *fit_key)) for fit_key in FITS):
            yield ds, 'assess', 0
    for kind, i in FITS:
        for ds in DATA:
            yield ds, kind, i


def once(device, bench_only=False):
    for key in jobs(bench_only):
        if done(key):
            continue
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
                if key == BENCH:
                    bench.run(device)
                elif key[1] == 'assess':
                    assess.run(key[0], device)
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
    parser.add_argument('--bench-only', action='store_true', help='only benchmark completed seed 1111 fits')
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error('worker requires one visible GPU')
    check_base()
    device = _device()
    while True:
        worked = once(device, args.bench_only)
        gc.collect()
        torch.cuda.empty_cache()
        report.write()
        if not worked:
            print('No unclaimed ready tasks', flush=True)
            break
        if args.once or args.bench_only:
            break


if __name__ == '__main__':
    main()
