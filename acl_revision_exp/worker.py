"""One GPU per worker. Ready assessments precede all training, in requested track order."""
import argparse
import gc
import math
import os
import signal
import socket
import time
import traceback

import torch
from comor_v2.stage3.training import _device
from . import common as c, assess, fit, report
from .status import done


def jobs(tracks=tuple(c.TRACKS)):
    cells = list(c.cells(tracks))
    for cell in cells:
        key = cell+c.ASSESS
        if not done(key) and all(done(p) for p in c.parents(key)):
            yield key
    for cell in cells:
        for k in c.fits(cell):
            key = cell+k
            if not done(key) and all(done(p) for p in c.parents(key)):
                yield key


def once(device, tracks=tuple(c.TRACKS), deadline=math.inf):
    for key in jobs(tracks):
        if time.monotonic() >= deadline:
            return False
        name = '-'.join(map(str, key))
        with c.claim(name) as mine:
            if not mine or done(key):
                continue
            path = c.folder(key)
            info = dict(job=os.environ.get('SLURM_JOB_ID', 'local'), host=socket.gethostname(), started=time.time())
            c.save(path/'owner.json', info)
            failure = path/'failure.json'
            failure.unlink(missing_ok=True)
            print('start', name, info, flush=True)
            try:
                if key[3] == 'assess':
                    assess.run(key[:3], device, deadline)
                else:
                    fit.fit(key, device, deadline)
            except fit.Pause:
                print('paused', name, flush=True)
                return False
            except Exception:
                c.save(failure, dict(**info, error=traceback.format_exc()))
                raise
            print('done', name, flush=True)
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tracks', default=','.join(c.TRACKS))
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--max-hours', type=float)
    args = parser.parse_args()
    tracks = args.tracks.split(',')
    if len(set(tracks)) != len(tracks) or not set(tracks) <= c.TRACKS.keys():
        parser.error('Expected distinct tracks from ' + ','.join(c.TRACKS))
    deadline = math.inf
    if args.max_hours is not None:
        if not math.isfinite(args.max_hours) or args.max_hours <= 0:
            parser.error('Expected finite positive --max-hours')
        deadline = time.monotonic() + 3600*args.max_hours
    if torch.cuda.device_count() != 1:
        parser.error('Requires one visible GPU')

    def stop(signum, frame):
        raise SystemExit(128+signum)

    signal.signal(signal.SIGTERM, stop)
    c.check_base()
    if 'v2_core' in tracks:
        c.verify_archive()
    device = _device()
    report.write()
    while time.monotonic() < deadline:
        try:
            worked = once(device, tracks, deadline)
        finally:
            report.write()
        if not worked or args.once:
            break
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
