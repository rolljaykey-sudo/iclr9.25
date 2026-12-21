"""The P0 and V3 trees are read-only inputs. All claims and receipts are local."""
import onepass_paths as paths
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import time

from p0v3.common import (pr, V3, ROOT as P0, SEEDS, ROLES, read, save, sha, npz,
                         verified, test_source, check_base)

PKG = Path(__file__).resolve().parent
ROOT = paths.OUTPUT / 'outputs_no_ssd_ablation'
ARMS = ('OP_NoSSD', 'B1_NoSSD')
DATA = ('sims', 'mosi')
FITS = tuple(('deploy', s) for s in SEEDS) + tuple(('oof', i) for i in range(5))
CLAIM_TIMEOUT = 120.0


def folder(key):
    arm, ds, kind, index = key
    if arm not in ARMS or ds not in DATA or (kind, index) not in (*FITS, ('assess', 0)):
        raise ValueError(key)
    return ROOT / arm / ds / kind / str(index)


def identity(key):
    arm, ds, kind, index = key
    folder(key)
    if (kind, index) not in FITS:
        raise ValueError(key)
    original = read(V3 / ds / kind / str(index) / 'fit.json')['identity']
    if (original['code'] != sha(V3 / 'protocol.json') or original['stop'] is not None
            or (original['dataset'], original['kind'], original['index']) != key[1:]
            or (kind == 'deploy' and original['seed'] != index)):
        raise ValueError(f'Invalid reference fit {key}')
    b1 = read(P0 / 'B1' / ds / kind / str(index) / 'fit.json')['identity']
    if b1['arm'] != 'B1' or any(b1[k] != v for k, v in original.items()):
        raise ValueError(f'B1 and V3 plans disagree for {key}')
    code = {f: sha(PKG / (f + '.py')) for f in ('common', 'fit', 'train_step')}
    for f in ('controls', 'ensemble'):
        code[f] = sha(pr.PROJECT / 'p0v3' / (f + '.py'))
    return dict(original, arm=arm, ssd=False, version=pr.fingerprint(code))


def checkpoint(key):
    from comor_v2.stage3 import training as tr
    bundle = tr._load(verified(folder(key), 'checkpoint.pt'))
    if bundle['identity'] != identity(key):
        raise ValueError(f'Checkpoint mismatch {key}')
    return bundle


@contextmanager
def claim(name, blocking=False):
    """Own a filesystem claim by exclusive creation. Never remove a competing claim."""
    path = ROOT / 'locks' / (name + '.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + CLAIM_TIMEOUT
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            break
        except FileExistsError:
            if not blocking:
                yield False
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f'Timed out waiting for filesystem claim {path}') from None
            time.sleep(min(0.2, remaining))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(dict(key=name, pid=os.getpid(), host=socket.gethostname(),
                           job=os.environ.get('SLURM_JOB_ID', 'local'), started=time.time()), stream)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        yield True
    finally:
        path.unlink(missing_ok=True)
