"""The P0 and V3 trees are read-only inputs. All claims and receipts are local."""
import onepass_paths as paths
from contextlib import contextmanager
import fcntl
from pathlib import Path

from p0v3.common import (pr, V3, ROOT as P0, SEEDS, ROLES, read, save, sha, npz,
                         verified, test_source, check_base)

PKG = Path(__file__).resolve().parent
ROOT = paths.OUTPUT / 'outputs_mca_control'
DATA = ('mosi', 'sims')
FITS = tuple(('deploy', s) for s in SEEDS) + tuple(('oof', i) for i in range(5))
BENCH = ('both', 'bench', 1111)


def folder(key):
    ds, kind, index = key
    if key == BENCH:
        return ROOT / 'efficiency'
    if ds not in DATA or (kind, index) not in (*FITS, ('assess', 0)):
        raise ValueError(key)
    return ROOT / 'MCA' / ds / kind / str(index)


def identity(key):
    ds, kind, index = key
    original = read(V3 / ds / kind / str(index) / 'fit.json')['identity']
    if (original['code'] != sha(V3 / 'protocol.json') or original['stop'] is not None
            or (original['dataset'], original['kind'], original['index']) != key
            or (kind == 'deploy' and original['seed'] != index)):
        raise ValueError(f'Invalid reference fit {key}')
    version = pr.fingerprint({f: sha(PKG / (f + '.py')) for f in ('common', 'fit', 'model')})
    return dict(original, arm='MCA', mca_version=version)


def checkpoint(key):
    from comor_v2.stage3 import training as tr
    bundle = tr._load(verified(folder(key), 'checkpoint.pt'))
    if bundle['identity'] != identity(key):
        raise ValueError(f'Checkpoint mismatch {key}')
    return bundle


@contextmanager
def claim(name, blocking=False):
    path = ROOT / 'locks' / (name + '.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    # Never unlink the inode. Kernel releases ownership even on preemption.
    with path.open('a+b') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
        else:
            yield True
