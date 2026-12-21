"""The P0 and V3 trees are read-only inputs. All claims and receipts are local."""
import onepass_paths as paths
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import time

from p0v3.common import (pr, V3, ROOT as P0, SEEDS, ROLES, read, save, sha, npz,
                         verified, check_base)

ROOT = paths.OUTPUT / 'outputs_acl_revision'
ACL = paths.OUTPUT / 'outputs_acl_p0'
CLAIM_TIMEOUT = 120.0
RECOVERY = ('B1', 'B3', 'B4', 'C3')
DEEP = ('B1_Direct_NoSSD', 'B1_Large_NoSSD', 'Scalar_L1', 'NoPolarity', 'NoSoftmin')
TRACKS = {
    'v2_core': [(a, 'simsv2') for a in (*RECOVERY, 'Train2')],
    'core_ablate': [('NoRefresh', d) for d in ('mosi', 'sims')],
    'text_cap12': [(b, d) for b in ('qwen', 'llama') for d in ('mosi', 'sims')],
    'deep_ablate': [(a, d) for a in DEEP for d in ('sims', 'mosi')],
    'mosei_core': [(a, 'mosei') for a in ('B1', 'Train2')],
}
PILOTS = tuple(('pilot', i) for i in range(5))
OOF = tuple(('oof', i) for i in range(5))
DEPLOY = tuple(('deploy', s) for s in SEEDS)
FITS = DEPLOY + OOF
ASSESS = ('assess', 0)
TEXT_CAP = 12


def cells(tracks=TRACKS):
    for track in tracks:
        for arm, ds in TRACKS[track]:
            yield track, arm, ds


def fits(cell):
    return PILOTS + OOF + DEPLOY if cell[0] == 'text_cap12' else FITS


def parents(key):
    cell, kind, i = key[:3], key[3], key[4]
    if kind == 'assess':
        return [cell + k for k in fits(cell)]
    if cell[0] != 'text_cap12' or kind == 'pilot':
        return []
    return [cell + k for k in (PILOTS if kind == 'deploy' else (PILOTS[i],))]


def folder(key):
    t, a, d, k, i = key
    if (a, d) not in TRACKS[t] or (k, i) not in (*fits(key[:3]), ASSESS):
        raise ValueError(key)
    return ROOT.joinpath(*map(str, key))


def archived(key):
    return False  # Train all folds locally.


def original(key):
    _, _, ds, kind, i = key
    ref = read(V3 / ds / kind / str(i) / 'fit.json')['identity']
    if (ref['code'] != sha(V3 / 'protocol.json') or
            (ref['dataset'], ref['kind'], ref['index']) != key[2:] or
            (ref['stop'] is not None) != (kind == 'pilot') or
            (ref['held'] is not None) != (kind == 'oof') or
            (kind == 'deploy' and ref['seed'] != i)):
        raise ValueError(f'Invalid V3 plan {key}')
    return ref


def version():
    files = ('acl_revision_exp/common', 'acl_revision_exp/fit', 'acl_revision_exp/models',
             'acl_revision_exp/objective', 'p0v3/controls', 'p0v3/ensemble', 'p0v3/fit',
             'acl_p0/train', 'acl_p0/models', 'acl_p0/loss', 'no_ssd_ablation/train_step')
    return pr.fingerprint({f: sha(pr.PROJECT / (f + '.py')) for f in files})


def selected(history):
    if [h['epoch'] for h in history] != list(range(1, TEXT_CAP + 1)):
        raise ValueError('Incomplete text selection')
    return min(history, key=lambda h: h['inner_mae'])['epoch']


def identity(key):
    t, a, ds, kind, i = key
    ref = original(key)
    if archived(key):
        from p0v3.common import version as p0_version
        return dict(ref, arm=a, p0_version=p0_version(a))
    ident = dict(ref, track=t, arm=a, version=version(), accumulation=8 if ds == 'mosei' else 4,
                 microbatch=4, ssd=t != 'text_cap12' and not a.endswith('_NoSSD'))
    if t == 'text_cap12':
        prior = parents(key)
        epochs = [receipt(p)[1]['k_t'] for p in prior]
        budget = sorted(epochs)[len(epochs)//2] if epochs else TEXT_CAP
        ident.update(clocks=[budget, None], cap=TEXT_CAP,
                     pilots={str(p[-1]): sha(folder(p)/'fit.json') for p in prior})
    return ident


def receipt(key):
    """Resolve committed local data first. Only the sealed recovery subset can fall back."""
    local = folder(key)
    if archived(key) and not (local / 'fit.json').exists():
        path = P0.joinpath(*map(str, key[1:]))
    else:
        path = local
    record = read(path / 'fit.json')
    if record['identity'] != identity(key):
        raise ValueError(f'Fit identity mismatch {path}')
    inventory = {'pilot': {'progress.json'}, 'deploy': {'valid.npz', 'checkpoint.pt'}, 'oof': {'held.npz'}}
    if set(record['sha256']) != inventory[key[-2]]:
        raise ValueError(f'Invalid artifact inventory {path}')
    for name, expected in record['sha256'].items():
        if sha(path / name) != expected:
            raise ValueError(f'Invalid digest {path / name}')
    if key[-2] == 'pilot':
        progress = read(path/'progress.json')
        if (progress != dict(identity=record['identity'], history=record['history']) or
                selected(record['history']) != record['k_t'] or
                record['at_cap'] != (record['k_t'] == TEXT_CAP)):
            raise ValueError(f'Invalid selection {path}')
    return path, record


def verify_archive():
    for cell in cells(('v2_core',)):
        for k in FITS:
            if archived(cell + k):
                receipt(cell + k)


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
