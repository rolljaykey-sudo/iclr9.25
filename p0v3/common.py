import onepass_paths as paths
import os
from pathlib import Path
import numpy as np
from comor_v2.stage3 import protocol as pr
from comor_v2.stage3_v3 import runner as v3
from comor_v2.stage3_v3 import ROLES
from .controls import ARCH

ROOT = paths.OUTPUT / 'outputs_p0v3'
PKG = Path(__file__).resolve().parent
SEEDS = pr.SEEDS
DATA = ('mosi','simsv2','sims','mosei')
V3 = v3.OUT
TEST = V3.parent / 'test_eval' / 'onepass_v3'
read, save = pr.read_json, pr.atomic_json
sha = pr.file_hash


def version(arm):
    modules = ['common','controls','fit']
    if arm.startswith('B'):
        modules.append('ensemble')
    return pr.fingerprint({**{k: sha(PKG / (k+'.py')) for k in modules},
                           'original': sha(V3/'protocol.json'), 'arm':arm})


def check_base():
    main = pr.PROJECT / 'comor_v2'
    reg = read(V3/'protocol.json')
    for group,directory in [('code',main/'stage3_v3'),('shared_code',main)]:
        for f, expected in reg[group].items():
            if sha(directory/f) != expected:
                raise ValueError('V3 dependency changed: '+f)


def verified(path, name):
    receipt = read(path/'fit.json')
    if sha(path/name) != receipt['sha256'][name]:
        raise ValueError(str(path/name))
    return path/name


def npz(file):
    with np.load(file,allow_pickle=False) as h:
        return {k:h[k] for k in h.files}


def test_source(ds, view):
    from scripts.eval_s3_mid_test import PREP_ROOT, s3data
    return s3data._ReleasedPart(PREP_ROOT / ds / 'prepare' / 'test','test',view)


def keys():
    # Prioritize screening then balance the longest (MOSEI) folds across available workers.
    for ds in DATA[:2]:
        for a in ARCH:
            yield a, ds, 'deploy', SEEDS[0]
    for ds in DATA[:2]:
        for i in (*SEEDS[1:], *range(5)):
            for a in ARCH:
                yield a, ds, 'deploy' if i in SEEDS else 'oof', i
    for i in (*SEEDS,4,3,2,1,0):
        for a in ARCH:
            for ds in ('mosei','sims'):
                yield a, ds, 'deploy' if i in SEEDS else 'oof', i


def folder(key):
    arm,ds,kind,index = key
    return ROOT / arm / ds / kind / str(index)
