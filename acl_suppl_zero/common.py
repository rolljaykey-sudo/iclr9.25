"""Input integrity, aligned archives, and output-only atomic publication."""
import onepass_paths as paths
from contextlib import contextmanager
import csv
import io
import json
import os
from pathlib import Path
import socket

import numpy as np
from comor_v2.stage3 import data, protocol as pr, training as tr
from comor_v2.stage3_pure import STAGE3A
from p0v3 import scoring as sc
from p0v3.common import ROLES, SEEDS, V3, TEST, check_base, npz, read, sha

from . import PROJECT, OUT

DS = ('mosi', 'mosei', 'sims', 'simsv2')
SMALL = ('mosi', 'sims')
ACL = paths.OUTPUT / 'outputs_acl_p0'
P0 = paths.OUTPUT / 'outputs_p0v3'
DIRECT = paths.OUTPUT / 'outputs_mca_control/MCA'
NO = paths.OUTPUT / 'outputs_no_ssd_ablation'
REPORT = paths.REPORTS / 'comor_v3_check_20261213'
PINS = {}  # Local runs use fit receipts and first-read digests.
CHECKED = {}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(path, digest=None):
    if digest is None:
        if path not in PINS:
            PINS[path] = sha(path)
        digest = PINS[path]
    require(sha(path) == digest, f'SHA-256 mismatch at {path}')
    CHECKED[os.path.relpath(path, PROJECT)] = digest
    return path


def protocol_check():
    verify(V3 / 'protocol.json')
    check_base()
    index = read(verify(ACL / 'verified.json'))
    protocol = read(verify(ACL / 'protocol.json', index['protocol']))
    for name, expected in protocol['code'].items():
        verify((paths.OUTPUT if name.startswith('outputs_') else PROJECT) / name, expected)
    verify(PROJECT / 'acl_p0/assess.py', index['assessment'])


def backbone(bb):
    meta = read(ACL / 'protocol.json')['backbones']
    name = {'llama': 'Meta/Llama-2-7b-hf', 'qwen': 'Qwen/Qwen2.5-7B'}[bb]
    path = paths.MODELS / name
    for key, file in [('config', 'config.json'), ('tokenizer', 'tokenizer.json'),
                      ('index', 'model.safetensors.index.json')]:
        verify(path / file, meta[name][key])
    for file, stamp in meta[name]['shards'].items():
        stat = (path / file).stat()
        require([stat.st_size, stat.st_mtime_ns] == stamp, file)


def receipt(directory):
    path = directory / 'fit.json'
    if ACL in directory.parents:
        index = read(verify(ACL / 'verified.json'))
        key = str(directory.relative_to(ACL))
        rec = read(verify(path, index['receipt'][key]))
        require('/'.join(map(str, rec['identity']['key'])) == key and
                rec['identity']['protocol'] == index['protocol'], key)
    else:
        rec = read(verify(path))
        ds, kind, index = directory.parts[-3:]
        if kind == 'assess':
            require((rec['arm'], rec['ds']) == (directory.parts[-4], ds), path)
            verify(PROJECT / 'p0v3/scoring.py', rec['code']['scoring'])
        else:
            ident = rec['identity']
            require((ident['dataset'], ident['kind'], ident['index'], ident['code']) ==
                    (ds, kind, int(index), sha(V3 / 'protocol.json')), path)
            if V3 not in directory.parents:
                require(ident['arm'] == directory.parts[-4], path)
    return rec


def artifact(directory, name):
    record = receipt(directory)
    if 'sha256' in record:
        digest = record['sha256'][name]
    else:
        digest = record[{'readout.json': 'readout', 'test_results.npz': 'results'}[name]]
    return verify(directory / name, digest)


def readout(root):
    dest = root / 'assess/0'
    meta = read(artifact(dest, 'readout.json'))
    links = meta.get('sources', meta.get('source'))
    rec = receipt(dest)
    require(links == rec.get('sources', rec.get('source')) and len(links) == 8, dest)
    for kind, indices in [('oof', range(5)), ('deploy', SEEDS)]:
        for i in indices:
            key = f'{kind}/{i}' if f'{kind}/{i}' in links else str(i)
            verify(root / kind / str(i) / 'fit.json', links[key])
    return meta


def checkpoint(root, seed):
    directory = root / 'deploy' / str(seed)
    cp = tr._load(artifact(directory, 'checkpoint.pt'))
    require(cp['identity'] == receipt(directory)['identity'] and cp['identity']['seed'] == seed, root)
    return cp


def source(ds, split, view='T'):
    if split == 'test':
        directory = paths.OUTPUT / 'outputs_stage3_mid/prepared_4ds' / ds / 'prepare/test'
    else:
        directory = STAGE3A / ds / 'prepare' / split
    manifest = read(verify(directory / 'manifest.json'))
    require(manifest.get('registered_sha256', manifest.get('raw_sha256')) == pr.DATASETS[ds]['sha256'], ds)
    part = directory / split
    for name in ('ids.json', 'transcripts.json', 'M.npy'):
        verify(part / name)
    if view == 'G':
        verify(part / 'quality.npy')
        for name in ('audio', 'vision'):
            verify(part / name / 'index.npy')
            for p in (part / name).glob('*.f32'):
                verify(p)
    if split == 'test':
        return data._ReleasedPart(directory, split, view)
    return sc.prepared(ds, split, view)


def scale(ds):
    return pr.DATASETS[ds]['scale']


def align(tab, ids, z=None, presence=None, seeds=False):
    require(np.array_equal(tab['ids'], ids) and len(set(ids)) == len(ids), 'ID mismatch or duplicate')
    if z is not None:
        np.testing.assert_allclose(tab['z'], z, atol=1e-8, rtol=0)
    if presence is not None:
        np.testing.assert_array_equal(tab['presence'], presence)
    if seeds:
        np.testing.assert_array_equal(tab['seeds'], SEEDS)
    return tab


def donor(ds, seed, ids, z, presence, repeat=False):
    path = REPORT / (('repeat_' if repeat else '') + f'{ds}_{seed}.npz')
    tab = npz(verify(path))
    ix, d = tab['ix'], tab['donor']
    require((tab['ds'].item(), tab['seed'].item()) == (ds, seed), path)
    np.testing.assert_array_equal(ix, np.flatnonzero(presence.all(1)))
    align(tab, np.asarray(ids)[ix])
    np.testing.assert_allclose(tab['y'], z[ix] * scale(ds), atol=1e-7, rtol=0)
    np.testing.assert_array_equal(np.sort(d), np.arange(len(ix)))
    groups = sc.rr._groups(tab['ids'])
    require((groups[d] != groups).all(), path)
    verify(V3 / ds / 'readouts/fits.json', tab['fit_hash'].item())
    cp = artifact(V3 / ds / 'deploy' / str(seed), 'checkpoint.pt')
    require(sha(cp) == tab['checkpoint'].item(), path)
    return tab, sha(path)


def gpu(require_3090=False):
    import torch
    require(torch.cuda.device_count() == 1,
            'Requires one visible GPU')
    device = tr._device()
    if require_3090:
        require(torch.cuda.get_device_name(device).endswith('RTX 3090'), 'Requires RTX 3090')
    return device


@contextmanager
def claim(name):
    path = OUT / 'locks' / (name + '.lock')
    path.parent.mkdir(exist_ok=True, parents=True)
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(dict(pid=os.getpid(), host=socket.gethostname(), job=os.environ.get('SLURM_JOB_ID', 'local')), stream)
            stream.flush()
            os.fsync(stream.fileno())
        yield
    finally:
        path.unlink()


def write(name, text):
    path = (OUT / name).resolve()
    require(OUT in path.parents, path)
    with data.atomic_binary(path) as stream:
        stream.write(text.encode('utf-8'))


def save(name, obj):
    write(name, json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')


def export(name, rows):
    require(rows, name)
    buf = io.StringIO()
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(buf, fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    write(name + '.csv', buf.getvalue())


def table(rows, fields):
    names = fields.split()
    def fmt(x):
        if isinstance(x, str):
            try:
                x = float(x)
            except ValueError:
                return x
        return f'{x:.6g}' if isinstance(x, float) else str(x)
    return '\n'.join('| ' + ' | '.join(line) + ' |' for line in
                     [names, ['---'] * len(names), *[[fmt(r[k]) for k in names] for r in rows]])
