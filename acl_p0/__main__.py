"""Portable entry point for the recorded P0 task graph. No cluster submission."""
import argparse
import os

from . import plan as p


def initialize():
    from . import assess
    (p.ROOT / 'locks').mkdir(parents=True, exist_ok=True)
    with p.lock('initialize') as own:
        if not own:
            raise RuntimeError('Another process is preparing references.')
        if not (p.ROOT / 'protocol.json').exists():
            p.save(p.ROOT / 'protocol.json', p.protocol())
        version = p.validate()
        gate = p.ROOT / 'assess.ready'
        if gate.exists():
            stored = p.read(gate)
            assert stored['assessment'] == p.digest(p.HERE / 'assess.py')
            for name, sha in stored['reference'].items():
                assert p.digest(p.ROOT / name) == sha, name
            return version
        refs = {}
        for ds in (*p.SMALL, 'mosei', 'simsv2'):
            for split in ('valid', 'test'):
                print(ds, split, assess.reference(ds, split), flush=True)
            for filename in ('valid.npz', 'test.npz', 'readout.json'):
                file = p.ROOT / 'reference' / ds / filename
                refs[str(file.relative_to(p.ROOT))] = p.digest(file)
        p.save(gate, dict(assessment=p.digest(p.HERE / 'assess.py'), reference=refs))
        return version


def run_worker(once):
    import gc
    import torch
    from comor_v2.stage3.training import _device
    from . import assess, train

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Use one visible BF16-capable GPU per worker.')
    version = p.validate()
    gate = p.ROOT / 'assess.ready'
    if not gate.exists():
        raise RuntimeError('Run python -m acl_p0 init first.')
    assert p.read(gate)['assessment'] == p.digest(p.HERE / 'assess.py')
    device = _device()
    while not (p.ROOT / 'pause').exists():
        for key in p.ready():
            with p.lock('-'.join(map(str, key))) as own:
                if not own or p.done(key):
                    continue
                p.path(key).mkdir(parents=True, exist_ok=True)
                print('Starting', key, flush=True)
                fn = assess.evaluate if key[3] == 'assess' else train.fit
                fn(key, device, version)
                print('Completed', key, flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            break
        else:
            return
        if once:
            return


def main():
    if not __debug__:
        raise SystemExit('Run without -O to keep validation enabled.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['status', 'init', 'run', 'report'])
    parser.add_argument('--once', action='store_true', help='Process at most one ready task.')
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if args.action == 'init':
        print('Protocol', initialize())
    elif args.action == 'run':
        run_worker(args.once)
    elif args.action == 'report':
        from . import report
        p.validate()
        if not (p.ROOT / 'assess.ready').exists():
            raise SystemExit('Initialize the reference predictions first.')
        with p.lock('report') as own:
            if own:
                report.run()
    else:
        for cell in p.CELLS:
            fits = [k for k in p.TASKS if k[:3] == cell and k[3] != 'assess']
            print(*cell, sum(map(p.done, fits)), '/', len(fits), 'assessed',
                  p.done(cell + ('assess', 0)))


if __name__ == '__main__':
    main()
