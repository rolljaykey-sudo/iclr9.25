"""Read-only progress from atomic receipts and last published epoch records."""
from .common import ARMS, DATA, FITS, ROOT, folder, read


def state(key):
    path = folder(key)
    if (path / 'fit.json').is_file():
        return 'done'
    if (path / 'failure.json').is_file():
        return 'failed'
    owner = path / 'owner.json'
    if not owner.exists():
        return 'pending'
    job = read(owner)['job']
    steps = path / 'progress.json'
    if steps.exists():
        data = read(steps)
        return f"last job {job}, epoch {len(data['history'])}/{data['identity']['clocks'][1]}"
    return f'last job {job} started'


def lines():
    for ds in DATA:
        for arm in ARMS:
            jobs = [(k, i, state((arm, ds, k, i))) for k, i in FITS]
            count = sum(s == 'done' for _, _, s in jobs)
            yield f"{ds} {arm} {count}/8 fits complete, assessment {state((arm, ds, 'assess', 0))}"
            for kind, i, status in jobs:
                if status not in ('done', 'pending'):
                    yield f'  {kind} {i} {status}'
        path = ROOT / f'interaction_{ds}.json'
        if path.exists():
            d = read(path)['test']['contrasts']['Delta_SSD']
            yield f"{ds} test Delta_SSD {d['estimate']:+.5f} [{d['low']:+.5f}, {d['high']:+.5f}]"
        else:
            yield f'{ds} interaction pending'


if __name__ == '__main__':
    print(*lines(), sep='\n')
