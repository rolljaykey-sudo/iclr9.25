"""Read-only snapshot of fit progress, evaluation and timing."""
from .common import DATA, FITS, BENCH, ROOT, folder, read


def state(key):
    path = folder(key)
    if (path / 'fit.json').is_file():
        return 'done'
    if (path / 'failure.json').is_file():
        return 'failed'
    owner = path / 'owner.json'
    if not owner.exists():
        return 'pending'
    # An owner file can outlive a preempted process.
    job = read(owner)['job']
    steps = path / 'progress.json'
    if steps.exists():
        data = read(steps)
        return f"job {job} epoch {len(data['history'])}/{data['identity']['clocks'][1]}"
    return f'job {job} started'


def lines():
    for ds in DATA:
        jobs = [(k, i, state((ds, k, i))) for k, i in FITS]
        count = sum(s == 'done' for _, _, s in jobs)
        yield f"{ds} {count}/8 fits complete, assessment {state((ds, 'assess', 0))}"
        for kind, i, status in jobs:
            if status not in ('done', 'pending'):
                yield f'  {kind} {i} {status}'
    yield f'Benchmark {state(BENCH)}'
    for ds in DATA:
        count = len(list((ROOT / 'efficiency' / ds).glob('q*_b*.json')))
        if count:
            yield f'  {ds} {count}/9 groups'


if __name__ == '__main__':
    print(*lines(), sep='\n')
