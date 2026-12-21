"""Read progress without opening model weights or test features."""
from . import common as c


def done(key):
    return c.archived(key) or (c.folder(key) / 'fit.json').is_file()


def lines():
    for cell in c.cells():
        keys = [cell+k for k in c.fits(cell)]
        new = [k for k in keys if not c.archived(k)]
        count = sum(map(done, new))
        key = cell+c.ASSESS
        result = c.folder(key)/'fit.json'
        state = 'complete' if done(key) else 'pending'
        label = ' / '.join(cell)
        yield f'{label} {count}/{len(new)} new fits, {len(keys)-len(new)} archived, assessment {state}'
        for k in [*new, key]:
            path = c.folder(k)
            if done(k):
                continue
            if (path/'failure.json').is_file():
                yield f'  {k[3]} {k[4]} failed, see {path.relative_to(c.ROOT)}/failure.json'
            elif (path/'progress.json').is_file():
                rec = c.read(path/'progress.json')
                kt, km = rec['identity']['clocks']
                yield f"  {k[3]} {k[4]} epoch {len(rec['history'])}/{km or kt}"
        if result.exists():
            rec = c.read(result)
            for split in ('valid', 'test'):
                r = rec[split]
                ci = ', '.join(f"{ref} {v['gain']:+.5f} [{v['low']:+.5f}, {v['high']:+.5f}]"
                               for ref, v in r['comparisons'].items())
                yield f"  {split} MAE {r['mae']:.5f}, gains vs {ci}"
    for path in sorted((c.ROOT/'locks').glob('*.lock')):
        if path.stem == 'report-write':
            continue
        try:
            owner = c.read(path)
            yield f"active {path.stem} job {owner['job']} host {owner['host']} pid {owner['pid']}"
        except FileNotFoundError:
            continue
        except ValueError:
            yield f'active {path.stem} metadata pending'


if __name__ == '__main__':
    print(*lines(), sep='\n')
