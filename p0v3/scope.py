"""Hold standard scheduler claims for withdrawn, not-yet-started tasks of pre-change processes."""
import fcntl
import time
from pathlib import Path
from .report import ROOT,ARMS,SEEDS
KEEP=('mosi','sims')
EXCLUDED=('mosei','simsv2')


def guard():
    claims={}
    while not (ROOT/'verified.json').exists() and not (ROOT/'release-scope').exists():
        locked=busy=committed=0
        for a in ARMS:
            for ds in EXCLUDED:
                for i in (*SEEDS,*range(5),'assessment'):
                    kind='deploy' if i in SEEDS else ('assess' if i=='assessment' else 'oof')
                    i=0 if kind=='assess' else i
                    if (ROOT/a/ds/kind/str(i)/'fit.json').exists():
                        committed+=1
                        continue
                    path=ROOT/'locks'/f'{a}-{ds}-{kind}-{i}.lock'
                    if path not in claims:
                        h=path.open('a+b')
                        try:
                            fcntl.lockf(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:
                            h.close()
                            busy+=1
                            continue
                        claims[path]=h
                    locked+=1
        if not (ROOT/'scope.active').exists() or (ROOT/'scope.active').read_text()!=f'{locked} locked, {busy} in progress, {committed} already committed':
            (ROOT/'scope.active').write_text(f'{locked} locked, {busy} in progress, {committed} already committed')
            print(time.ctime(),(ROOT/'scope.active').read_text(),flush=True)
        time.sleep(5)


if __name__=='__main__':
    guard()
