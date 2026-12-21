"""Fixed study matrix and static dependency graph. No model imports."""
import onepass_paths as paths
from pathlib import Path
import hashlib,json,os,time
from tempfile import NamedTemporaryFile
from contextlib import contextmanager
import fcntl

HERE=Path(__file__).resolve().parent
PROJ=HERE.parent
ROOT=paths.OUTPUT/'outputs_acl_p0'
V3=paths.OUTPUT/'outputs_stage3_v3'/'onepass_v3'
SEEDS=(1111,2222,3333)
SMALL=('mosi','sims')
CELLS=[('llama',arm,d) for d in SMALL for arm in ('v3','text','single','pair')]
CELLS+=[('qwen','text',d) for d in (*SMALL,'simsv2','mosei')]+[('qwen','pair',d) for d in SMALL]
def path(k):
    return ROOT.joinpath(*map(str,k))
def done(k):
    return (path(k)/'fit.json').exists()
def read(p):
    return json.loads(p.read_text())
def save(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode='w',dir=p.parent,delete=False) as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,p)

@contextmanager
def lock(name):
    (ROOT/'locks').mkdir(parents=True,exist_ok=True)
    with (ROOT/'locks'/name).open('a') as f:
        try:
            fcntl.lockf(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            try:
                yield True
            finally:
                fcntl.lockf(f,fcntl.LOCK_UN)


def graph():
    tasks={}
    for bb,a,d in CELLS:
        cell=(bb,a,d)
        pilots=[(bb,'v3' if a in ('single','pair') else a,d,'pilot',i) for i in range(5)]
        if a in ('text','v3'):
            for k in pilots:
                tasks[k]=[]
        if bb=='qwen' and a=='pair':
            pilots=[]
        fits=[]
        for i in (*SEEDS,*range(5)):
            k=cell+('deploy' if i in SEEDS else 'oof',i)
            deps=pilots if i in SEEDS else pilots[i:i+1]
            tasks[k]=deps
            fits.append(k)
        tasks[cell+('assess',0)]=fits
    assert all(k in tasks for v in tasks.values() for k in v)
    assert len(tasks)==166
    return tasks

TASKS=graph()

def priority(k):
    bb,a,d,s,i=k
    if s=='assess':
        return (0,)
    if (path(k)/'last.pt').exists() or (path(k)/'resume_v3/cursor.json').exists():
        return (1,)
    if s=='pilot':
        return (2,i,0 if a=='v3' else 1,('mosi','sims','mosei','simsv2').index(d),bb)
    return (3, i if i<5 else -1, 0 if d=='mosei' else 1, d, a, bb, i)

def ready(include_assess=True):
    finished={k for k in TASKS if done(k)}
    for k in sorted((k for k,v in TASKS.items() if k not in finished and
                     (include_assess or k[3]!='assess') and all(j in finished for j in v)),key=priority):
        if not (path(k)/'failure.json').exists():
            yield k


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def protocol():
    files=[HERE/(f+'.py') for f in ('models','loss','train','plan')]
    files.extend([PROJ/'p0v3/ensemble.py',PROJ/'p0v3/controls.py',V3/'protocol.json'])
    models={}
    for rel in ['Meta/Llama-2-7b-hf','Qwen/Qwen2.5-7B']:
        folder=paths.MODELS/rel
        idx=folder/'model.safetensors.index.json'
        models[rel]=dict(config=digest(folder/'config.json'),tokenizer=digest(folder/'tokenizer.json'),
            index=digest(idx),shards={f:[(folder/f).stat().st_size,(folder/f).stat().st_mtime_ns]
            for f in set(read(idx)['weight_map'].values())})
    return dict(backbones=models,cells=[list(k) for k in CELLS],seeds=list(SEEDS),
                code={str(p.relative_to(paths.OUTPUT if p==V3/"protocol.json" else PROJ)):digest(p) for p in files},
                training=len(TASKS)-len(CELLS),assessments=len(CELLS))

def validate():
    assert read(ROOT/'protocol.json')==protocol(),'Training protocol changed'
    from p0v3.common import check_base
    check_base()
    return digest(ROOT/'protocol.json')

if __name__=='__main__':
    import sys
    if '--seal' in sys.argv:
        with lock('seal') as got:
            assert got
            if not (ROOT/'protocol.json').exists():
                save(ROOT/'protocol.json',protocol())
        print(validate())
    else:
        for c in CELLS:
            keys=[k for k in TASKS if k[:3]==c and k[3]!='assess']
            print(*c,sum(done(k) for k in keys),'/',len(keys),'evaluation',done(c+('assess',0)))
