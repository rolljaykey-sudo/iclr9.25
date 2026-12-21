"""One GPU per worker. filesystem record locks prevent duplicate fits across allocations."""
from contextlib import ExitStack
import gc,os,socket,time,traceback,sys,subprocess
from . import plan as p


def active_name(key):
    return '-'.join(map(str,key))


def take(device,version,deadline):
    from .train import fit
    first='--text-pilot' in sys.argv
    remaining='--remaining-text-pilots' in sys.argv
    held='--text-oof' in sys.argv
    score='--text-deploy' in sys.argv
    mosi='--qwen-mosi-text' in sys.argv
    simsfold='--qwen-sims-oof1' in sys.argv
    short=first or remaining or held or score
    if mosi or simsfold:
        assert not short
        assert not simsfold or ('--once' in sys.argv and not mosi)
    if short:
        assert sum((first,remaining,held,score))==1
        assert not first or '--once' in sys.argv
        cell=('llama','text','mosi')
        if held:
            allowed={cell+('oof',i) for i in range(5)}
        elif score:
            allowed={cell+('deploy',s) for s in p.SEEDS}|{cell+('assess',0)}
        else:
            allowed={cell+('pilot',i) for i in ([0] if first else range(1,5))}
    for k in p.ready((p.ROOT/'assess.ready').exists()):
        if short and k not in allowed:
            continue
        if mosi and (k[:3]!=('qwen','text','mosi') or k[3]=='pilot'):
            continue
        if simsfold and k!=('qwen','text','sims','oof',1):
            continue
        budget=5*3600 if k[2]=='mosei' else 2*3600
        # Evaluation restores the three fixed checkpoints for inference only.
        if k[3]=='assess':
            budget=30*60 if k[2]=='mosei' else 12*60
        if mosi:
            budget={'deploy':18*60,'oof':15*60,'assess':9*60}[k[3]]
        if simsfold:
            budget=13*60
        if time.time()>deadline-(900 if short else budget):
            continue
        dest=p.path(k)
        with ExitStack() as stack:
            if not stack.enter_context(p.lock(active_name(k))) or p.done(k) or (dest/'failure.json').exists():
                continue
            if k[1:2]==('v3',) and k[3]=='pilot':
                if not any(stack.enter_context(p.lock('pilot-slot-'+str(i))) for i in range(3)):
                    continue
            assert p.digest(p.ROOT/'protocol.json')==version
            owner=dict(task=list(k),start=time.time(),job=os.environ.get('SLURM_JOB_ID', 'local'),
                       host=socket.gethostname(),pid=os.getpid())
            p.save(dest/'owner.json',owner)
            print(time.ctime(),'START',k,owner,flush=True)
            try:
                if k[3]=='assess':
                    from .assess import evaluate
                    evaluate(k,device,version)
                else:
                    fit(k,device,version)
                print(time.ctime(),'DONE',k,flush=True)
            except Exception:
                traceback.print_exc()
                p.save(dest/'failure.json',dict(**owner,error=traceback.format_exc()))
                return -1
            return 1
    return 0


def run():
    import torch
    from comor_v2.stage3.training import _device
    assert torch.cuda.device_count()==1
    device=_device()
    assert torch.cuda.is_bf16_supported()
    print(time.ctime(),os.environ.get('SLURM_JOB_ID', 'local'),socket.gethostname(),
          torch.cuda.get_device_name(),torch.__version__,flush=True)
    version=p.validate()
    deadline=float('inf')
    bad=0
    while not (p.ROOT/'pause').exists():
        rc=take(device,version,deadline)
        gc.collect()
        torch.cuda.empty_cache()
        bad=bad+1 if rc<0 else 0
        if (p.HERE/'report.py').exists() and (p.ROOT/'assess.ready').exists():
            with p.lock('report') as mine:
                if mine:
                    result=subprocess.run([sys.executable,'-B','-m','acl_p0.report'],check=False)
                    if result.returncode:
                        print(time.ctime(),'report error',result.returncode,flush=True)
        if rc==0 or '--once' in sys.argv or bad>=2:
            break
    if bad:
        sys.exit(2)
    print(time.ctime(),'worker finished',flush=True)


if __name__=='__main__':
    if (p.ROOT/'verified.json').exists() or (p.ROOT/'pause').exists():
        print('No further tasks requested',flush=True)
    else:
        run()
