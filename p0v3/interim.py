"""Matched uncalibrated, equal-weight validation comparisons using completed checkpoints."""
import numpy as np
from .report import ROOT,BASE,ARMS,DATA,DISPLAY,SEEDS,table,atomic,writecsv


def read(path,ids):
    with np.load(path) as r:
        assert np.array_equal(ids,r['ids'])
        return np.stack([r[b] for b in ('T','TA','TV','TAV')]).astype(float)


def rows(ds):
    base=BASE/ds
    data=[]
    for s in SEEDS:
        with np.load(base/'readouts'/f'valid_{s}.npz') as r:
            ids,y,p=r['ids'],r['z'],r['presence'].all(1)
        reference=read(base/'deploy'/str(s)/'valid.npz',ids)
        if data:
            assert np.array_equal(data[0][0],ids) and np.array_equal(data[0][1],y)
        data.append((ids,y,p,reference))
    out=[]
    for a in ARMS:
        seeds=[]
        err=[]
        corr=[]
        mae=[]
        refs=[]
        for s,(ids,y,p,ref) in zip(SEEDS,data):
            f=ROOT/a/ds/'deploy'/str(s)
            if not (f/'fit.json').exists():
                continue
            seeds.append(s)
            x=read(f/'valid.npz',ids)
            scale=3. if ds in ('mosi','mosei') else 1.
            ave=scale*abs(x.mean(0)-y)
            reference=scale*abs(ref.mean(0)-y)
            err.append(ave-reference)
            mae.append(ave.mean())
            refs.append(reference.mean())
            corr.append(np.corrcoef(abs(x[:,p]-y[p]))[np.triu_indices(4,1)].mean())
        if not seeds:
            continue
        delta=np.mean(err,0)
        _,idx=np.unique([i.partition('$_$')[0] for i in ids],return_inverse=True)
        n=1+idx.max()
        rng=np.random.default_rng(20261213)
        picks=rng.integers(n,size=(5000,n))
        ci=np.quantile(np.bincount(idx,weights=delta)[picks].sum(1)/np.bincount(idx)[picks].sum(1),[.025,.975])
        out.append(dict(dataset=ds,arm=a,seeds=','.join(map(str,seeds)),n=len(y),mae=np.mean(mae),v3=np.mean(refs),
                        delta=delta.mean(),lo=ci[0],hi=ci[1],corr=np.mean(corr)))
    return out


def refresh():
    allrows=[]
    lines=['# 未校准的等权验证对照','',
        '每个变体只与已经训练完成的相同种子 V3 比较。原始预测头按算术平均融合。B1 存储四份相同预测。未做温度校准、静态权重拟合或测试集选模。差值为对照减 V3，正值有利于 V3。95% 区间按视频配对，未校正多重比较。正式 OOF 结果请看[主报告](report.md)。','']
    for ds in DATA:
        results=rows(ds)
        if not results:
            continue
        allrows+=results
        lines+=['## '+DISPLAY[ds],'']
        lines+=table(['变体','种子','对照 MAE','V3 MAE','差值','95% 区间'],
            [[r['arm'],r['seeds'],f"{r['mae']:.5f}",f"{r['v3']:.5f}",f"{r['delta']:+.5f}",
              f"[{r['lo']:+.5f}, {r['hi']:+.5f}]"] for r in results])
    if allrows:
        writecsv('interim.csv',allrows)
        atomic('interim.md','\n'.join(lines))


if __name__=='__main__':
    refresh()
