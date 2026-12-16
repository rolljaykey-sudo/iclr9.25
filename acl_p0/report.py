"""Incremental MAE summaries. Predictions are never used to change training."""
import csv, io, os, tempfile, time
import numpy as np
from . import plan as p

DS={'mosi':'MOSI','sims':'CH-SIMS','mosei':'MOSEI','simsv2':'CH-SIMS v2'}
BB={'llama':'Llama-2-7B','qwen':'Qwen2.5-7B'}
CASES=[(b,d) for b in BB for d in DS if b=='qwen' or d in p.SMALL]
KEYS={'text':{'text':'T','text_raw':'T_raw'},'pair':{'two':'A','two_raw':'A_raw'},
      'v3':{'text':'internal_T','two':'B','full':'C','weighted_raw':'C_raw','two_raw':'B_raw','equal':'C_equal'},
      'single':{'single':'B1','single_raw':'B1_raw'}}
DIFF=[('T','C'),('B1','C'),('A','B'),('B','C'),('A','C'),('T','internal_T'),('internal_T','C'),('T_raw','C_raw')]


def write(name,s):
    with tempfile.NamedTemporaryFile(dir=p.ROOT,mode='w',delete=False) as f:
        f.write(s)
    os.replace(f.name,p.ROOT/name)


def save_table(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    write(name,buf.getvalue())


def matched(b,d,split):
    paths=[]
    if b=='qwen':
        paths.append((p.ROOT/'reference'/d,dict(**KEYS['v3'],single='B1')))
    for a,keys in KEYS.items():
        k=(b,a,d,'assess',0)
        if k in p.TASKS and p.done(k):
            paths.append((p.path(k),keys))
    errors={}
    for dest,keys in paths:
        with np.load(dest/(split+'.npz'),allow_pickle=False) as tab:
            np.testing.assert_array_equal(tab['seeds'],p.SEEDS)
            if not errors:
                ids,z=tab['ids'],tab['z']
                assert len(ids)==len(set(ids))==len(z)
            np.testing.assert_array_equal(ids,tab['ids'])
            np.testing.assert_allclose(z,tab['z'],rtol=0,atol=1e-7)
            for key,name in keys.items():
                if name=='B1' and d not in p.SMALL:
                    continue
                y=tab[key]
                assert name not in errors and y.shape==(3,len(z)) and np.isfinite(y).all()
                errors[name]=abs(y-z)*(1 if d.startswith('sims') else 3)
    if not errors:
        return [],[]
    assert all('$_$' in s for s in ids)
    groups,ix=np.unique([s.partition('$_$')[0] for s in ids],return_inverse=True)
    def record(name,arr):
        seeds=arr.mean(axis=1)
        return dict(backbone=b,ds=d,split=split,metric=name,clips=len(z),videos=len(groups),
                    mean=float(seeds.mean()),sd=float(seeds.std(ddof=1)),
                    **{str(s):float(v) for s,v in zip(p.SEEDS,seeds)})
    ma=[record(k,v) for k,v in errors.items()]
    delta={x+'-'+y:errors[x]-errors[y] for x,y in DIFF if x in errors and y in errors}
    if not delta:
        return ma,[]
    sizes=np.bincount(ix)
    sums=np.zeros((len(groups),len(delta)))
    np.add.at(sums,ix,np.column_stack([v.mean(axis=0) for v in delta.values()]))
    rng=np.random.default_rng(20261213)
    draws=[]
    for _ in range(50):
        sel=rng.integers(len(groups),size=(100,len(groups)))
        draws.append(sums[sel].sum(1)/sizes[sel].sum(1)[:,None])
    lo,hi=np.quantile(np.concatenate(draws),[.025,.975],axis=0)
    return ma,[dict(**record(k,v),lo=float(lo[i]),hi=float(hi[i])) for i,(k,v) in enumerate(delta.items())]


def selection():
    rows=[]
    for b,d in CASES:
        for a in ('text','v3'):
            for i in range(5):
                old=(b,a)==('qwen','v3')
                path=p.V3/d/'pilot'/str(i) if old else p.path((b,a,d,'pilot',i))
                if not (path/'fit.json').exists():
                    continue
                rec=p.read(path/'fit.json')
                for role in (['T'] if a=='text' else ['T','M']):
                    if a=='text':
                        curve={x['epoch']:x['inner_mae'] for x in rec['history']}
                    else:
                        curve={x['epoch']:x['inner_native_mae'][role] for x in rec['history']
                               if role in x['inner_native_mae']}
                    best=rec['k_'+role.lower()]
                    assert best==min(curve,key=curve.get)
                    last=max(curve)
                    assert last==({'T':5,'M':6} if d=='mosei' else {'T':6,'M':12})[role]
                    rows.append(dict(backbone=b,ds=d,arm=a,role=role,fold=i,selected=best,
                                     cap=last,at_cap=int(best==last),inner_mae=curve[best],
                                     last_change=curve[last]-curve[last-1] if last-1 in curve else '',
                                     source='archive' if old else 'new',
                                     **{f'epoch_{j}':curve.get(j,'') for j in range(1,13)}))
    save_table('selection.csv',rows)
    return rows


def audit(version):
    from . import assess,train
    assert version==p.validate()
    gate=p.read(p.ROOT/'assess.ready')
    assert p.digest(p.HERE/'assess.py')==gate['assessment']
    for path,h in gate['reference'].items():
        assert p.digest(p.ROOT/path)==h
    receipts={}
    for k in p.TASKS:
        rec=assess.verify(k,version)
        if k[3]=='assess':
            params=p.read(p.path(k)/'readout.json')
            assert params['assessment']==gate['assessment']
            assert params['sources']==rec['sources']=={str(j[-1]):p.digest(p.path(j)/'fit.json') for j in p.TASKS[k]}
        else:
            src,ix,_,_,ident=train.setup(k,version)
            assert ident==rec['identity'] and len(ix)==rec['n_fit']
            if k[3]!='pilot':
                assert [rec['k_t'],rec['k_m']]==ident['budget']
            elif k[1]=='text':
                assert rec['k_t']==min(rec['history'],key=lambda r:r['inner_mae'])['epoch']
            del src
        receipts[str(p.path(k).relative_to(p.ROOT))]=p.digest(p.path(k)/'fit.json')
    return dict(protocol=version,receipt=receipts,assessment=gate['assessment'],checked=time.time())


def progress(done):
    stages={'pilot':'选轮','oof':'折外重训','deploy':'全训练集拟合','assess':'评估'}
    done=set(done)
    counts={k:sum(x[3]==k for x in done) for k in stages}
    total={k:sum(x[3]==k for x in p.TASKS) for k in stages}
    lines=['## 训练进度','',
           '更新于 '+time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime(time.time()+28800))+'（北京时间）。数字为已完成 / 计划拟合次数，剩余包含运行中的任务。','',
           '| 骨干 | 数据集 | 独立 T | 单头 TAV | 两路监督 A | 完整 V3 | 剩余拟合 | 已评估 |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    rows=[]
    for b,d in CASES:
        vals=[BB[b],DS[d]]
        remaining=assessed=cells=0
        for a in ('text','single','pair','v3'):
            c=(b,a,d)
            if c not in p.CELLS:
                vals.append('复用' if b=='qwen' and (a=='v3' or (a=='single' and d in p.SMALL)) else '未安排')
                continue
            cells+=1
            steps=[k for k in p.TASKS if k[:3]==c]
            fits=[k for k in steps if k[3]!='assess']
            n=sum(k in done for k in fits)
            tested=c+('assess',0) in done
            assessed+=int(tested)
            remaining+=len(fits)-n
            vals.append(f'{n}/{len(fits)}'+(' ✓' if tested else ''))
            row=dict(backbone=b,ds=d,arm=a,fit_done=n,fit_total=len(fits),fit_remaining=len(fits)-n)
            for stage in stages:
                keys=[k for k in steps if k[3]==stage]
                row[stage+'_done']=sum(k in done for k in keys)
                row[stage+'_total']=len(keys)
                row[stage+'_pending']='|'.join(str(k[-1]) for k in keys if k not in done)
            rows.append(row)
        lines.append('| '+' | '.join(vals+[str(remaining),f'{assessed}/{cells}'])+' |')
    assert len(rows)==len(p.CELLS) and sum(r['fit_remaining'] for r in rows)==len(p.TASKS)-len(done)-len(rows)+counts['assess']
    save_table('progress.csv',rows)
    lines+=['',' · '.join(f'{v} {counts[k]}/{total[k]}' for k,v in stages.items())+'。','',
            '✓ 表示已完成评估。独立 T 与新训练的 V3 各含 5 次选轮、5 次折外重训及 3 次部署。A 和单头 TAV 使用对应骨干的 V3 轮次。B 从完整 V3 的两路输出重新校准，不增加拟合次数。','',
            '[逐条件剩余折号和种子](progress.csv) · [巡检快照](status.json)','',
            '## 测试集 MAE','']
    return lines


def run():
    version=p.digest(p.ROOT/'protocol.json')
    done=[k for k in p.TASKS if p.done(k)]
    failed=[k for k in p.TASKS if (p.path(k)/'failure.json').exists()]
    fits=[k for k in done if k[3]!='assess']
    count=len(done)-len(fits)
    elapsed=sum(p.read(p.path(k)/'fit.json')['elapsed_seconds'] for k in fits)
    ma,ci=[],[]
    for b,d in CASES:
        for split in ('valid','test'):
            m,c=matched(b,d,split)
            ma+=m
            ci+=c
    save_table('metrics.csv',ma)
    save_table('comparisons.csv',ci)
    pilots=selection()
    summary=progress(done)
    verified=None
    if len(done)==len(p.TASKS) and not failed:
        verified=audit(version)
        expected={(b,d,split,x+'-'+y) for b,d in CASES for split in ('valid','test')
                  for x,y in DIFF if d in p.SMALL or x not in ('B1','A')}
        assert {(r['backbone'],r['ds'],r['split'],r['metric']) for r in ci}==expected
        assert len(ci)==len(expected)
        assert len(pilots)==90
        verified['tables']={f:p.digest(p.ROOT/f) for f in ('metrics.csv','comparisons.csv','selection.csv','progress.csv')}
        p.save(p.ROOT/'verified.json',verified)
    flag='已完成并核验' if verified else '进行中'
    lines=['# OnePass v3 · ACL P0','',f'{flag}。已完成 {len(fits)}/152 次拟合、{count}/14 组评估。'
           f'有 {len(failed)} 项异常。已完成拟合记录的训练时间合计 {elapsed/3600:.2f} GPU 小时。','',
           *summary,
           '每组先用训练集五折折外预测校准，再评估三个独立部署种子。表内为原量纲 MAE，越小越好。空格表示结果尚未产生或该条件未安排。Qwen 的 B1、内部 T、B、C 来自已有检查点。','',
           '| 骨干 | 测试集 | 独立 T | B1 | A | B | C | 内部 T |','|---|---|---:|---:|---:|---:|---:|---:|']
    def key(row):
        return row['backbone'],row['ds']
    for b,d in CASES:
        vals={r['metric']:f"{r['mean']:.5f}" for r in ma if key(r)==(b,d) and r['split']=='test'}
        lines.append('| '+' | '.join([BB[b],DS[d]]+[vals.get(k,'') for k in ('T','B1','A','B','C','internal_T')])+' |')
    lines+=['','独立 T 仅训练文本。B1 为仅 TAV 的单头。A 仅监督 T 和 TAV，保留布局。B 从四路模型取 T 和 TAV 并重新校准。C 是完整四路静态加权。内部 T 仅用四路模型的文本输出重新校准。','',
            '## 测试集配对差值与 95% 区间','',
            '正值表示减号右侧模型的 MAE 更低。T−C 检验多模态净增益。A−B 衡量辅助监督的影响，B−C 衡量额外读出及其校准的影响。A−C 为总效应。','',
            '| 骨干 | 数据集 | 比较 | MAE 差 | 95% 区间 |','|---|---|---|---:|---:|']
    for r in ci:
        if r['split']=='test' and r['metric'] in {u+'-'+v for u,v in DIFF[:6]}:
            b,d=key(r)
            lines.append(f"| {BB[b]} | {DS[d]} | {r['metric']} | {r['mean']:+.5f} | [{r['lo']:+.5f}, {r['hi']:+.5f}] |")
    lines+=['','先对三个种子的逐片段绝对误差差值取均值，再以来源视频为单位配对重采样 5,000 次，保留组内所有片段。区间反映固定模型下的来源组抽样波动，未校正多重比较。Qwen 测试集曾用于前期分析，当前结果应按事后补实验解读。','',
            '[验证集、测试集、种子和标准差](metrics.csv) · [所有配对比较](comparisons.csv) · [实验说明](../acl_p0/README.md)','',
            '原始读出列 T_raw 为回归分数，C_raw 对回归分数沿用已拟合的四路静态权重。两者都省去直方图融合。']
    lines+=['','## 文本选轮检查','',
            '每个单元列出已经选中预算上限的折数及已完成的折数。MOSEI 的上限为 5 轮，其他数据集为 6 轮。'
            '若多折在上限处仍有改善，增益应限定为当前预算下的比较。'
            '[完整内层曲线与多模态选轮](selection.csv)','',
            '| 骨干 | 数据集 | 独立 T | V3 内部 T |','|---|---|---:|---:|']
    for b,d in CASES:
        counts=[]
        for arm in ('text','v3'):
            group=[r for r in pilots if key(r)==(b,d) and r['arm']==arm and r['role']=='T']
            counts.append(str(sum(r['at_cap'] for r in group))+'/'+str(len(group)) if group else '')
        lines.append('| '+' | '.join([BB[b],DS[d]]+counts)+' |')
    if failed:
        lines+=['','## 待诊断']+['- '+str(p.path(k).relative_to(p.ROOT)) for k in failed]
    write('report.md','\n'.join(lines)+'\n')
    print(time.ctime(),flag,len(fits),count,'failures',len(failed),flush=True)
    return set(done)


if __name__=='__main__':
    for _ in range(3):
        snapshot=run()
        if not any(p.done(k) for k in p.TASKS if k not in snapshot):
            break
