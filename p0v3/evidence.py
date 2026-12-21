"""Paired post-hoc contrasts of committed predictions, without model imports or fitting."""
import onepass_paths as paths
import numpy as np
from .report import ROOT, BASE, DATA, ARMS, DISPLAY, SEEDS, table, atomic, get, writecsv, hash_file, readcsv

CHECK = paths.REPORTS / 'comor_v3_check_20261213'
PAIRS = [
    ('B3','B4','四个全模态查询与保留文本监督的对照'),
    ('B4','V3','保留文本预测，改变其余三个查询'),
    ('C3','V3','开放 TA 和 TV 跨模态访问'),
    ('D1','D2','持续训练时阻断 K/V 梯度'),
    ('D3','V3','冻结方案下阻断 K/V 梯度'),
    ('D1','D3','接通梯度时采用冻结方案'),
    ('D2','V3','阻断梯度时采用冻结方案'),
]


def load(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def ci(ids,delta):
    # Exact grouping, random stream and micro-average convention used for the main results.
    parts=[s.partition('$_$') for s in ids]
    assert all(a and b and c for a,b,c in parts)
    groups=np.unique([p[0] for p in parts],return_inverse=True)[1]
    sizes=np.bincount(groups)
    sums=np.bincount(groups,weights=delta)
    rng=np.random.default_rng(20261213)
    idx=rng.integers(len(sizes),size=(5000,len(sizes)))
    return np.quantile(sums[idx].sum(1)/sizes[idx].sum(1),[.025,.975])


def comparisons(ds, out, diversity):
    err={}
    scale={'mosi':3.,'sims':1.}[ds]
    for a in ARMS:
        d=ROOT/a/ds/'assess'/'0'
        if not (d/'fit.json').exists():
            continue
        row=get(d/'fit.json')
        assert row['results']==hash_file(d/'test_results.npz')
        h=load(d/'test_results.npz')
        assert h['seeds'].tolist()==SEEDS
        if not err:
            ids,z,ref=h['ids'],h['z'],h['reference']
            full=h['presence'].all(1)
            err['V3']=abs(ref[:,:,-1]-z)*scale
            diversity.append(diversity_row(ds,'V3',ref,z,full))
        for k,m in [('ids',ids),('z',z),('reference',ref)]:
            assert np.array_equal(h[k],m)
        assert np.array_equal(full,h['presence'].all(1))
        stats=diversity_row(ds,a,h['pred'],z,full)
        diversity.append(stats)
        assert np.isclose(stats['mean_corr'],np.array(row['test']['rho'])[np.triu_indices(4,1)].mean())
        err[a]=abs(h['pred'][:,:,-1]-z)*scale
        assert abs(err[a].mean()-row['test']['mae'])<1e-10
        assert np.allclose(ci(ids,(err[a]-err['V3']).mean(0)),row['test']['ci'],rtol=0,atol=1e-10)
    for left,right,title in PAIRS:
        if left not in err or right not in err:
            continue
        delta=err[left]-err[right]
        lo,hi=ci(ids,delta.mean(0))
        out.append(dict(dataset=ds,first=left,second=right,change=title,delta=delta.mean(),lo=lo,hi=hi,
                        **{'seed_'+str(s):v for s,v in zip(SEEDS,delta.mean(1))}))


def diversity_row(ds,arm,pred,z,full):
    errors=abs(pred[:,full,:4]-z[full][None,:,None])
    values=[np.corrcoef(e.T)[np.triu_indices(4,1)].mean() for e in errors]
    return dict(dataset=ds,arm=arm,n=int(full.sum()),mean_corr=np.mean(values),
                **{'seed_'+str(s):v for s,v in zip(SEEDS,values)})


def perturbations(ds, out):
    assert get(BASE/ds/'readouts'/'fits.json')['routers']['R_CU']['alpha']==0.
    original=[load(CHECK/f'{ds}_{s}.npz') for s in SEEDS]
    for s,h in zip(SEEDS,original):
        assert h['roles'].tolist()==['T','TA','TV','TAV','R_CU'] and h['seed']==s
        assert np.allclose(h['weights'],original[0]['weights'])
        assert np.allclose(h['clean'][:,:4]@h['weights'],h['clean'][:,4])
    for arm in ('V3','C1','C2','C3'):
        d=ROOT/arm/ds/'assess'/'0'
        if arm!='V3' and not (d/'fit.json').exists():
            continue
        records=original if arm=='V3' else [load(d/f'swap_{s}.npz') for s in SEEDS]
        for h,old in zip(records,original):
            for k in ('ids','y','donor'):
                assert np.array_equal(h[k],old[k]) and np.array_equal(h[k],original[0][k])
        ids=records[0]['ids']
        y=records[0]['y']
        for mode in ('A','V','AV'):
            for j,branch in enumerate(('T','TA','TV','TAV','static')):
                clean,swap=[np.stack([h[m][:,j] for h in records]) for m in ('clean',mode)]
                delta=(abs(swap-y)-abs(clean-y)).mean(0)
                lo,hi=ci(ids,delta)
                out.append(dict(dataset=ds,arm=arm,n=len(ids),mode=mode,branch=branch,
                    mean_shift=abs(swap-clean).mean(),max_shift=abs(swap-clean).max(),
                    delta_mae=delta.mean(),lo=lo,hi=hi))
    return original[0]['weights']


def run():
    pairs,swaps,ws,diversity=[],[],{},[]
    for ds in DATA:
        comparisons(ds,pairs,diversity)
        ws[ds]=perturbations(ds,swaps)
    writecsv('error_correlations.csv',diversity)
    writecsv('paired_controls.csv',pairs)
    writecsv('swap_summary.csv',swaps)
    txt=['# V3 的文本依赖与架构作用','',
         '下表只使用 MOSI 和 CH-SIMS 已保存的测试预测。主表与训练进度见 [实验报告](report.md)。对照组只有在全部训练及测试完成后才会加入。','',
         '## 融合是否依赖文本','',
         '两个数据集的动态路由系数均为 0。下表是音视频齐全时四个分支的静态权重。每个分支都能看到文本，纯文本头的权重无法衡量总文本贡献。','',
         *table(['数据集','T','TA','TV','TAV'],[[DISPLAY[d],*[f'{x:.2%}' for x in w]] for d,w in ws.items()])]
    subsets=readcsv(ROOT/'selected_subsets.csv')
    txt+=['保持 V3 各分支训练结果不变，在训练集折外重估输出权重。正差值表示该子集比完整静态融合误差更大。','',
          *table(['数据集','保留输出','MAE','子集减完整','95% 区间'],[
            [DISPLAY[r['dataset']],r['subset'],f"{float(r['mae']):.5f}",f"{float(r['gain_full']):+.5f}",
             f"[{float(r['lo']):+.5f}, {float(r['hi']):+.5f}]"] for r in subsets
             if r['split']=='test' and r['group']=='all' and r['subset'] in ('T','T+TAV','TV+TAV','T+TA+TV','T+TA+TV+TAV')]),
          '## 置换音视频的影响','',
          '仅在模态齐全的样本上，将音频或视频替换成另一来源视频的对应输入。文本固定。下表给出 V3 静态融合的 MAE 变化。每个差值都相对同一路径未置换时的结果计算。','',
          *table(['数据集','样本','替换','平均绝对预测变化','MAE 增量','95% 区间'],[
              [DISPLAY[r['dataset']],r['n'],dict(A='音频',V='视频',AV='音频和视频')[r['mode']],
               f"{r['mean_shift']:.5f}",f"{r['delta_mae']:+.5f}",f"[{r['lo']:+.5f}, {r['hi']:+.5f}]"]
              for r in swaps if r['arm']=='V3' and r['branch']=='static']),
          '下表检查 TA 是否受视频影响，以及 TV 是否受音频影响。数值是置换前后分数之差的绝对值均值。分支隔离成立与最终融合误差下降是两个不同的问题。','']
    idx={(r['dataset'],r['arm'],r['mode'],r['branch']):r for r in swaps}
    txt+=table(['数据集','架构','换视频后 TA 变化','换音频后 TV 变化'],[
        [DISPLAY[ds],a,*[f"{idx[ds,a,m,b]['mean_shift']:.6f}" for m,b in [('V','TA'),('A','TV')]]]
        for ds in DATA for a in ('V3','C1','C2','C3') if (ds,a,'A','TV') in idx])
    txt+=['[各分支置换及区间](swap_summary.csv)','',
          '## 各分支会不会在同一样本上同时出错','',
          '在音视频齐全的样本上，先对四个输出的逐样本绝对误差计算两两 Pearson 相关系数，再对六对输出和三个训练种子取平均。相关性越低，说明各输出误差大小的同步程度越低。单靠相关性不能确定融合后能改善多少。','',
          *table(['数据集','架构','样本数','平均相关系数'],[
              [DISPLAY[r['dataset']],r['arm'],r['n'],f"{r['mean_corr']:.3f}"]
              for r in diversity if r['arm'] in ('V3','B3','B4','C3')]),
          '[逐种子误差相关系数](error_correlations.csv)','',
          '## 成对架构对照','',
          '差值为前者 MAE 减去后者 MAE。正值支持后者。B3 与 B4 同时改变了查询数、文本监督和梯度路径，不能分离这些因素。冻结方案同时改变文本监督的持续时间。','',
          *table(['数据集','对照','考察内容','差值','95% 区间'],[
              [DISPLAY[r['dataset']],r['first']+' − '+r['second'],r['change'],f"{r['delta']:+.5f}",f"[{r['lo']:+.5f}, {r['hi']:+.5f}]"] for r in pairs]),
          '[各训练种子的差值](paired_controls.csv)','',
          '以上为事后分析。先对三个训练种子的逐样本误差差值取平均，再按来源视频配对重采样 5,000 次。区间不含训练随机性与置换方案的不确定性，未作多重比较校正。区间跨零时不能推断等效。','']
    atomic('evidence.md','\n'.join(txt))


if __name__=='__main__':
    run()
