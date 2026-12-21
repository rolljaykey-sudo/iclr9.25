"""Preliminary diagnostic from the first completed deployments. No test-based model selection."""
from pathlib import Path
import csv,json
import numpy as np
from .report import BASE, ROOT, DATA, DISPLAY, table, atomic, writecsv, readcsv


def initial():
    ids0=np.load(BASE/'mosi/readouts/valid_1111.npz')
    y=ids0['z']
    ids=ids0['ids']
    video,idx=np.unique([s.partition('$_$')[0] for s in ids],return_inverse=True)
    picks=np.random.default_rng(20261213).integers(len(video),size=(5000,len(video)))
    n=np.bincount(idx)[picks].sum(1)
    rows=[]
    for arm in ('V3','B1','B2','B3','B4','C1','C2','C3','D1','D2','D3'):
        d=(BASE if arm=='V3' else ROOT/arm)/'mosi/deploy/1111'
        with np.load(d/'valid.npz') as data:
            assert np.array_equal(data['ids'],ids) and data['presence'].all()
            x=3*np.stack([data[k] for k in ('T','TA','TV','TAV')]).astype(float)
        errors=abs(x-3*y)
        equal=abs(x.mean(0)-3*y)
        if arm=='V3':
            ref=equal
        delta=equal-ref
        lo,hi=np.quantile(np.bincount(idx,weights=delta)[picks].sum(1)/n,[.025,.975])
        rows.append(dict(arm=arm,n=len(ids),source_videos=len(video),mean_mae=equal.mean(),delta=delta.mean(),
            lo=lo,hi=hi,correlation=np.corrcoef(errors)[np.triu_indices(4,1)].mean(),
            output_sd=x.std(axis=0).mean(),**{f'head_{i+1}':v for i,v in enumerate(errors.mean(1))}))
    writecsv('pilot_mosi.csv',rows)
    return rows


def run():
    pilot=initial()
    lines=['# P0 已完成消融的解读','',
        '本页固定记录首批十项对照的结果。后续完整重训结果请看[动态报告](report.md)。','',
        '## 四个输出全部需要吗','',
        '保留相同 V3 检查点及分数校准，每次从可选输出中移除一个，再用训练集折外预测重新学习静态权重。表中为测试 MAE 增量，正值表示移除后变差。区间由 5,000 次来源视频组配对重采样计算。所有结果先在各种子独立评分再平均。','']
    rows=readcsv(ROOT/'subsets.csv')
    rs,pp=[],[]
    def value(r):
        return f"{float(r['gain_full']):+.5f} [{float(r['lo']):+.5f}, {float(r['hi']):+.5f}]"
    for ds in DATA:
        va,te=[{r['subset']:r for r in rows if r['dataset']==ds and r['split']==split and r['group']=='all'} for split in ('valid','test')]
        names=['T','TA','TV','TAV']
        for drop in names:
            sub='+'.join(b for b in names if b!=drop)
            rs.append([DISPLAY[ds],drop,value(te[sub])])
        key=min((k for k in va if k.count('+')==1),key=lambda k:float(va[k]['mae']))
        pp.append([DISPLAY[ds],key,f"{float(te[key]['mae']):.5f}",f"{float(te['+'.join(names)]['mae']):.5f}",value(te[key])])
    lines+=table(['数据集','移除输出','MAE 增量及 95% 区间'],rs)
    lines+=['移除 TAV 后四个数据集的 MAE 均上升，各自的未校正区间均在零以上。独立的 TA 输出在 MOSI 和 CH-SIMS 上没有额外收益。TAV 同样使用音频，因此这些结果不能说明音频无效。所有比较均保留了联合训练过的模型，只描述推理阶段。','',
            '## 最强双输出方案和四输出融合','',
            '在每个数据集的验证集上从六种双输出方案中选出 MAE 最低的一组，随后查看同一方案的测试结果。最后一列等于双输出 MAE 减去四输出 MAE。','']
    lines+=table(['数据集','验证集选出的双输出','双输出测试 MAE','四输出测试 MAE','差值及 95% 区间'],pp)
    lines+=['双输出在 MOSI 上表现更好，在 CH-SIMS 上差异尚不明确。四输出在 MOSEI 和 SIMS-V2 上的小幅优势仍需结合效果大小考虑。以上为探索性分析，已经看过原版测试结果，且未进行多重比较校正。','',
        '## MOSI 重训初筛','',
        '仅比较种子 1111 的 229 条验证样本，来自 10 个视频。所有模型都直接平均四列原始回归分数，单头 B1 对应同一分数的四次复制，不使用 OOF 权重或后续校准。数值不可与上表混用。差值为对照 MAE 减去 V3 MAE。','']
    lines+=table(['架构','等权 MAE','差值','95% 区间','分支绝对误差平均相关系数'],
        [[r['arm'],f"{r['mean_mae']:.5f}",f"{r['delta']:+.5f}",f"[{r['lo']:+.5f}, {r['hi']:+.5f}]",f"{r['correlation']:.3f}"] for r in pilot])
    lines+=['- B1 单头、B2 同一隐藏状态的四头和 B3 四组 TAV 查询均落后于完整 V3。B4 保留 T，和 B3 的差距明显缩小。B 组在训练目标和参数分配上也有差异。',
            '- B3 用四组 TAV 查询和各自的高层 LoRA。错误更接近，等权集成效果也较差。它还取消了单独的纯文本监督，应结合 B4 才能进一步判断优势来自文本锚点还是模态分工。',
            '- C3 让 TA、TV 同时访问音视频输入区。T 的预测与原版逐样本相同。C3 的分支误差相关系数反而更低，说明追求低相关性本身可能损失单分支质量。',
            '- D2 保留 K/V 梯度隔离，第二阶段持续文本训练，MAE 只比 V3 高 0.00087。现阶段不能认定冻结文本对精度有必要。',
            '- D3 在第一阶段允许多模态梯度经文本 K/V 回传，保留第二阶段冻结。文本原始 MAE 从 0.51185 变为 0.51383。训练初期与冻结前各取 4 个固定批次，梯度余弦均为正。目前没有证据将收益归因于消除了普遍的梯度冲突。',
            '- C3 和 D3 的区间均跨零。此处区间只反映一个种子内的视频抽样误差，不能据此确定两项机制的必要性。','',
            '[单种子原始统计](pilot_mosi.csv) · [分支子集](subsets.csv) · [纠错率](correction.csv) · [推理速度](efficiency_summary.csv) · [推理数值偏差](fidelity.csv)','']
    atomic('early_findings.md','\n'.join(lines))


if __name__=='__main__':
    run()
