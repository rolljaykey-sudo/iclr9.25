"""Rebuild the P0 report from committed artifacts only. No model or training dependencies."""
import onepass_paths as paths
from pathlib import Path
from datetime import datetime,timezone,timedelta
from statistics import mean
import hashlib,json,csv,io,tempfile,os,fcntl,sys
from importlib.util import find_spec
from collections import defaultdict

ROOT=paths.OUTPUT/'outputs_p0v3'
DATA=['mosi','sims']
SEEDS=[1111,2222,3333]
ARMS={
'B1':'单一 TAV 预测头',
'B2':'同一个 TAV 隐状态，四个预测头',
'B3':'四组独立 TAV 查询和高层 LoRA',
'B4':'纯文本和三组 TAV 查询',
'C1':'标准下三角掩码和连续位置编号',
'C2':'保留 V3 文本边及位置，放开多模态区因果连接',
'C3':'仅开放 TA、TV 对两个音视频输入区的访问',
'D1':'允许 K/V 梯度，持续联合训练',
'D2':'阻断 K/V 梯度，持续联合训练',
'D3':'允许 K/V 梯度，第二阶段冻结文本',
}
DISPLAY=dict(mosi='MOSI',mosei='MOSEI',sims='CH-SIMS',simsv2='SIMS-V2')
BASE=ROOT.parent/'outputs_stage3_v3'/'onepass_v3'


def get(f):
    return json.loads(f.read_text())


def readcsv(f):
    with f.open() as h:
        return list(csv.DictReader(h))


def atomic(name,content):
    path=ROOT/name
    with tempfile.NamedTemporaryFile(dir=ROOT,mode='w',delete=False) as h:
        h.write(content)
    os.replace(h.name,path)


def writecsv(name,rows):
    if not rows:
        return
    h=io.StringIO()
    w=csv.DictWriter(h,list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    atomic(name,h.getvalue())


def hash_file(f):
    h=hashlib.sha256()
    with f.open('rb') as stream:
        for chunk in iter(lambda:stream.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()


def table(headers,rows):
    def row(x):
        return '| '+' | '.join(map(str,x))+' |'
    return [row(headers),row(['---']*len(headers)),*map(row,rows),'']


def run(verify=False):
    now=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
    completed=0
    metrics=[]
    grads=[]
    curves=[]
    swaps=[]
    correction=[]
    progress=[]
    failures=[]
    grid={}
    for arm in ARMS:
        for ds in DATA:
            count=0
            tags={}
            for i in (*range(5),*SEEDS):
                kind='deploy' if i in SEEDS else 'oof'
                dir_=ROOT/arm/ds/kind/str(i)
                note=dir_/'fit.json'
                if (dir_/'failure.json').exists():
                    failures.append(str(dir_.relative_to(ROOT)))
                if not note.exists():
                    continue
                d=get(note)
                assert d['identity']['arm']==arm and d['identity']['dataset']==ds and d['identity']['index']==i
                assert len(d['history'])==d['identity']['clocks'][1]
                tags[str(i)]=hash_file(note)
                if verify:
                    assert d['identity']['clocks']==get(BASE/ds/kind/str(i)/'fit.json')['identity']['clocks']
                    for f,h in d['sha256'].items():
                        assert hash_file(dir_/f)==h,dir_/f
                count+=1
                if kind=='deploy':
                    for e in d['history']:
                        if e['text_valid_mae'] is not None:
                            curves.append(dict(arm=arm,ds=ds,seed=i,epoch=e['epoch'],joint=e['joint'],text_valid_mae=e['text_valid_mae']))
                        for k,g in enumerate(e['grad']):
                            grads.append(dict(arm=arm,ds=ds,seed=i,epoch=e['epoch'],batch=k,**g))
            completed+=count
            where=ROOT/arm/ds/'assess'/'0'
            if (where/'failure.json').exists():
                failures.append(str(where.relative_to(ROOT)))
            ready=(where/'fit.json').exists()
            grid[arm,ds]='已评估' if ready else f'{count}/8'
            if not ready:
                continue
            report=get(where/'fit.json')
            assert count==8 and report['source']==tags
            if verify:
                assert hash_file(where/'test_results.npz')==report['results']
                assert hash_file(where/'readout.json')==report['readout']
            test=report['test']
            assert len(test['mae_by_seed'])==3
            metrics.append(dict(arm=arm,ds=ds,trainable=d['trainable'],valid=report['valid']['mae'],
                test=test['mae'],reference=test['reference_mae'],v3_gain=test['v3_gain'],lo=test['ci'][0],hi=test['ci'][1],
                net=test['net'],equal=test['equal_mae'],reference_equal=test['reference_equal_mae'],
                mean_pair_error_corr=mean(test['rho'][i][j] for i in range(4) for j in range(i)) if test['rho'] else None,
                **{f'slot_{i+1}':v for i,v in enumerate(test['columns_mae'][:4])},
                **{f'seed_{s}':v for s,v in zip(SEEDS,test['mae_by_seed'])}))
            correction.extend(readcsv(where/'test_correction.csv'))
            for seed,record in report['swaps'].items():
                for mode,rec in record.items():
                    for j,branch in enumerate(['T','TA','TV','TAV','static']):
                        swaps.append(dict(arm=arm,ds=ds,seed=seed,mode=mode,branch=branch,
                            delta_mae=rec['delta_mae'][j],mean_shift=rec['shift'][j],max_shift=rec['max_shift'][j]))
    writecsv('comparisons.csv',metrics)
    writecsv('gradients.csv',grads)
    writecsv('text_curves.csv',curves)
    writecsv('perturbations.csv',swaps)
    writecsv('arm_correction.csv',correction)
    # The batch interpreter provides NumPy. Keep the basic progress report usable without it.
    if find_spec('numpy') is not None and (verify or not (ROOT/'evidence.md').exists() or
            any((ROOT/r['arm']/r['ds']/'assess'/'0'/'fit.json').stat().st_mtime_ns >
                (ROOT/'evidence.md').stat().st_mtime_ns for r in metrics)):
        from . import evidence
        evidence.run()
    lines=['# CoMoR OnePass V3 架构实验（MOSI 和 CH-SIMS）','',f'北京时间 {now} 更新。已完成训练 {completed}/160，完成测试的架构与数据集组合 {len(metrics)}/20。',
        '','## 运行情况','',*table(['对照','说明',*map(DISPLAY.get,DATA)],[[a,ARMS[a],*[grid[a,d] for d in DATA]] for a in ARMS])]
    if (ROOT/'evidence.md').exists():
        lines+=['[文本依赖、音视频置换与成对架构对照](evidence.md)','']
    if len(metrics)==20 and (ROOT/'findings.md').exists():
        lines[4:4]=['[实验结论与适用范围](findings.md)','']
    if failures:
        lines+=['待排查的任务为 '+', '.join(failures),'']
    lines+=['每个格子需要 5 个按来源视频分组的训练折和 3 个部署种子，分母 8 不含原版 V3。每个实验复用原版相同折、初始化种子与两阶段时长。所有静态融合权重仅基于训练集折外预测，各对照独立拟合。结果按种子分别评分后取平均。','']
    if metrics:
        lines+=['## 重训与静态融合','',
            '差值为对照 MAE 减去 V3 MAE，正值有利于 V3。区间为对来源视频进行 5,000 次配对重采样所得的 95% 区间。相同数据集的对照共享同一 V3 参考值。','',
            *table(['对照','数据集','验证 MAE','测试 MAE','V3 测试 MAE','差值','95% 区间'],
                [[r['arm'],DISPLAY[r['ds']],*[f"{r[k]:.5f}" for k in ['valid','test','reference','v3_gain']],
                f"[{r['lo']:+.5f}, {r['hi']:+.5f}]"] for r in metrics]),
            '[各分支、等权融合与种子结果](comparisons.csv) · [纠错结果](arm_correction.csv)','']
    if grads:
        grouped=defaultdict(list)
        for r in grads:
            grouped[r['arm'],r['ds']].append(r)
        gradrows=[]
        for (a,d),group in grouped.items():
            cs=[x['cosine'] for x in group if x['cosine'] is not None]
            gradrows.append([a,DISPLAY[d],len(group),sum(x['multi']==0 for x in group),
                             f"{sum(v<0 for v in cs)}/{len(cs)}" if cs else '无定义',
                             f"{mean(cs):+.3f}" if cs else '无定义'])
        lines+=['## 梯度和文本分支','',
                '记录部署训练中第 1 轮、文本冻结边界及可训练的末轮更新前，固定 16 个训练样本分成 4 批的文本 LoRA 梯度。分别使用文本及多模态的端点损失和极性监督，未包含 softmin。多模态梯度为零时余弦无定义。文本验证曲线仅用于观测，不参与选模。','',
                *table(['对照','数据集','观测批次数','多模态梯度为零','负余弦次数 / 有效次数','平均余弦'],gradrows),
                '同一批样本在不同训练轮和种子上重复测量。负余弦说明两种损失在这次观测中更新方向有冲突。这些观测无法单独确定阻断梯度对测试误差的影响。','',
                '[梯度](gradients.csv) · [逐轮文本 MAE](text_curves.csv)','']
    if swaps:
        lines+=['[输入置换与分支可见性](perturbations.csv)沿用原 V3 跨视频配对，每一项使用相同批次的正常预测作为参照。','']
    if (ROOT/'selected_subsets.csv').exists():
        subs=readcsv(ROOT/'selected_subsets.csv')
        vals={(r['dataset'],r['subset']):float(r['mae']) for r in subs if r['split']=='test' and r['group']=='all'}
        assert len(subs)==120 and len(vals)==30
        names=list(dict.fromkeys(r['subset'] for r in subs))
        for ds in DATA:
            v=get(BASE.parent/'test_eval'/'reports'/(ds+'.json'))['v3']['methods']['Static_Simplex']['native_mae']
            assert abs(vals[ds,names[-1]]-v)<1e-7
        lines+=['## 固定 V3 检查点的 15 种输出组合','',
            '保留原来的温度和分数校准，逐个组合在训练集 OOF 上重新拟合静态权重，按实际传感器可用性合并重复的回退分支。表中是完整测试集的 MAE，越低越好。该实验只衡量输出取舍，无法单独判断训练时删除分支的影响。','',
            *table(['分支',*map(DISPLAY.get,DATA)],[[s,*[f"{vals[d,s]:.5f}" for d in DATA]] for s in names]),
            '[所有拆分及配对区间](selected_subsets.csv) · [各数据集权重](baseline/)','']
        corr=readcsv(ROOT/'selected_correction.csv')
        assert len(corr)==12
        lines+=['## 情感极性纠错','',
            '英文排除真值为零的样本，中文用全部样本，正值为正类。纠错率以文本预测错误数为分母，误改率以文本预测正确数为分母。净收益以全体纳入样本为分母，单位为百分点。对立子集指文本与至少一项音视频标注异号，不含该对模态中的零值。','',
            *table(['数据集','范围','样本数','纠错率','误改率','净收益','95% 区间'],
              [[DISPLAY[r['dataset']],'全部' if r['stratum']=='all' else '对立',r['n'],f"{float(r['correction']):.2%}",f"{float(r['damage']):.2%}",
                f"{float(r['net'])*100:+.2f}",f"[{float(r['lo'])*100:+.2f}, {float(r['hi'])*100:+.2f}]"]
               for r in corr if r['split']=='test' and r['stratum'] in ('all','T_any_opposed')]),
            '[三种子纠错和误改计数](selected_correction.csv)','']
    perf=ROOT/'selected_efficiency_summary.csv'
    if perf.exists():
        rows=readcsv(perf)
        assert len(rows)==15 and len(readcsv(ROOT/'selected_efficiency.csv'))==90
        lines+=['## 计算效率','',
            '同一 GPU 和相同部署种子 1111。输入已在 GPU，含模态编码及所有对应输出头，不含分词、数据搬运和静态融合。每个数据集选完整验证样本按文本长度排序后的 25%、50%、75% 附近各一批。每条路径预热 3 次，随后随机交错计时 10 次。表格用 6 个批次的中位数。倍率是各批次方法延迟除以 OnePass 延迟的中位数，大于 1 表示 OnePass 更快。FLOPs 计入实际执行的稠密矩阵乘法和卷积，每乘加 2 次浮点操作。','',
            *table(['Batch','方法','延迟 ms','样本/秒','倍率','峰值 MiB','TFLOPs','最大分数差'],
                [[r['batch'],r['method'],*[f"{float(r[k]):.3f}" for k in ['median_ms','median_clips_per_sec','speedup_of_onepass','max_peak_MiB','median_TFLOPs','max_score_delta']]] for r in rows]),
            '[分数据集计时](selected_efficiency.csv) · [原始重复观测](efficiency/)','']
    if (ROOT/'selected_fidelity.csv').exists():
        frows=readcsv(ROOT/'selected_fidelity.csv')
        assert len(frows)==10
        lines+=['### 推理路径的数值复核','',
                '使用完整模态验证样本，种子 1111，Batch 8。同一份权重按对应路径分别计算结果。SingleTAV 与 OnePass 的 TAV 分支比较，其余与 OnePass 四分支融合比较。列出的误差和分数偏移均为各数据集原生量纲。低精度计算下改变序列形状会带来数值差异。','',
                *table(['数据集','方法','样本','MAE 差值','平均绝对分数差','最大绝对分数差','极性翻转率'],
                    [[DISPLAY[r['dataset']],r['method'],r['n'],f"{float(r['delta_mae']):+.6f}",f"{float(r['mean_abs_shift']):.5f}",
                    f"{float(r['max_abs_shift']):.5f}",f"{float(r['polarity_flip']):.2%}"] for r in frows if r['method']!='OnePass']),
                '[全验证集数值复核](selected_fidelity.csv)','']
    lines+=['## 解读限制','',
        'B1 至 B3 的输出列是全模态预测头，B4 的第一列是文本头。B1 单头在存储时复制四列，B2 共享一个隐藏状态。B3 和 B4 共享 TAV 重放区，各自的查询互相不可见。B1 至 B3 不设置单独的纯文本监督。参数与目标存在差异，分支可见性的最直接对照是 C3。C1 同时改变位置编号。D1、D2 在原始文本学习率计划结束后保持最低学习率，持续文本监督。','',
        '原始测试结果在制定本次方案前已知，所有额外对照属于事后分析。未根据测试结果选取融合权重或训练时长。区间以现有训练种子与测试样本为条件，未作多重比较校正。英文与中文原生量纲不同。','']
    state=dict(updated=now,fits=completed,assessments=len(metrics),failures=failures,benchmark=perf.exists(),
               checked=verify,complete=completed==160 and len(metrics)==20 and not failures and perf.exists() and (ROOT/'selected_correction.csv').exists())
    atomic('report.md','\n'.join(lines))
    atomic('status.json',json.dumps(state,indent=2)+'\n')
    print(state,flush=True)
    return state


if __name__=='__main__':
    with (ROOT/'locks'/'report.lock').open('a+') as f:
        fcntl.lockf(f,fcntl.LOCK_EX)
        state=run('--verify' in sys.argv)
        if state['complete']:
            # No active selected tasks remain.
            (ROOT/'pause').touch()
            if not (ROOT/'verified.json').exists():
                if not state['checked']:
                    state=run(True)
                assert state['complete'] and state['checked']
                atomic('verified.json',json.dumps(state,indent=2)+'\n')
        if '--final' in sys.argv and not state['complete']:
            raise SystemExit(1)
