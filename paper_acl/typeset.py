"""Typeset only derived estimates and source-checked reported scores."""
from build_tables import T,DS,CONTROLS,SEEDS,BASE

def fmt(v,k=4):
    if v is None:return '--'
    return f'{0. if abs(v)<.5*10**-k else v:.{k}f}'

def delta(x):
    return '$'+fmt(1000*x,1)+'$'

def ci(a):
    return '$['+', '.join(fmt(1000*x,1) for x in a)+']$'

def pm(r,i=0):
    return '$'+fmt(r['mean'][i])+r'\pm'+fmt(r['sd'][i])+'$'

def row(*x):return ' & '.join(map(str,x))+r' \\'
def table(name,align,lines):
    (T/(name+'.tex')).write_text('\n'.join([r'\begin{tabular}{@{}'+align+'@{}}',r'\toprule',*lines,r'\bottomrule',r'\end{tabular}'])+'\n')
mid=r'\midrule'
def title(s,n=9):
    return r'\multicolumn{'+str(n)+r'}{l}{\textbf{'+s+r'}} \\'

def make_tables(data):
    db=data['datasets']; pub=data['published']
    lines=[]
    for i,panel in enumerate([['mosi','mosei'],['sims','simsv2']]):
        if i:lines.append(mid)
        lines.extend([row(r'\textbf{Panel '+('A' if not i else 'B')+'}',*[r'\multicolumn{4}{c}{\textbf{'+DS[d]+'}}' for d in panel]),
           r'\cmidrule(lr){2-5}\cmidrule(l){6-9}',row('Method',*([r'MAE$\downarrow$',r'Corr$\uparrow$',r'Acc-2$\uparrow$',r'F1$\uparrow$']*2)),mid])
        rows={k:v['values'][8*i:8*i+8] for k,v in pub.items()}
        for name in BASE+['CoMoR']:
            rows[name]=sum([(db[d]['baselines'][name] if name in BASE else db[d]['models']['full'])['mean'][:4] for d in panel],[])
        ranks=[sorted(set(x for x in col if x is not None),reverse=j%4!=0) for j,col in enumerate(zip(*rows.values()))]
        for k,vs in rows.items():
            if k==BASE[0] or k=='CoMoR':lines.append(mid)
            cells=[]
            for j,x in enumerate(vs):
                f=fmt(x,3 if j%4<2 else 2)
                if x in ranks[j][:2]:
                    f=(r'\textbf{' if x==ranks[j][0] else r'\underline{')+f+'}'
                cells.append(f)
            label=k if k!='CoMoR' else r'\textbf{CoMoR}'
            if k in pub:label+=r' \citep{'+pub[k]['cite']+'}'
            elif k=='MSE-Adapter':label+=r' \citep{mse}'
            elif k.startswith('SentiLLM'):label+=r' \citep{senti}'
            lines.append(row(label,*cells))
    table('tab1_main','lrrrrrrrr',lines)
    lines=[row('Model',r'\multicolumn{4}{c}{CMU-MOSI}',r'\multicolumn{4}{c}{CH-SIMS}'),
        r'\cmidrule(lr){2-5}\cmidrule(l){6-9}',row('',*(['MAE $\\pm$ SD','Corr','Acc-2','F1']*2))]
    for v,name in CONTROLS.items():
        if v in ['full','uniform','no_conflict','cosine_conflict','independent_heads','qr']:lines.append(mid)
        cells=[]
        for d in ['mosi','sims']:
            m=db[d]['models'][v]
            cells.extend([pm(m),fmt(m['mean'][1],3),*map(lambda x:fmt(x,2),m['mean'][2:4])])
        lines.append(row(r'\textbf{'+name+'}' if v=='full' else name,*cells))
    table('tab2_controls','lrrrrrrrr',lines)
    a=[row('Test set','$n$','$T-F$','Swap A','Swap V','Swap AV','Shuffle','Mean'),mid]
    ic=[row('Set','Intervention','1111','1113','1115','Mean','95\\% CI','Adjusted CI')]
    for d,q in list(db.items())+[(s,db['sims'][s]) for s in ('lower','higher')]:
        name=DS.get(d,d.capitalize()+' conflict')
        if d=='lower':a.append(mid)
        a.append(row(name,q.get('n') or data['specs'][d][2],*[delta(c['delta']) for c in q['interventions']]))
        if d not in DS: continue
        ic.append(mid)
        for j,c in enumerate(q['interventions']):
            ic.append(row(name if j==0 else '',['$T-F$','Swap A','Swap V','Swap AV','Shuffle','Mean'][j],*map(delta,c['seeds']),delta(c['delta']),ci(c['ci']),ci(c['adjusted'])))
    table('tab3_interventions','lrrrrrrr',a)
    table('tab_app_intervals','llrrrrrr',ic)
    p=[row('Set','Control','Trainable','1111','1113','1115','Mean','95\\% CI','Adjusted CI')]
    for d in ('mosi','sims'):
        p.append(mid)
        for v,c in db[d]['paired'].items():
            p.append(row(DS[d] if v=='full' else '',CONTROLS[v],f"{sum(db[d]['models'][v]['params'].values()):,}",*map(delta,c['seeds']),delta(c['delta']),ci(c['ci']),ci(c['adjusted'])))
    table('tab_app_controls','llrrrrrrr',p)
    m=[row('Set','Seed','Epoch','Valid','MAE','Corr','Acc-2','F1','Acc-3','Acc-5','Acc-7','$R^2$')]
    h=[row('Set','Method','Non0 Acc-2','Non0 F1','Has0 Acc-2','Has0 F1')]
    cost=[row('Set','Encoders','Projections','Layer mix','Head','Gates','Total','Preflight GB'),mid]
    spec=[row('Dataset','Train','Valid','Test','Sources','$d_A$','$d_V$','Scale'),mid]
    for d,x in db.items():
        m.append(mid)
        f=x['models']['full']
        for j,r in enumerate(f['runs']):
            def metric(k,scale=100):
                y=r['test'].get(k+'_unrounded')
                return fmt(y*scale if y is not None else None,2 if scale==100 else 3)
            m.append(row(DS[d] if j==0 else '',r['seed'],r['epoch'],fmt(r['valid']),*[fmt(y,4 if k<2 else 2) for k,y in enumerate(r['scores'][:4])],*[metric('Mult_acc_'+k) for k in '357'],metric('R_squre',1)))
        if d.startswith('m'):
            h.append(mid)
            for k,r in {**x['baselines'],'CoMoR':f}.items():
                h.append(row(DS[d] if k==BASE[0] else '',k,*[fmt(y,2) for y in r['mean'][2:]]))
        params=f['params']
        cost.append(row(DS[d],*[f'{n:,}' for n in [*params.values(),sum(params.values())]],fmt(data['preflight'][d]/1e9,2) if d in data['preflight'] else '--'))
        train,val,test,a,v=data['specs'][d]
        spec.append(row(DS[d],train,val,test,x['sources'],a,v,3 if d.startswith('m') else 1))
    table('tab_app_main','lrrrrrrrrrrr',m)
    table('tab_app_has','llrrrr',h)
    table('tab_app_cost','lrrrrrrr',cost)
    table('tab_app_data','lrrrrrrr',spec)
    c=[row('Clip','Seed','$y$','$T$','$A$','$V$','$C_{AV}$','$g_A$','$g_V$','Fused','Mean','Swap AV')]
    for case in data['cases'].values():
        c.append(mid)
        for j,r in enumerate(case['runs']):
            c.append(row(case['id'].replace('video_','').replace('$_$','/') if j==0 else '',SEEDS[j],*['$'+fmt(r[k],3)+'$' for k in 'label score_T score_A score_V C_AV g_A g_V prediction mean_gate swap_AV'.split()]))
    table('tab_app_cases','lrrrrrrrrrrr',c)
    o=[row('Test IDs','Clips','Sources','1111','1113','1115','Mean MAE','Corr'),mid]
    for k,a in db['simsv2']['overlap'].items():
        o.append(row(k.capitalize(),a['n'],a['sources'],*[fmt(x['scores'][0]) for x in a['runs']],pm(a),fmt(a['mean'][1])))
    table('tab_app_overlap','lrrrrrrr',o)
    table('tab_app_grad','lcccc',[row('Loss','Sensors','Readout','Router','LM'),mid,
        row('Text','--','Yes','--','--'),row('Audio','A','Yes','--','--'),row('Vision','V','Yes','--','--'),row('Fused','A, V','Yes','Yes','--')])
    cfg=db['mosi']['models']['full']['runs'][0]['config']
    table('tab_app_train','lr',[row('Setting','Value'),mid,row('Microbatch / steps',f"{cfg['microbatch']} / {cfg['accum']}"),
        row('Epoch limit / patience',f"{cfg['epochs']} / {cfg['patience']}"),row('Sensor / head rate',r'$1.5,\ 3\ (\times10^{-4})$'),
        row('Mix / router rate',r'$10^{-3}$'),row('Warmup / clip','10\\% / 1.0'),row('Decay / Adam epsilon',r'$0.01$ / $10^{-8}$'),
        row('Channel / head dropout',str(cfg['sensor_dropout'])+' / 0.1'),row('Modality dropout',cfg['av_dropout'])])
    spread=[row('Set','MAE','Corr','Acc-2','F1'),mid]
    for d,x in db.items():
        spread.append(row(DS[d].replace('CMU-',''),*[fmt(y,4 if i<2 else 2) for i,y in enumerate(x['models']['full']['sd'][:4])]))
    table('tab_app_sd','lrrrr',spread)
    rows=[row('Dataset',*[r'\multicolumn{2}{c}{'+k+'}' for k in BASE]),
          row('',*(['M params','Peak GB']*3)),mid]
    for d,x in db.items():
        cells=[]
        for k in BASE:
            runs=x['baselines'][k]['runs']
            mem=[fmt(r['peak']/1e9,2) for r in runs if r['peak']]
            limits=sorted(set(mem),key=float)
            cells.extend([fmt(runs[0]['params']/1e6,3),limits[0] if len(limits)==1 else limits[0]+'--'+limits[-1]])
        rows.append(row(DS[d],*cells))
    table('tab_app_baselines','lrrrrrr',rows)
    a=[row('Test set','Reference','Difference','95\% CI','Adjusted CI')]
    for d,x in db.items():
        a.append(mid)
        for j,(k,r) in enumerate(x['vs_senti'].items()):
            a.append(row(DS[d] if j==0 else '',k,delta(r['delta']),ci(r['ci']),ci(r['adjusted'])))
    table('tab_app_paired','llrrr',a)
    # Numerical prose is bound to the same records as the tables.
    facts={}
    for d,r in db.items():
        for v,m in r['models'].items():
            facts[d+v]=fmt(m['mean'][0])
        for j,m in enumerate(BASE):facts[d+'base'+str(j)]=fmt(r['baselines'][m]['mean'][0])
        facts[d+'gain']=fmt(r['baselines'][BASE[-1]]['mean'][0]-r['models']['full']['mean'][0])
        for i,c in enumerate(r['interventions']):
            facts[d+'effect'+str(i)]=fmt(c['delta'])
        facts[d+'sd']=fmt(r['models']['full']['sd'][0])
        facts[d+'swap']=fmt(r['interventions'][3]['delta'])
        facts[d+'params']=fmt(sum(r['models']['full']['params'].values())/1e6,2)
        for j,k in enumerate(('acc','f','hasacc','hasf')):
            if j+2<len(r['models']['full']['mean']):facts[d+k]=fmt(r['models']['full']['mean'][2+j],2)
    for name,v in data['cases'].items():
        for k,x in v['runs'][-1].items():facts[name+k]=fmt(x,3 if k.startswith(('g','C','U')) else 2)
    for k in ('lower','higher'):
        facts[k+'swap']=fmt(db['sims'][k]['interventions'][3]['delta'])
        facts[k+'Shuffle']=fmt(db['sims'][k]['interventions'][4]['delta'])
    facts['projectM']=fmt(db['sims']['models']['full']['params']['projector']/1e6,2)
    facts['threshold']=fmt(db['sims']['threshold'])
    facts['extra']=fmt(db['simsv2']['overlap']['additional']['mean'][0])
    facts['minimum']=fmt(min(sum(r['models']['full']['params'].values()) for r in db.values())/1e6,2)
    facts['maximum']=fmt(max(sum(r['models']['full']['params'].values()) for r in db.values())/1e6,2)
    (T/'numbers.tex').write_text(''.join(r'\expandafter\def\csname result'+k+r'\endcsname{'+v+'}\n' for k,v in facts.items()))
    return facts
