"""Fail the build on inconsistent records, layout, references or anonymity."""
from pathlib import Path
import json, re, os, unicodedata
from statistics import mean
from pdf_check import pages

os.chdir(Path(__file__).resolve().parent)
failed=[]
def check(name,ok,detail=''):
    print('PASS' if ok else 'FAIL',name,detail)
    if not ok:failed.append(name)

def load(name):
    return Path(name).read_text()

main=load('main.tex')
log,aux,blg=map(load,['main.log','main.aux','main.blg'])
sections='\n'.join(f.read_text() for f in sorted(Path('sections').glob('*.tex')))
tables='\n'.join(f.read_text() for f in sorted(Path('tables').glob('*.tex')))
doc=main+'\n'+sections+'\n'+tables+'\n'+load('main.bbl')
data=json.loads(load('data_summary.json'))
pdf=pages()
check('ACL anonymous review template',r'\documentclass[11pt]{article}' in main and
      r'\usepackage[review]{acl}' in main and 'Anonymous ACL submission' in main)
loc={k:int(n) for k,n in re.findall(r'\\newlabel\{([^}]+)\}\{\{[^}]*\}\{(\d+)\}',aux)}
limit=next((i for i,p in enumerate(pdf,1) if re.search(r'\bLimitations\b',p)),None)
check('Body ends on page 8 and Limitations starts on page 9',
      limit==loc.get('limitations')==9 and loc.get('endbody')==8 and 'Conclusion' in pdf[7],
      f"body {loc.get('endbody')}, Limitations {limit}, total {len(pdf)}")
check('All main floats in body',all(0<loc.get(label,0)<=8 for label in [
      'fig:architecture','tab:main','tab:tab2_controls','tab:tab3_interventions','fig:case']))
app=re.findall(r'\\newlabel\{app:[^}]+\}\{\{([A-Z])\}',aux)
check('Appendices A through J',app==list('ABCDEFGHIJ'),''.join(app))
errs=[l for l in (log+'\n'+blg).splitlines() if re.search(
      r'undefined|^!|LaTeX Error|multiply defined|Missing character|missing glyph|^Warning--|there (?:was|were) \d+ error message|Fatal error|missing citation',l,re.I)]
check('TeX, references and glyphs',not errs and all(chr(0xfffd) not in page for page in pdf),str(errs[:5]))
overs=re.findall(r'Overfull \\[hv]box \(([\d.]+)pt',log)
check('Overfull boxes above 5pt',not any(float(x)>5 for x in overs),str(overs))
cites=set(k.strip() for s in re.findall(r'\\cite[pt]?\{([^}]+)\}',doc) for k in s.split(','))
bib=set(re.findall(r'@\w+\{([^,]+),',load('references.bib')))
check('Citation coverage',cites==bib and all(r'\bibcite{'+k+'}' in aux for k in cites),f'{len(cites)} keys, unmatched {cites^bib}')
forbidden=['42305','v2.2','v2_2','v22_log','tier1','stage 3','jiachenhou23','/gpfs/','xjtlu']
def canonical(s):
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',s.lower()).replace(r'\_','_'))
search=canonical(doc+load('references.bib')+'\n'.join(pdf))
raw=Path('main.pdf').read_bytes().lower()
leaks=[s for s in forbidden if canonical(s) in search or s.encode() in raw]
check('Anonymous sources and rendered PDF',not leaks,str(leaks))
words=len(re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}',sections,re.S)[1].split())
check('Abstract 140–160 words and below 200',140<=words<=160,str(words))
values=dict(re.findall(r'\\csname result(\w+)\\endcsname\{([^}]*)\}',load('tables/numbers.tex')))
uses=set(re.findall(r'\\num\{(\w+)\}',sections))
bad=[k for k in uses if k not in data['prose'] or values.get(k)!=data['prose'][k]]
check('Prose macros agree with JSON',not bad and len(uses)>20,f'{len(uses)} checked, unmatched {bad}')
def close(k,x,n=4):
    return values.get(k)==f'{x:.{n}f}'
mismatches=[]
for ds,d in data['datasets'].items():
    f=d['models']['full']
    avg=mean(t['test']['MAE_unrounded'] for t in f['runs'])
    baseline=mean(r['scores'][0] for r in d['baselines']['SentiLLM (7B)']['runs'])
    if not (close(ds+'full',avg) and close(ds+'gain',baseline-avg)
            and close(ds+'swap',mean(d['interventions'][3]['seeds']))
            and f'{avg:.4f}' in ''.join(pdf[:8])):mismatches.append(ds)
    for key,r in d['models'].items():
        if not close(ds+key,mean(t['test']['MAE_unrounded'] for t in r['runs'])):mismatches.append(key)
check('Independent MAE, baseline gap, swap and rendered main values',not mismatches,str(mismatches))
m=data['datasets']['mosei']['models']['full']['runs']
check('MOSEI Non0 and Has0 fields',all(close('mosei'+key,100*mean(t['test'][k+'_unrounded'] for t in m),2)
    for k,key in zip(['Non0_acc_2','Non0_F1_score','Has0_acc_2','Has0_F1_score'],['acc','f','hasacc','hasf'])))
check('Runs and overlap',sum(len(y['runs']) for x in data['datasets'].values() for y in x['models'].values())==78
    and data['datasets']['simsv2']['overlap']['additional']['n']==577)
check('Both template files unchanged',all(Path(k).read_bytes()==(Path('../../CoMoR_v2/paper')/k).read_bytes()
      for k in ['acl.sty','acl_natbib.bst']))
check('No negative zero',not re.search(r'(?<!\d)-0\.0+(?!\d)',tables))
check('Vector figures embedded',all((Path('figures')/(n+'.pdf')).exists() and n in log for n in
    ('fig1_architecture','fig2_case_study','query')))
if failed:raise SystemExit('Failed checks: '+', '.join(failed))
# Only typesetting sources belong in the review archive. Exclude local scripts,
# experiment metadata, temporary files and the symlink to the TeX cache.
from zipfile import ZipFile,ZIP_DEFLATED
with ZipFile('anonymous-source.zip','w',compression=ZIP_DEFLATED) as z:
    for file in ['main.tex','references.bib','acl.sty','acl_natbib.bst']:
        z.write(file)
    for folder,ext in [('tables','tex'),('sections','tex'),('figures','pdf')]:
        for file in sorted(Path(folder).glob('*.'+ext)):z.write(file)
print('All manuscript checks passed.')
