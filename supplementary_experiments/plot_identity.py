"""Plot the two terms of the absolute-error identity next to the observed change."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

root = Path(__file__).resolve().parent
with (root / 'mae_contrasts.csv').open() as stream:
    data = {(r['backbone'],r['ds'],r['comparison'],r['component']):
            tuple(float(r[k]) for k in ('mean','lo','hi'))
            for r in csv.DictReader(stream) if r['split']=='test'}

cases = [('qwen','mosi','Qwen · MOSI'),('llama','mosi','Llama · MOSI'),
         ('qwen','sims','Qwen · CH-SIMS'),('llama','sims','Llama · CH-SIMS'),
         ('qwen','mosei','Qwen · MOSEI'),('qwen','simsv2','Qwen · CH-SIMS v2')]
spec = [('weighted_error_reduction','Lower weighted error','#006e70','o'),
        ('extra_cancellation','Extra cancellation','#b34d16','s'),
        ('mae_reduction','Net MAE reduction','#1f375d','D')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,
                     'text.color':'#172e41','ytick.color':'#172e41'})
fig, panels = plt.subplots(2,3,figsize=(11.8,6.3), height_ratios=[6,4])
fig.subplots_adjust(left=.178,right=.935,bottom=.127,top=.835,wspace=.44,hspace=.38)
for row,(name,title,items) in enumerate([
        ('T-C','Independent text versus full V3',cases),
        ('A-C','Two-output supervision versus full V3',cases[:4])]):
    top = panels[row,0].get_position().y1
    fig.text(.017,top+.017,title,weight='bold',fontsize=11.4)
    for col,(term,label,color,shape) in enumerate(spec):
        ax=panels[row,col]
        if row==0:
            fig.text(ax.get_position().x0,.94,label,color=color,weight='bold',fontsize=12.2)
        ax.set_ylim(len(items)-.5,-.5)
        ax.set_xlim(-.033,.084)
        ax.set_yticks(range(len(items)),[n for b,d,n in items] if not col else ['']*len(items))
        ax.set_xticks([-.02,0,.02,.04,.06,.08])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:'0' if not x else f'{x:.2f}'.replace('-','−')))
        ax.tick_params(length=0,pad=5)
        ax.tick_params(axis='x',labelsize=8.4,colors='#49606d')
        ax.grid(axis='x',lw=.6,color='#e2e9ed')
        ax.axvline(0,lw=1.1,color='#586d7e')
        for i,(b,d,n) in enumerate(items):
            if i%2==1:
                ax.axhspan(i-.5,i+.5,color='#f2f6f9',zorder=-2)
            value,lo,hi=data[b,d,name,term]
            assert -.033<lo<=value<=hi<.084
            ax.errorbar(value,i,xerr=[[value-lo],[hi-value]],fmt=shape,color=color,ms=5.5,
                        capsize=2.6,lw=1.55,zorder=3)
            ax.text(1.055,i,f'{value:+.4f}'.replace('-','−'),va='center',ha='left',
                    transform=ax.get_yaxis_transform(),fontsize=9.5,color=color)
        for spine in ax.spines.values():
            spine.set_visible(False)
fig.text(.51,.029,'Native MAE units · Mean of three seeds · 95% paired video bootstrap intervals · Positive values favor full V3',
         fontsize=9.6,ha='center',color='#3c5361')
for ext in ['png','pdf']:
    fig.savefig(root/('mae_identity.'+ext),bbox_inches='tight',dpi=155,pad_inches=.13)
