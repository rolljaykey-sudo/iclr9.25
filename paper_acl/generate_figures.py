"""Vector artwork at ACL column widths. Coordinates in millimetres."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from matplotlib.font_manager import FontProperties
from matplotlib.ft2font import FT2Font

root=Path(__file__).resolve().parent
dest=root/'figures'
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans',
                     'axes.unicode_minus':True})
ink='#182E40'; muted='#425B6B'; line='#A2B5C2'; light='#F0F4F7'
teal='#006D68'; blue='#285B94'; ochre='#995119'
pale=['#E4EDF9','#FBEBD9','#D6F1EA']; colors=[blue,ochre,teal]
def canvas(w,h):
    global fig,ax
    fig=plt.figure(figsize=(w/25.4,h/25.4))
    ax=fig.add_axes([0,0,1,1],xlim=(0,w),ylim=(h,0))
    ax.axis('off')
def label(x,y,s,size=7.7,color=ink,bold=False,ha='center',**kw):
    ax.text(x,y,s,fontsize=size,ha=ha,va='center',weight='bold' if bold else 'normal',color=color,**kw)
def box(x,y,w,h,fill=light,stroke=line):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.1',ec=stroke,fc=fill,lw=.64))
def arrow(x,y,x2,y2,dash=False,c=muted):
    ax.add_patch(FancyArrowPatch((x,y),(x2,y2),arrowstyle='-|>',mutation_scale=7,linewidth=.85,
                                 color=c,linestyle=(0,(2,2)) if dash else '-',shrinkA=.3,shrinkB=.3))
def save(name):
    fig.savefig(dest/(name+'.pdf'),metadata={'CreationDate':None,'Creator':'Matplotlib'})
    fig.savefig(root/'.cache'/(name+'.png'),dpi=160)
    plt.close(fig)

canvas(160,64)
label(.5,2.2,'1   Shared sentiment diagnosis',8.5,ink,True,'left')
label(88,2.2,'2   Conflict and uncertainty',8.5,ink,True,'left')
for j,(s,k) in enumerate(zip(['Transcript','Audio tokens','Visual tokens'],'TAV')):
    y=6+8*j
    box(.5,y,26,6.5,pale[j],colors[j]);label(13.5,y+3.25,s,7.6,colors[j],True)
    arrow(27,y+3.25,31.5,y+3.25)
    box(32,y,41,6.5)
    label(52.5,y+3.25,'Frozen LM + ordinal head')
    arrow(73.4,y+3.25,78,y+3.25)
    label(81.5,y+3.25,'$p_'+k+'$',9,colors[j])
    arrow(85,y+3.25,89,y+3.25)
box(89.5,6,32.5,22.5)
label(105.75,10.7,'Ordinal means',7.5)
label(105.75,17.2,r'$W_1$ conflict',8)
label(105.75,23.7,'Entropy',7.5)
arrow(122.3,17,132.4,17,True)
label(127.4,12.1,'stop',6.7,muted)
label(127.4,21.5,'grad.',6.7,muted)
box(133,6,26.5,22.5,pale[2],teal)
label(146.25,10.3,'Pairwise',7.7,teal,True);label(146.25,14.2,'router',7.7,teal,True)
label(146.25,19.1,'18 weights',7.1,teal);label(146.25,24.4,r'$g_A,\ g_V$',9,teal)
arrow(146.25,28.8,146.25,33.8,False,teal)
label(.5,34.8,'3   Routed integration',8.5,ink,True,'left')
label(46,34.8,'Shared backbone and head',7.3,muted,False,'left')
for x,w,j,s in [(.5,16,-1,'Special'),(17.5,14,1,r'$Z_A$'),(32.5,14,2,r'$Z_V$'),(47.5,26,0,r'Text  $X_T$'),(74.5,17,-1,r'Query $Q$')]:
    box(x,39,w,7,pale[j] if j>=0 else light,colors[j] if j>=0 else line)
    label(x+w/2,42.5,s,8)
arrow(46,46.2,46,51)
box(.5,51.5,91,10.8)
label(20,56.9,'Frozen LM',8,ink,True)
arrow(32,56.9,39,56.9)
label(54.5,56.9,'Ordinal head',7.8)
arrow(68,56.9,74,56.9)
label(82.5,56.9,r'$p_F\!\to\hat{y}$',9,teal)
box(97,34.5,62.5,28.3,'white')
label(102,37.9,'Keys',6.6,muted)
for i,k in enumerate('SAVTQ'):
    label(109.4+i*4.6,37.9,k,6.6,muted)
    label(104.1,42+i*4.4,k,6.6,muted)
    for j in range(5):
        x,y=107.3+4.6*j,40+4.4*i
        ok=j<=i and (i,j)!=(2,1)
        col=('#B0C0CC' if ok else '#F2F4F5') if i<3 or j not in (1,2) else colors[j]
        ax.add_patch(Rectangle((x,y),4.2,4,fc=col,ec='none'))
        if i==j:
            ax.fill([x,x,x+4.2],[y,y+4,y+4],color=muted,lw=0)
for i,(c,s) in enumerate(zip(['#F2F4F5','#B0C0CC',muted,ochre,teal],['Blocked','Allowed','Causal',r'$+\log g_A$',r'$+\log g_V$'])):
    ax.add_patch(Rectangle((133,37.6+4.9*i),3.7,3.4,fc=c,ec=line,lw=.3))
    label(139,39.3+4.9*i,s,7.4,ink,False,'left')
arrow(96.6,56.9,92,56.9)
save('fig1_architecture')

data=json.loads((root/'data_summary.json').read_text())
r=data['cases']['example']['runs'][-1]
canvas(77,54)
cn=Path('/usr/share/fonts/google-droid/DroidSansFallback.ttf')
if cn.exists() and all(FT2Font(str(cn)).get_char_index(ord(x)) for x in '你试试啊'):
    label(0,3,data['cases']['example']['text'],8.8,ink,False,'left',fontproperties=FontProperties(fname=cn))
    label(15,3,'“Go ahead, try it.”',8,ink,True,'left')
else:label(.4,3,'“Go ahead, try it.”',8,ink,True,'left')
label(76.8,3,r'$C_{AV} = $'+f"{r['C_AV']:.3f}",7.7,muted,False,'right')
ax.plot([0,77],[6,6],color=line,lw=.7)
for i,(k,n) in enumerate(zip('TAV',['Text','Audio','Vision'])):
    y=9.3+i*5.2
    label(.5,y,n,7.5,colors[i],True,'left')
    label(25,y,f"{r['score_'+k]:+.2f}",7.6,ink,False,'right')
    label(30,y,r'$U = $'+f"{r['U_'+k]:.3f}",7.5,muted,False,'left')
    if i:label(56,y,r'$g = $'+f"{r['g_'+k]:.3f}",7.5,colors[i],False,'left')
ax.plot([0,77],[22.8,22.8],color=line,lw=.7)
for t in (-1,0,1):
    x=44+18*t
    ax.plot([x,x],[25,47],color=line,ls=':' if t else '-',lw=.6)
    label(x,50.8,['0','+1','−1'][t],7.2,muted)
for i,(k,n) in enumerate(zip(('prediction','mean_gate','swap_AV','label'),('CoMoR','Mean gates','Swapped AV','Gold'))):
    c=[teal,ochre,blue,ink][i];y=26.8+i*5.9;x=44+18*r[k]
    label(.5,y,n,7.6,c,i==0,'left');ax.plot([44,x],[y,y],lw=1.65,color=c)
    ax.plot(x,y,marker='D' if i==3 else 'o',ms=4.6,markeredgecolor='white',markeredgewidth=.5,color=c)
    label(76.8,y,f"{r[k]:+.2f}",7.7,c,i==0,'right')
save('fig2_case_study')
# Include CJK typography without relying on TeX's system font discovery.
if not cn.exists():
    raise FileNotFoundError('Install the Droid Sans Fallback CJK font for the exact prompt.')
canvas(29,4)
label(14.5,2,'请预测情感强度：',9.6,fontproperties=FontProperties(fname=cn))
save('query')
