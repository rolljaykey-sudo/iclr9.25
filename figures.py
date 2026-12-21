"""All geometry in typographic points, rendered directly to vector PDF."""
import os,sys,json
sys.dont_write_bytecode=True
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'.mplconfig'))
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle,FancyBboxPatch,Polygon,FancyArrowPatch
HERE=Path(__file__).resolve().parent
DS=dict(mosi='MOSI',mosei='MOSEI',sims='CH-SIMS',simsv2='CH-SIMS v2')
CROSS,WITHIN='cross_source','within_source'
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','axes.unicode_minus':True})
N,T,O,G,I,B,H='#173754','#006f70','#af4c1b','#516578','#d3dfe6','#eef4f7','#e2f3ef'

from io import BytesIO
CHECK=False
def start(height,width=480):
    global fig,ax
    fig=plt.figure(figsize=(width/72,height/72),dpi=200)
    ax=fig.add_axes([0,0,1,1],xlim=(0,width),ylim=(height,0))
    ax.axis('off')
def txt(x,y,s,size=7,c=N,b=False,ha='center'):
    return ax.text(x,y,s,ha=ha,va='center',fontsize=size,color=c,weight='bold' if b else 'normal',zorder=5,parse_math='$' in s and 'video_' not in s)
def line(x,y,X,Y,c=I,w=.65):
    ax.plot([x,X],[y,Y],lw=w,color=c,solid_capstyle='butt',zorder=2)
def box(x,y,w,h,c=B,edge='none',rnd=0):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={rnd}',fc=c,ec=edge,lw=.7) if rnd else Rectangle((x,y),w,h,fc=c,ec=edge,lw=.55))
def arrow(x,y,X,Y,c=G):
    ax.add_patch(FancyArrowPatch((x,y),(X,Y),lw=1,zorder=3,arrowstyle='-|>',mutation_scale=8,color=c,shrinkA=0,shrinkB=0))
def title(x,y,t): txt(x,y,t,8.3,N,True,'left')
def check_text(renderer):
    boxes=[]
    for t in ax.texts:
        v=t.get_window_extent(renderer)
        assert v.x0>=0 and v.x1<=fig.bbox.width and v.y0>=0 and v.y1<=fig.bbox.height,t
        for u,prev in boxes:
            assert not u.overlaps(v),(prev,t)
        boxes.append((v,t))
def end(name):
    # Tight raster and native PDF font extents can differ at small sizes.
    from matplotlib.backends.backend_pdf import RendererPdf
    fig.canvas.draw()
    check_text(fig.canvas.get_renderer())
    fig.set_dpi(72)
    check_text(RendererPdf(None,200,fig.bbox.height,fig.bbox.width))
    fig.set_dpi(200)
    buf=BytesIO()
    fig.savefig(buf,format='pdf',metadata={'CreationDate':None,'Creator':'OnePass'})
    assert b'/Subtype /Image' not in buf.getvalue()
    (HERE/'replay_outputs'/(name+'.pdf')).write_bytes(buf.getvalue())
    plt.close(fig)

def dash(x,y,Y):
    ax.plot([x,x],[y,Y],color=G,lw=.7,ls=(0,(2,2)),zorder=2)
def dot(x,y,c,marker='o',s=17):
    ax.scatter([x],[y],s=s,c=c,marker=marker,edgecolors='white',linewidths=.45,zorder=4)
def whisker(scale,y,mean,lo,hi,c,mark='o'):
    assert lo<=mean<=hi
    l,h=scale(lo),scale(hi)
    line(l,y,h,y,c,1.4)
    for x in [l,h]: line(x,y-2.4,x,y+2.4,c,.9)
    dot(scale(mean),y,c,mark,21)
MAIN_FIGS=('fig1_architecture','fig2_auditing')
APP_FIGS=()
def architecture():
    start(178)
    title(4,9,'One packed traversal')
    txt(476,9,'Shared 7B decoder   /   block-causal attention   /   span-local positions',7.5,G,False,'right')
    # The strip depicts order. Below it a connectivity matrix shows permissions
    # separately from the learned coefficients on the four scalar predictions.
    for a,b,t,c,ink in [(3,106,'Transcript + prompt',B,N),(111,70,'Audio bank',H,T),
                        (183,69,'Vision bank','#e9e6f8','#5a498e'),(254,51,'TA cues',B,N),
                        (307,51,'TV cues',B,N),(360,117,'Replay + joint cues',B,N)]:
        box(a,21,b,19,c)
        txt(a+b/2,30.5,t,8,ink,True)
    txt(4,53,'Readout',8,N,True,'left')
    for x,t in zip((100,147,194,254,318),('Text','Audio','Vision','Refresh','Score')):
        txt(x,53,t,8,N,True)
    line(4,61,336,61)
    for j,(tag,role,refresh) in enumerate([('Transcript','T','off'),('Text + audio','TA','A'),
                                            ('Text + vision','TV','V'),('Joint','TAV','A + V')]):
        y=72+j*20
        txt(5,y,tag,8,N,False,'left')
        for x,k in zip((100,147,194),'TAV'):
            if k in role:
                box(x-20,y-8,40,16,H)
                txt(x,y,'read',7.5,T,True)
            elif j==2 and k=='A':
                box(x-20,y-8,40,16,'#fff1e6',O,2)
                txt(x,y,'×',11,O,True)
            else:
                box(x-20,y-8,40,16,'#f3f5f7')
                txt(x,y,'–',8,G)
        txt(254,y,refresh,8,G)
        arrow(279,y,297,y)
        txt(317,y,'$p_{'+role+'}$',10,N)
        arrow(335,y,357,y)
    box(360,61,117,82,N,'none',4)
    txt(418,75,'Static readout',9,'white',True)
    txt(418,98,r'$F=\sum_S w_S\,p_S$',11,'white')
    txt(418,118,'Weights fixed for',7.8,'white')
    txt(418,130,'each availability',7.8,'white')
    line(4,144,336,144)
    box(3,152,474,23,'#fff1e6')
    txt(12,163.5,'C3 only',8,O,True,'left')
    txt(62,163.5,'Audio bank',8,N,True,'left')
    arrow(116,163.5,134,163.5,O)
    txt(142,163.5,'TV cues',8,N,True,'left')
    txt(196,163.5,'OnePass blocks this edge (×). C3 opens both cross-bank links.',7.7,N,False,'left')
    end(MAIN_FIGS[0])

def axis(l,r,y0,y1,bounds,ticks):
    low,high=bounds
    def scale(x):
        assert low<=x<=high,(x,bounds)
        return l+(r-l)*(x-low)/(high-low)
    for tick in ticks:
        x=scale(tick)
        if tick==0: dash(x,y0,y1)
        else: line(x,y0,x,y1,I,.5)
        txt(x,y1+7,'0' if tick==0 else f'{tick:g}',7,G)
    line(l,y1,r,y1,G,.55)
    return scale

def auditing(data):
    start(228)
    a=data
    title(4,8,'(a)  Paired AV replacement')
    title(193,8,'(b)  Single-stream replacement')
    line(184,0,184,226,I,.9)
    txt(4,23,'Change in MAE',8,G,False,'left')
    for ds,top,bounds,ticks in [('mosi',40,(-.006,.021),(0,.01,.02)),
                                 ('sims',137,(-.01,.1),(0,.04,.08))]:
        txt(4,top,DS[ds],8.5,N,True,'left')
        scale=axis(50,170,top+10,top+46,bounds,ticks)
        for c,label,offset,color,marker in [(CROSS,'Cross',19,N,'s'),(WITHIN,'Within',36,T,'o')]:
            txt(5,top+offset,label,8,color,False,'left')
            r=data['paired'][ds][c]
            whisker(scale,top+offset,*[r[s] for s in ('mean','lo','hi')],color,marker)
        box(3,top+64,173,17,H)
        txt(9,top+72.5,'Within-source mean |ΔF|',7.7,T,False,'left')
        txt(169,top+72.5,format(a['movement'][ds][WITHIN],'.3f'),8.5,T,True,'right')
    for x,label,color,marker in [(387,'Audio',T,'o'),(434,'Vision',O,'D')]:
        dot(x,8,color,marker,24)
        txt(x+7,8,label,8,color,True,'left')
    txt(192,25,'Backbone / data',7.6,G,False,'left')
    txt(319,25,'Magnitude  ΔM',8,N,True)
    txt(428,25,'Sign cost  ΔS',8,N,True)
    line(192,33,478,33)
    for y0,keys,bounds,ticks in [
        (47,['qwen_mosi','qwen_mosei','llama_mosi'],(-.008,.019),(-.005,0,.01)),
        (129,['qwen_sims','qwen_simsv2','llama_sims','within'],(-.012,.08),(0,.03,.06))]:
        if 'within' in keys: box(190,y0+49,289,20,H)
        scales=[axis(x,x+96,y0-10,y0+len(keys)*20-10,bounds,ticks) for x in (271,380)]
        for i,key in enumerate(keys):
            y=y0+i*20
            if key=='within':
                label='Q SIMS, within'
                streams=a['streams']['sims_within']
            else:
                b,ds=key.split('_')
                label=b[0].upper()+' '+DS[ds].replace('CH-','')
                streams=data['streams'][key]
            txt(193,y,label,8,N,key=='within','left')
            for scale,k in zip(scales,('delta_M','delta_S')):
                for m,off,color,mark in [('A',-3.8,T,'o'),('V',3.8,O,'D')]:
                    r=streams[m][k]
                    whisker(scale,y+off,r['mean'],r['lo'],r['hi'],color,mark)
    txt(192,219,'Q = Qwen     L = Llama     Shading marks the within-source control.',7.5,G,False,'left')
    end(MAIN_FIGS[1])

def render(report):
    architecture()
    auditing(report)
