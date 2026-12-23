"""All geometry in typographic points, rendered directly to vector PDF."""
import os,sys
from io import BytesIO
sys.dont_write_bytecode=True
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'.mplconfig'))
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle,FancyBboxPatch,FancyArrowPatch

HERE=Path(__file__).resolve().parent
mpl.rcParams.update({
    'pdf.fonttype': 42,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
    'mathtext.fontset': 'stixsans',
    'axes.unicode_minus': False,
})

N,T,O,G,I,B,H='#173754','#006f70','#af4c1b','#516578','#d3dfe6','#eef4f7','#e2f3ef'

def start(height,width=480,dpi=200):
    global fig,ax
    fig=plt.figure(figsize=(width/72,height/72),dpi=dpi,facecolor='white')
    ax=fig.add_axes([0,0,1,1],xlim=(0,width),ylim=(height,0))
    ax.axis('off')

def txt(x, y, s, size=7.0, c=N, b=False, ha='center', va='center', rot=0):
    return ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=c,
                   weight='bold' if b else 'normal', rotation=rot, zorder=7,
                   parse_math='$' in s)

def line(x0, y0, x1, y1, c=I, w=0.65, ls='-', z=2, cap='butt'):
    ax.plot([x0, x1], [y0, y1], lw=w, color=c, ls=ls, solid_capstyle=cap, zorder=z)

def rect(x, y, w, h, fc, ec='none', lw=0.45, z=2):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z))

def rbox(x, y, w, h, fc, ec='none', lw=0.5, r=2.0, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle=f'round,pad=0,rounding_size={r}',
                                fc=fc, ec=ec, lw=lw, zorder=z))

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
    dpi = fig.dpi
    fig.set_dpi(72)
    check_text(RendererPdf(None,200,fig.bbox.height,fig.bbox.width))
    fig.set_dpi(dpi)
    buf=BytesIO()
    fig.savefig(buf,format='pdf',metadata={'CreationDate':None,'Creator':'OnePass'})
    assert b'/Subtype /Image' not in buf.getvalue()
    (HERE/'replay_outputs'/(name+'.pdf')).write_bytes(buf.getvalue())
    plt.close(fig)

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
    txt(12,163.5,'OpenBank',8,O,True,'left')
    txt(62,163.5,'Audio bank',8,N,True,'left')
    arrow(116,163.5,134,163.5,O)
    txt(142,163.5,'TV cues',8,N,True,'left')
    txt(196,163.5,'OnePass blocks this edge (×). OpenBank opens both cross-bank links.',7.7,N,False,'left')
    end(MAIN_FIGS[0])

CONDS = ('cross_source', 'within_source', 'fixed_zeros', 'availability_removal')
COND_LABELS = ('Cross', 'Within', 'Zero', 'Del')
SEEDS = (1111, 2222, 3333)

# Harmonized ACL/Nature/CoMoR palette (aligned with Figure 1)
INK        = '#162B42'
MUTED      = '#4E6278'
AXIS_INK   = '#3B4E63'
GRID_LINE  = '#E6ECF2'
ZERO_LINE  = '#64748B'
CI_INK     = '#243447'
TEAL       = '#0F766E'
TEAL_BG    = '#E6F5F2'
TEAL_LINE  = '#7CC8BC'

BAR_COLORS = {
    'cross_source':         '#4C729A',  # slate blue
    'within_source':        '#2F9E92',  # academic teal
    'fixed_zeros':          '#A69BD1',  # soft lavender indigo
    'availability_removal': '#E59272',  # warm terracotta coral
}
BAR_EDGES = {
    'cross_source':         '#2D4E73',
    'within_source':        '#0F766E',
    'fixed_zeros':          '#6F63A8',
    'availability_removal': '#C2410C',
}

CMAP = LinearSegmentedColormap.from_list(
    'onepass_div',
    [
        (0.00, '#4E3F8E'),
        (0.25, '#9F94CE'),
        (0.50, '#FFFFFF'),
        (0.75, '#EEAE93'),
        (1.00, '#C2410C'),
    ],
)

WIDTH, HEIGHT = 480.0, 222.0

def fmt_compact(v, decimals=5):
    neg = v < 0
    s = f'{abs(v):.{decimals}f}'
    if s.startswith('0.'):
        s = s[1:]
    if s == '.' + '0' * decimals:
        neg = False
    return ('−' if neg else '') + s

def rel_luminance(rgb):
    r, g, b = rgb[:3]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b

def auditing(data):
    artifacts = HERE / 'artifacts'
    move_all = {}
    inter_ratio = {}
    for ds in ('mosi', 'sims'):
        move_all[ds] = {}
        inter_mag = {}
        for c in CONDS:
            # Use the same paired recipients for all three seeds and all four corners.
            corners = []
            for s in SEEDS:
                with np.load(artifacts / f'interventions/OnePass/{ds}/{c}/{s}.npz') as block:
                    if not corners:
                        pm = block['paired']
                    corners.append([block[k][pm, 4] for k in ('clean', 'A', 'V', 'AV')])
            cl, a, v, av = (np.stack(values) for values in zip(*corners))
            move_all[ds][c] = float(np.abs(av - cl).mean())
            inter_mag[c] = float(np.abs(cl - a - v + av).mean())
        inter_ratio[ds] = inter_mag['availability_removal'] / inter_mag['cross_source']

    start(HEIGHT, WIDTH, dpi=240)
    txt(3, 9.0, '(a) Prediction movement and error change', size=8.4, c=INK, b=True, ha='left')
    txt(272, 9.0, '(b) Single-stream error decomposition', size=8.4, c=INK, b=True, ha='left')

    # =========================================================================
    # PANEL (a): 2x2 OPEN-L SOLID BAR CHARTS
    # =========================================================================
    cols = [
        dict(ds='mosi', title='CMU-MOSI  (n = 685, [−3, +3])', x0=33.0, x1=136.0,
             mov_lim=(0.0, 0.130), mov_ticks=(0.0, 0.05, 0.10),
             err_lim=(-0.0055, 0.0245), err_ticks=(0.0, 0.01, 0.02)),
        dict(ds='sims', title='CH-SIMS  (n = 452, [−1, +1])', x0=160.0, x1=261.0,
             mov_lim=(0.0, 0.255), mov_ticks=(0.0, 0.10, 0.20),
             err_lim=(0.0, 0.118), err_ticks=(0.0, 0.05, 0.10)),
    ]

    top_y0, top_y1 = 33.0, 96.5
    bot_y0, bot_y1 = 116.5, 188.5

    txt(7.5, (top_y0 + top_y1) / 2, 'Movement |ΔF|', size=7.1, c=INK, b=True, rot=90)
    txt(7.5, (bot_y0 + bot_y1) / 2, 'Utility ΔMAE', size=7.1, c=INK, b=True, rot=90)

    for col in cols:
        ds = col['ds']
        x0, x1 = col['x0'], col['x1']
        w_plot = x1 - x0
        txt((x0 + x1) / 2, 22.0, col['title'], size=7.2, c=INK, b=True)

        n_bars = len(CONDS)
        slot = w_plot / n_bars
        bar_w = slot * 0.64
        xs = [x0 + (i + 0.5) * slot for i in range(n_bars)]

        # --- TOP ROW: Movement |Delta F| ---
        lo, hi = col['mov_lim']
        def y_mov(val):
            return top_y1 - (top_y1 - top_y0) * (val - lo) / (hi - lo)

        for t in col['mov_ticks']:
            yt = y_mov(t)
            if t > 0:
                line(x0, yt, x1, yt, c=GRID_LINE, w=0.55, z=1)
            line(x0 - 2.0, yt, x0, yt, c=AXIS_INK, w=0.6, z=3)
            tlbl = '0' if t == 0 else fmt_compact(t, 2)
            txt(x0 - 3.6, yt, tlbl, size=6.2, c=MUTED, ha='right')
        line(x0, top_y0, x0, top_y1, c=AXIS_INK, w=0.65, z=3)
        line(x0, top_y1, x1, top_y1, c=AXIS_INK, w=0.65, z=3)

        for i, c in enumerate(CONDS):
            val = move_all[ds][c]
            yt = y_mov(val)
            rect(xs[i] - bar_w / 2, yt, bar_w, top_y1 - yt,
                 fc=BAR_COLORS[c], ec=BAR_EDGES[c], lw=0.45, z=2.5)
            txt(xs[i], yt - 4.8, fmt_compact(val, 3), size=6.25, c=INK)

        # Crisp |I| inflation callout cleanly above Deletion bar with clear pointer
        del_x = xs[3]
        del_top = y_mov(move_all[ds]['availability_removal'])
        badge_y = top_y0 + 3.0
        badge_txt = f"|I|: {inter_ratio[ds]:.1f}× Cross"
        rbox(del_x - 27.5, badge_y - 5.0, 44.5, 10.0, fc='#FFF2EC', ec='#E9B49B', lw=0.5, r=2.0, z=5)
        txt(del_x - 5.2, badge_y, badge_txt, size=5.95, c='#B43908', b=True)
        line(del_x, badge_y + 5.0, del_x, del_top - 9.0, c='#C2410C', w=0.65, z=4.5, cap='round')

        # --- BOTTOM ROW: Utility Delta MAE + 95% CI ---
        lo, hi = col['err_lim']
        def y_err(val):
            return bot_y1 - (bot_y1 - bot_y0) * (val - lo) / (hi - lo)

        y0_line = y_err(0.0)
        for t in col['err_ticks']:
            yt = y_err(t)
            if t != 0:
                line(x0, yt, x1, yt, c=GRID_LINE, w=0.55, z=1)
            line(x0 - 2.0, yt, x0, yt, c=AXIS_INK, w=0.6, z=3)
            tlbl = '0' if t == 0 else fmt_compact(t, 2)
            txt(x0 - 3.6, yt, tlbl, size=6.2, c=INK if t == 0 else MUTED, b=(t == 0), ha='right')
        line(x0, bot_y0, x0, bot_y1, c=AXIS_INK, w=0.65, z=3)
        line(x0, bot_y1, x1, bot_y1, c=AXIS_INK, w=0.65, z=3)
        if abs(y0_line - bot_y1) > 0.5:
            line(x0, y0_line, x1, y0_line, c=ZERO_LINE, w=0.65, ls='-', z=2.2)

        for i, c in enumerate(CONDS):
            r = data['paired'][ds][c]
            mean, lo_ci, hi_ci = r['mean'], r['lo'], r['hi']
            ym = y_err(mean)
            by = min(ym, y0_line)
            bh = abs(ym - y0_line)
            if bh > 0.2:
                rect(xs[i] - bar_w / 2, by, bar_w, bh,
                     fc=BAR_COLORS[c], ec=BAR_EDGES[c], lw=0.45, z=2.5)
            ylo, yhi = y_err(lo_ci), y_err(hi_ci)
            cap_half = 2.35
            line(xs[i], ylo, xs[i], yhi, c=CI_INK, w=0.72, z=5, cap='round')
            line(xs[i] - cap_half, ylo, xs[i] + cap_half, ylo, c=CI_INK, w=0.72, z=5, cap='round')
            line(xs[i] - cap_half, yhi, xs[i] + cap_half, yhi, c=CI_INK, w=0.72, z=5, cap='round')

            sig = (lo_ci > 0) or (hi_ci < 0)
            lbl = fmt_compact(mean, 5)
            txt(xs[i], yhi - 5.2, lbl, size=5.7,
                c=TEAL if (ds == 'mosi' and c == 'within_source') else INK, b=sig)

            # Uniform disciplined x-axis labels
            txt(xs[i], bot_y1 + 7.5, COND_LABELS[i], size=6.55, c=INK, b=False)

    # Shared compact legend under Panel (a)
    leg_y = 211.5
    leg_items = [
        ('cross_source', 'Cross-source'),
        ('within_source', 'Within-source'),
        ('fixed_zeros', 'Fixed zeroing'),
        ('availability_removal', 'Deletion'),
    ]
    lx = 24.0
    for c, label in leg_items:
        rect(lx, leg_y - 2.9, 6.8, 5.8, fc=BAR_COLORS[c], ec=BAR_EDGES[c], lw=0.45, z=4)
        txt(lx + 9.2, leg_y, label, size=6.35, c=MUTED, ha='left')
        lx += 9.2 + len(label) * 3.35 + 11.0

    # =========================================================================
    # PANEL (b): 7 x 4 ANNOTATED VECTOR DIVERGING HEATMAP
    # =========================================================================
    hm_label_x = 327.0
    cell_w = 34.0
    cell_h = 16.0
    gap_mod = 5.5
    gap_group = 11.0
    gap_within = 3.8

    col_xs = [
        332.0,
        332.0 + cell_w,
        332.0 + 2 * cell_w + gap_mod,
        332.0 + 3 * cell_w + gap_mod,
    ]

    hdr_y1 = 22.0
    hdr_y2 = 32.5
    txt(col_xs[0] + cell_w, hdr_y1, 'Audio', size=7.4, c=TEAL, b=True)
    line(col_xs[0] + 2, hdr_y1 + 5.2, col_xs[1] + cell_w - 2, hdr_y1 + 5.2, c='#8FD3C7', w=0.85, z=3)
    txt(col_xs[2] + cell_w, hdr_y1, 'Vision', size=7.4, c='#C2410C', b=True)
    line(col_xs[2] + 2, hdr_y1 + 5.2, col_xs[3] + cell_w - 2, hdr_y1 + 5.2, c='#EAB39B', w=0.85, z=3)

    for cx, clbl in zip(col_xs, ('ΔM', 'ΔS', 'ΔM', 'ΔS')):
        txt(cx + cell_w / 2, hdr_y2, clbl, size=7.0, c=INK, b=True)

    rows_spec = [
        ('qwen_mosi',   'Q-MOSI',    'en', 0.015, 0.0),
        ('qwen_mosei',  'Q-MOSEI',   'en', 0.015, 0.0),
        ('llama_mosi',  'L-MOSI',    'en', 0.015, 0.0),
        ('qwen_sims',   'Q-SIMS',    'zh', 0.055, gap_group),
        ('qwen_simsv2', 'Q-SIMS v2', 'zh', 0.055, 0.0),
        ('llama_sims',  'L-SIMS',    'zh', 0.055, 0.0),
        ('sims_within', 'Q-SIMS†',   'zh', 0.055, gap_within),
    ]

    norm_en = TwoSlopeNorm(vmin=-0.015, vcenter=0.0, vmax=0.015)
    norm_zh = TwoSlopeNorm(vmin=-0.055, vcenter=0.0, vmax=0.055)

    y_cur = 40.0
    en_top = y_cur
    en_bot = zh_top = zh_cross_bot = within_top = within_bot = None

    # English group label aligned cleanly with ΔM/ΔS header baseline
    txt(hm_label_x, hdr_y2, 'English [−3, +3]', size=5.95, c=MUTED, b=True, ha='right')

    for idx, (key, label, grp, vmax, dy_extra) in enumerate(rows_spec):
        y_cur += dy_extra
        if idx == 3:
            zh_top = y_cur
            txt(hm_label_x, y_cur - gap_group / 2 + 0.5, 'Chinese [−1, +1]',
                size=5.95, c=MUTED, b=True, ha='right')
        if idx == 6:
            within_top = y_cur

        is_within = (key == 'sims_within')
        if is_within:
            # Sleek soft-teal pill directly behind Q-SIMS† label (no floating distant bar)
            rbox(286.5, y_cur + 2.0, 42.5, cell_h - 4.0, fc=TEAL_BG, ec=TEAL_LINE, lw=0.5, r=2.5, z=2.5)
            txt(hm_label_x - 1.5, y_cur + cell_h / 2, label, size=6.7, c=TEAL, b=True, ha='right')
        else:
            txt(hm_label_x, y_cur + cell_h / 2, label, size=6.75, c=INK, b=False, ha='right')

        st = data['streams'][key]
        norm = norm_en if grp == 'en' else norm_zh
        entries = [
            st['A']['delta_M'], st['A']['delta_S'],
            st['V']['delta_M'], st['V']['delta_S'],
        ]
        for j, rec in enumerate(entries):
            val = rec['mean']
            sig = (rec['lo'] > 0) or (rec['hi'] < 0)
            rgba = CMAP(norm(np.clip(val, -vmax, vmax)))
            rect(col_xs[j], y_cur, cell_w, cell_h, fc=rgba, ec='white', lw=0.9, z=2.5)
            ink_c = '#FFFFFF' if rel_luminance(rgba) < 0.50 else ('#162B42' if sig else '#41556B')
            txt(col_xs[j] + cell_w / 2, y_cur + cell_h / 2, fmt_compact(val, 5),
                size=6.3, c=ink_c, b=sig)

        y_cur += cell_h
        if idx == 2:
            en_bot = y_cur
        if idx == 5:
            zh_cross_bot = y_cur
        if idx == 6:
            within_bot = y_cur

    # Separate crisp outer frames for English (3 rows), Chinese cross (3 rows), and Chinese within (1 row, teal frame!)
    for bx in (col_xs[0], col_xs[2]):
        rect(bx, en_top, 2 * cell_w, en_bot - en_top, fc='none', ec='#CBD5E1', lw=0.6, z=4)
        rect(bx, zh_top, 2 * cell_w, zh_cross_bot - zh_top, fc='none', ec='#CBD5E1', lw=0.6, z=4)
        rect(bx, within_top, 2 * cell_w, within_bot - within_top, fc='none', ec=TEAL_LINE, lw=0.75, z=4)

    # Dual compact vector colorbars at bottom of Panel (b)
    cb_y = within_bot + 14.0
    cb_h = 5.4
    cb_specs = [
        (col_xs[0], 2 * cell_w, 'English (±.015)', '−.015', '0', '+.015'),
        (col_xs[2], 2 * cell_w, 'Chinese (±.055)', '−.055', '0', '+.055'),
    ]
    n_steps = 40
    for bx, bw, title_s, l_lbl, m_lbl, r_lbl in cb_specs:
        txt(bx + bw / 2, cb_y - 4.8, title_s, size=6.0, c=MUTED, b=True)
        sw = bw / n_steps
        for s in range(n_steps):
            frac = (s + 0.5) / n_steps
            rect(bx + s * sw, cb_y, sw + 0.15, cb_h, fc=CMAP(frac), ec='none', z=2.5)
        rect(bx, cb_y, bw, cb_h, fc='none', ec='#94A3B8', lw=0.5, z=3.5)
        txt(bx, cb_y + cb_h + 5.2, l_lbl, size=5.7, c=MUTED, ha='left')
        txt(bx + bw / 2, cb_y + cb_h + 5.2, m_lbl, size=5.7, c=INK, b=True)
        txt(bx + bw, cb_y + cb_h + 5.2, r_lbl, size=5.7, c=MUTED, ha='right')

    # Clean rigorous legend under row labels
    txt(hm_label_x, cb_y + 1.0, 'Bold: CI excl. 0', size=5.95, c=INK, b=True, ha='right')
    txt(hm_label_x, cb_y + 9.5, '† Within-source', size=5.95, c=TEAL, ha='right')

    end(MAIN_FIGS[1])

def render(report):
    architecture()
    auditing(report)
