# Paper figures 4-6 (accuracy curves and uplink volume) from the logged runs.
#   in the code folder:   python analysis/fig_paper.py <results root>     (root holds the results*/ folders)
#   -> fig_pp_curves.pdf, fig_comp_curves.pdf, fig_bits.pdf in the current folder
# One colour per method in every figure (Okabe-Ito, colour-blind safe): ours vermilion, MTGC blue,
# MTGC with uniform weights green, HFedAvg grey; uncompressed references are lighter lines without markers.
# Line style and marker differ per method, so the figures also read in greyscale.
# Plotting code drafted with Claude Opus 5.5 (Anthropic) and checked by the authors.
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(_here), os.getcwd()):           # grid_common.py and the simulators' argument parsers
    if _p not in sys.path:
        sys.path.append(_p)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
import grid_common as G

ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'
IDX = G.load_index(ROOT)

W = 468.0 / 72.0              # text width of the manuscript (elsarticle 3p), inches
FW, H = W - 0.12, 2.3         # canvas; the tight bounding box adds the padding
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.titlelocation': 'left', 'axes.titleweight': 'normal',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.7,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
    'legend.frameon': False, 'mathtext.fontset': 'stixsans', 'lines.solid_capstyle': 'round',
    'xtick.major.size': 3.0, 'ytick.major.size': 3.0, 'patch.linewidth': 0.6,
    'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'ps.fonttype': 42})
GRIDC = '#E6E6E6'
COL = {'ours': '#D55E00', 'mtgc': '#0072B2', 'mtgc_u': '#009E73', 'hfedavg': '#555555'}
STY = {'ours':    dict(ls='-', marker='o', lw=1.9, ms=4.0, z=6),
       'mtgc':    dict(ls=(0, (4.5, 2.0)), marker='s', lw=1.35, ms=3.6, z=5),
       'mtgc_u':  dict(ls=(0, (6, 1.8, 1.4, 1.8)), marker='D', lw=1.35, ms=3.3, z=4),
       'hfedavg': dict(ls=(0, (1.2, 1.6)), marker='^', lw=1.5, ms=3.9, z=3)}
S3 = (0, 1, 2)


def tint(c, f=0.45):
    r, g, b = to_rgb(c)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def runs(items):
    out = []
    for eng, tag, argv in items:
        cfg = G.norm(eng, vars(G.parser(eng)(argv + ['--tag', tag])))
        hit = G.find(IDX, eng, cfg)
        if hit is None:
            raise SystemExit('missing run: %s' % tag)
        out.append(hit[1])
    return out


def curve(items, x='round'):
    """x values (edge rounds, or cumulative uploads) and the per-seed accuracy in %"""
    rs = runs(items)
    A = 100 * np.array([r['acc'] for r in rs], float)
    if x == 'round':
        xs = np.array(rs[0]['round'], float) if 'round' in rs[0] else 10.0 * np.arange(1, A.shape[1] + 1)
    else:
        xs = np.array(rs[0]['uploads'], float)
    return xs, A


def series(ax, x, A, key, label, off=0, every=6, band=True, ref=False):
    mu, sd = A.mean(0), A.std(0, ddof=1)
    s = STY[key]
    c = tint(COL[key]) if ref else COL[key]
    h, = ax.plot(x, mu, color=c, ls=s['ls'], lw=1.15 if ref else s['lw'], zorder=s['z'] - (3 if ref else 0),
                 marker=None if ref else s['marker'], ms=s['ms'], markevery=(off, every),
                 mec='white', mew=0.6, label=label)
    if band and not ref:
        ax.fill_between(x, mu - sd, mu + sd, color=COL[key], alpha=0.16, lw=0, zorder=1)
    return h


def frame(ax, title, letter):
    ax.set_title(title)
    ax.text(-0.13, 1.02, letter, transform=ax.transAxes, fontweight='bold', fontsize=10, va='bottom', ha='left')
    ax.yaxis.grid(True, color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)
    ax.margins(x=0.02, y=0.05)


def save(fig, name, handles, ncols=None):
    fig.legend(handles=handles, loc='outside upper center', ncols=ncols or len(handles),
               handlelength=2.8, columnspacing=1.6, handletextpad=0.6)
    fig.savefig(name + '.pdf')
    plt.close(fig)


DSETS = (('c10', 'CIFAR-10', 'a'), ('c100', 'CIFAR-100', 'b'))

# ------------------------------------------------------------------ Fig. 2: partial participation (20%)
fig, axes = plt.subplots(1, 2, figsize=(FW, H), layout='constrained')
for ax, (ds, title, letter) in zip(axes, DSETS):
    hs = []
    for key, lab, off in (('ours', 'Ours', 0), ('mtgc', 'MTGC', 2), ('mtgc_u', 'MTGC, uniform weights', 4),
                          ('hfedavg', 'HFedAvg', 1)):
        xs, A = curve([G.pp(ds, 20, 'mtgc_x' if key == 'ours' else key, s) for s in S3])
        hs.append(series(ax, xs / 10.0, A, key, lab, off=off))          # evaluated every global round = 10 edge rounds
    ax.set_xlabel('Global round')
    ax.set_xticks(range(0, 51, 10))
    frame(ax, title, letter)
axes[0].set_ylabel('Test accuracy (%)')
save(fig, 'fig_pp_curves', hs)

# ------------------------------------------------------------------ Fig. 3: compressed uplinks (Top-K 10%)
fig, axes = plt.subplots(1, 2, figsize=(FW, H), layout='constrained')
for ax, (ds, title, letter) in zip(axes, DSETS):
    hs = []
    for key, setting, meth, lab, off, ref in (('ours', 'top10', 'mtgc_x', 'Ours', 0, False),
                                              ('mtgc', 'top10', 'mtgc', 'MTGC + EF', 2, False),
                                              ('hfedavg', 'top10', 'hfedavg', 'HFedAvg + EF', 4, False),
                                              ('mtgc', 'sync', 'mtgc', 'MTGC, no compression', 0, True)):
        xs, A = curve([G.ct(ds, setting, meth, s) for s in S3])
        hs.append(series(ax, xs / 10.0, A, key, lab, off=off, ref=ref))
    ax.set_xlabel('Global round')
    ax.set_xticks(range(0, 51, 10))
    frame(ax, title, letter)
axes[0].set_ylabel('Test accuracy (%)')
save(fig, 'fig_comp_curves', hs)

# ------------------------------------------------------------------ Fig. 4: accuracy vs cumulative uplink volume
# a Top-K 10% message (values and indices) counts as 0.2 uncompressed uploads
fig, axes = plt.subplots(1, 2, figsize=(FW, H + 0.1), layout='constrained')
ticks = [2, 5, 10, 20, 50, 100, 200, 500]
for ax, (ds, title, letter) in zip(axes, DSETS):
    hs = []
    for key, setting, meth, unit, lab, ref in (('ours', 'top10', 'mtgc_x', 0.2, 'Ours, Top-K 10%', False),
                                               ('mtgc', 'sync', 'mtgc', 1.0, 'MTGC, no compression', True),
                                               ('mtgc', 'top10', 'mtgc', 0.2, 'MTGC + EF, Top-K 10%', False),
                                               ('hfedavg', 'sync', 'hfedavg', 1.0, 'HFedAvg, no compression', True)):
        xs, A = curve([G.ct(ds, setting, meth, s) for s in S3], x='uploads')
        hs.append(series(ax, xs * unit, A, key, lab, band=False, ref=ref))
    ax.set_xscale('log')
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
    ax.xaxis.set_minor_locator(NullLocator())
    frame(ax, title, letter)
axes[0].set_ylabel('Test accuracy (%)')
fig.supxlabel('Cumulative edge–cloud uplink volume (in uncompressed model uploads)', fontsize=9)
save(fig, 'fig_bits', hs, ncols=2)
print('saved fig_pp_curves.pdf, fig_comp_curves.pdf, fig_bits.pdf')
