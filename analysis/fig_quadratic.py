# Theory-validation figure (Fig. 8): stationary E||grad f||^2 at 20% participation on the quadratic instances of
# check_theorem.py, from the precomputed fig_quadratic.json (recompute it with fig_quadratic_data.py).
#   cd analysis && python fig_quadratic.py   -> fig_quadratic.pdf
# Colours, line styles and markers as in fig_paper.py: ours vermilion, MTGC blue, HFedAvg grey.
# Plotting code drafted with Claude Opus 5.5 (Anthropic) and checked by the authors.
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator, LogLocator, LogFormatterMathtext

D = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig_quadratic.json')))
W = 468.0 / 72.0
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.titlelocation': 'left', 'axes.titleweight': 'normal',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.7,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
    'legend.frameon': False, 'mathtext.fontset': 'stixsans', 'lines.solid_capstyle': 'round',
    'xtick.major.size': 3.0, 'ytick.major.size': 3.0, 'patch.linewidth': 0.6,
    'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'ps.fonttype': 42})
STY = {'table':   dict(color='#D55E00', ls='-', marker='o', lw=1.9, ms=5.2, zorder=6, label='Ours'),
       'mtgc':    dict(color='#0072B2', ls=(0, (4.5, 2.0)), marker='s', lw=1.35, ms=4.8, zorder=5, label='MTGC'),
       'hfedavg': dict(color='#555555', ls=(0, (1.2, 1.6)), marker='^', lw=1.5, ms=5.1, zorder=3, label='HFedAvg')}

fig, axes = plt.subplots(1, 2, figsize=(W - 0.12, 2.3), layout='constrained')
panels = (('a', 's_out', 'Spread between edges', r'Inter-edge spread $s_{\mathrm{out}}$ (relative)'),
          ('b', 's_in', 'Spread within edges', r'Intra-edge spread $s_{\mathrm{in}}$ (relative)'))
for ax, (key, xk, title, xl) in zip(axes, panels):
    xs = np.asarray(D[xk], float)
    hs = [ax.plot(xs, D[key][m], mec='white', mew=0.7, **STY[m])[0] for m in ('table', 'mtgc', 'hfedavg')]
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.xaxis.set_major_locator(FixedLocator(xs))
    ax.xaxis.set_major_formatter(FixedFormatter(['%g' % v for v in xs]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.set_xlabel(xl)
    ax.set_title(title)
    ax.text(-0.13, 1.02, key, transform=ax.transAxes, fontweight='bold', fontsize=10, va='bottom', ha='left')
    ax.yaxis.grid(True, color='#E6E6E6', lw=0.6)
    ax.set_axisbelow(True)
    ax.margins(x=0.02, y=0.05)
axes[0].set_ylabel(r'Stationary $\mathbb{E}\,\|\nabla f(x)\|^2$')
axes[1].text(0.03, 0.97, '↓ lower = better', transform=axes[1].transAxes, color='#8A8A8A', fontsize=8,
             va='top', ha='left')
fig.legend(handles=hs, loc='outside upper center', ncols=3, handlelength=2.8, columnspacing=1.6, handletextpad=0.6)
fig.savefig('fig_quadratic.pdf')
print('saved fig_quadratic.pdf')
