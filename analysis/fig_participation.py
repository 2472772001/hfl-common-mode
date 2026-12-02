# Paper figure 7: test accuracy versus the participation rate (Section 7.5; values in Table E.1).
#   python analysis/fig_participation.py <supp_tables.csv> [output.pdf]
# supp_tables.csv is written by supp_read.py from the run logs; rows S2_c10 and S2_c100 hold, for each
# participation rate (10, 20, 50, 100 %) and method, the per-seed final accuracies (mean test accuracy
# over the last 10 evaluations of a run).
# Same style as fig_paper.py: one colour, line style and marker per method (Okabe-Ito).
# At 100 % participation MTGC, MTGC with uniform weights and ZS-MTGC are the same algorithm (Corollary 'Equal weights', Section 4.3),
# so only MTGC was run there and the three curves end at its value, drawn as one shared marker.
# Plotting code drafted with Claude Opus 5.5 (Anthropic) and checked by the authors.
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

W = 468.0 / 72.0              # text width of the manuscript (elsarticle 3p), inches
FW, H = W - 0.12, 2.3
STYLE = {
    'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.titlelocation': 'left', 'axes.titleweight': 'normal',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.7,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
    'legend.frameon': False, 'mathtext.fontset': 'stixsans', 'lines.solid_capstyle': 'round',
    'xtick.major.size': 3.0, 'ytick.major.size': 3.0, 'patch.linewidth': 0.6,
    'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'ps.fonttype': 42}
GRIDC = '#E6E6E6'
SHARED = '#333333'
COL = {'mtgc_x': '#D55E00', 'mtgc': '#0072B2', 'mtgc_u': '#009E73', 'hfedavg': '#555555'}
STY = {'mtgc_x':  dict(ls='-', marker='o', lw=1.9, ms=4.6, z=6),
       'mtgc':    dict(ls=(0, (4.5, 2.0)), marker='s', lw=1.35, ms=4.2, z=5),
       'mtgc_u':  dict(ls=(0, (6, 1.8, 1.4, 1.8)), marker='D', lw=1.35, ms=3.9, z=4),
       'hfedavg': dict(ls=(0, (1.2, 1.6)), marker='^', lw=1.5, ms=4.5, z=3)}
LABEL = {'mtgc_x': 'Ours', 'mtgc': 'MTGC', 'mtgc_u': 'MTGC, uniform weights', 'hfedavg': 'HFedAvg'}
ORDER = ('mtgc_x', 'mtgc', 'mtgc_u', 'hfedavg')       # legend order, as in Fig. 2
RATES = (10, 20, 50, 100)
DSETS = (('S2_c10', 'CIFAR-10', 'a'), ('S2_c100', 'CIFAR-100', 'b'))


def load(csv):
    """{(table, rate, method): per-seed accuracies in %}"""
    df = pd.read_csv(csv)
    df = df[df['table'].isin([t for t, _, _ in DSETS])]
    return {(r['table'], int(r['column']), r['method']): np.array(str(r['values']).split(), float)
            for _, r in df.iterrows()}


def stats(v):
    return v.mean(), (v.std(ddof=1) if v.size > 1 else 0.0)


def make_figure(csv):
    plt.rcParams.update(STYLE)
    acc = load(csv)
    fig, axes = plt.subplots(1, 2, figsize=(FW, H), layout='constrained')
    for ax, (tab, title, letter) in zip(axes, DSETS):
        handles = {}
        full, full_sd = stats(acc[(tab, 100, 'mtgc')])          # shared value of the corrected methods at 100 %
        for key in ORDER:
            s = STY[key]
            xs = [p for p in RATES if (tab, p, key) in acc]
            mu, sd = map(np.array, zip(*[stats(acc[(tab, p, key)]) for p in xs]))
            shared = key in ('mtgc', 'mtgc_u', 'mtgc_x')
            if shared and 100 not in xs:                         # identical to MTGC at full participation
                xs, mu, sd = xs + [100], np.append(mu, full), np.append(sd, full_sd)
            n_own = len(xs) - 1 if shared else len(xs)           # markers of the method's own runs
            ax.plot(xs, mu, color=COL[key], ls=s['ls'], lw=s['lw'], zorder=s['z'])
            ax.errorbar(xs[:n_own], mu[:n_own], yerr=sd[:n_own], fmt='none', ecolor=COL[key],
                        elinewidth=0.8, capsize=2.0, capthick=0.8, zorder=s['z'])
            ax.plot(xs[:n_own], mu[:n_own], ls='none', marker=s['marker'], ms=s['ms'], color=COL[key],
                    mec='white', mew=0.6, zorder=s['z'] + 0.5)
            handles[key] = plt.Line2D([], [], color=COL[key], ls=s['ls'], lw=s['lw'], marker=s['marker'],
                                      ms=s['ms'], mec='white', mew=0.6, label=LABEL[key])
        ax.errorbar([100], [full], yerr=[full_sd], fmt='none', ecolor=SHARED, elinewidth=0.8, capsize=2.0,
                    capthick=0.8, zorder=9)
        ax.plot([100], [full], ls='none', marker='o', ms=5.6, mfc='white', mec=SHARED, mew=1.1, zorder=10)
        ax.annotate('corrected methods coincide at 100%', xy=(100, full), xytext=(-6, 6),
                    textcoords='offset points', ha='right', va='bottom', fontsize=7, color='#4D4D4D')
        ax.set_xscale('log')
        ax.xaxis.set_major_locator(FixedLocator(RATES))
        ax.xaxis.set_major_formatter(FixedFormatter([str(p) for p in RATES]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(8.6, 116)
        ax.set_xlabel('Participation rate (%)')
        ax.set_title(title)
        ax.text(-0.13, 1.02, letter, transform=ax.transAxes, fontweight='bold', fontsize=10, va='bottom',
                ha='left')
        ax.yaxis.grid(True, color=GRIDC, lw=0.6)
        ax.set_axisbelow(True)
        ax.margins(y=0.06)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.10 * (hi - lo))                   # room for the note above the shared marker
    axes[0].set_ylabel('Test accuracy (%)')
    fig.legend(handles=[handles[k] for k in ORDER], loc='outside upper center', ncols=len(ORDER),
               handlelength=2.8, columnspacing=1.6, handletextpad=0.6)
    return fig


if __name__ == '__main__':
    out = sys.argv[2] if len(sys.argv) > 2 else 'fig_sens_part.pdf'
    fig = make_figure(sys.argv[1])
    fig.savefig(out)
    plt.close(fig)
