"""
supp_read.py -- tables of the supplementary experiments (and the grid runs they are compared with), from every
finished run in results*/ . Accuracy = mean of the last 10 evaluations, in %, mean +- std over seeds; "(n)" = seeds
finished when fewer than planned; "dagger" = a run diverged.  Writes supp_tables.csv (per-seed values).
Run:  python supp_read.py
"""
import csv
import numpy as np
import grid_common as G
import supp_plan as S

idx = G.load_index()
rows_csv = []


def acc_of(item):
    eng, tag, argv = item
    cfg = G.norm(eng, vars(G.parser(eng)(argv + ['--tag', tag])))
    hit = G.find(idx, eng, cfg)
    if not hit:
        return None
    j = hit[1]
    a = 100 * np.array(j['acc'], float)
    if len(a) < 10:
        return None
    div = not np.isfinite(j['loss'][-1])
    return (float(np.nanmean(a[-10:])) if np.isfinite(a[-10:]).any() else 0.0), div


def cell(items, table, col, row, planned=None):
    vals, div = [], False
    for it in items:
        r = acc_of(it)
        if r is not None:
            vals.append(r[0]); div |= r[1]
    rows_csv.append(dict(table=table, column=col, method=row, n=len(vals),
                         mean=round(float(np.mean(vals)), 2) if vals else '',
                         std=round(float(np.std(vals, ddof=1)), 2) if len(vals) > 1 else '',
                         values=' '.join('%.2f' % v for v in vals)))
    if not vals:
        return '—'
    s = '%.1f' % np.mean(vals) + (' ± %.1f' % np.std(vals, ddof=1) if len(vals) > 1 else '')
    if planned and len(vals) < planned:
        s += ' (%d)' % len(vals)
    return s + (' †' if div else '')


def table(title, cols, rows):
    print('\n### ' + title + '\n')
    print('| | ' + ' | '.join(c for c, _ in cols) + ' |')
    print('|---|' + '---|' * len(cols))
    for lab, fn in rows:
        print('| %s | ' % lab + ' | '.join(fn(c) for _, c in cols) + ' |')


NAME = {'hfedavg': 'HFedAvg', 'mtgc': 'MTGC', 'mtgc_u': 'MTGC, uniform edge weights',
        'mtgc_c': 'MTGC, coordinated sampling', 'mtgc_x': 'ZS-MTGC (ours)', 'mtgc_x_u': 'ours, uniform edge weights'}
S2_ = (0, 1)
S3_ = (0, 1, 2)

# ---- S1: ResNet-18 on CIFAR-100
cols = [('20% participation', 'pp20'), ('Top-K 10% (+EF)', 'top10'), ('Top-K 1% (+EF)', 'top1'), ('uncompressed', 'sync')]


def r18(meth):
    def f(col):
        if col == 'pp20':
            return cell([G.pp('r18', 20, meth, s) for s in S2_], 'S1', col, meth, 2)
        if meth not in S.COMP:
            return ''
        if col == 'sync':
            return '= MTGC' if meth == 'mtgc_x' else cell([G.ct('r18', 'sync', meth, s) for s in S2_], 'S1', col, meth, 2)
        return cell([G.ct('r18', col, meth, s) for s in S2_], 'S1', col, meth, 2)
    return f


table('S1: ResNet-18 (GroupNorm, 11.2M parameters) on CIFAR-100, 2 seeds', cols,
      [(NAME[m], r18(m)) for m in S.PP_R18] +
      [('(analysis) exact re-centring, not implementable', lambda c: cell([G.ct('r18', 'top10', 'mtgc_rc', 0)], 'S1', c, 'oracle')
        if c == 'top10' else '')])

# ---- S2: participation rate
for ds in ('c10', 'c100'):
    cols = [('10%', 10), ('20%', 20), ('50%', 50), ('100% (sync)', 100)]

    def part(meth, ds=ds):
        def f(rate):
            if rate == 100:
                if meth in ('mtgc_u', 'mtgc_x'):
                    return '= MTGC'
                return cell([G.ct(ds, 'sync', meth, s) for s in S3_], 'S2_' + ds, rate, meth, 3)
            seeds = S3_ if rate == 20 else S2_
            return cell([G.pp(ds, rate, meth, s) for s in seeds], 'S2_' + ds, rate, meth, len(seeds))
        return f
    table('S2: participation rate, %s (10%%: new, 2 seeds; 20%%: 3 seeds; 50%%: 2 seeds; 100%%: synchronous runs)'
          % G.DS_NAME[ds], cols, [(NAME[m], part(m)) for m in S.PP_SENS])

# ---- S3: Dirichlet alpha (CIFAR-10)
cols = [('alpha 0.1', 'c10'), ('alpha 0.5', 'c10a05'), ('alpha 1.0', 'c10a10')]
table('S3a: data heterogeneity at 20% participation, CIFAR-10 (alpha 0.1: 3 seeds; others: 2 seeds)', cols,
      [(NAME[m], (lambda ds, m=m: cell([G.pp(ds, 20, m, s) for s in (S3_ if ds == 'c10' else S2_)], 'S3a', ds, m,
                                        3 if ds == 'c10' else 2))) for m in S.PP_SENS])
table('S3b: data heterogeneity with Top-K 10% uplinks, CIFAR-10 (alpha 0.1: 3 seeds; others: seed 0)', cols,
      [(NAME[m], (lambda ds, m=m: cell([G.ct(ds, 'top10', m, s) for s in (S3_ if ds == 'c10' else (0,))], 'S3b', ds, m)))
       for m in S.COMP])

# ---- S4: E and K under Top-K 10% (CIFAR-10, seed 0; the E=10/K=20 column is the grid's 3-seed mean)
cols = [('E=5', 'top10E5'), ('E=10, K=20', 'top10'), ('E=20', 'top10E20'), ('K=10', 'top10K10'), ('K=40', 'top10K40')]
table('S4: edge rounds per cloud round (E) and local steps (K), Top-K 10%, CIFAR-10 (seed 0; middle column 3 seeds)',
      cols, [(NAME[m], (lambda st, m=m: cell([G.ct('c10', st, m, s) for s in (S3_ if st == 'top10' else (0,))],
                                              'S4', st, m))) for m in S.COMP])

with open('supp_tables.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['table', 'column', 'method', 'n', 'mean', 'std', 'values'])
    w.writeheader()
    w.writerows(rows_csv)
print('\nwrote supp_tables.csv')
