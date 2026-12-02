"""
grid_read.py -- the paper's tables from every finished run (grid and earlier probes), mean ± std over seeds.
Run:  python grid_read.py            (prints markdown tables, writes grid_tables.csv)
Accuracy = mean of the last 10 evaluations, in %.  "†" = the run diverged (final loss not finite).
A cell shows "(n)" when fewer seeds than planned are finished; "—" when none is.
"""
import csv
import numpy as np
import grid_common as G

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
    if len(a) < 50:
        return None
    div = not np.isfinite(j['loss'][-1])
    return float(np.nanmean(a[-10:])) if np.isfinite(a[-10:]).any() else 0.0, div


def cell(items, table, setting, ds, meth):
    vals, div = [], False
    for it in items:
        r = acc_of(it)
        if r is not None:
            vals.append(r[0]); div |= r[1]
    rows_csv.append(dict(table=table, setting=setting, dataset=ds, method=meth, n=len(vals),
                         mean=round(float(np.mean(vals)), 2) if vals else '', std=round(float(np.std(vals, ddof=1)), 2) if len(vals) > 1 else '',
                         values=' '.join('%.2f' % v for v in vals)))
    if not vals:
        return '—'
    s = '%.1f' % np.mean(vals) + (' ± %.1f' % np.std(vals, ddof=1) if len(vals) > 1 else '')
    if len(vals) < len(items):
        s += ' (%d)' % len(vals)
    return s + (' †' if div else '')


def table(title, cols, rows, note=None):
    print('\n### ' + title)
    print('| Method | ' + ' | '.join(c[0] for c in cols) + ' |')
    print('|---|' + '---|' * len(cols))
    for label, fn in rows:
        print('| %s | %s |' % (label, ' | '.join(fn(c) for c in cols)))
    if note:
        print(note)


S3 = G.S3
pp_lab = [('HFedAvg', 'hfedavg'), ('MTGC', 'mtgc'), ('MTGC, uniform weights', 'mtgc_u'), ('MTGC, coordinated sampling', 'mtgc_c'),
          ('SCAFFOLD (single level)', 'scaffold'), ('Ours (table)', 'mtgc_x')]
abl_lab = [('(ablation) Ours, uniform weights', 'mtgc_x_u'), ('(ablation) count-weighted re-centring every edge round', 'mtgc_rc')]
for rate, dss, sd in ((20, ('c10', 'c100', 'gn'), G.S3), (50, ('c10', 'c100'), (0, 1))):
    cols = [(G.DS_NAME[d], d) for d in dss]
    labs = pp_lab if rate == 20 else [l for l in pp_lab if l[1] != 'mtgc_c']
    if rate == 20:
        labs = labs + abl_lab
    rows = [(lab, (lambda c, m=m, sd=sd: cell([G.pp(c[1], rate, m, s) for s in sd], 'pp%d' % rate, 'pp%d' % rate, c[1], m)))
            for lab, m in labs]
    table('Partial participation %d%% (independent sampling, count weights; %d seeds; a seed also changes the participation trace)' % (rate, len(sd)), cols, rows)

for setting, name, sd in (('top10', 'Top-K 10%', G.S3), ('top1', 'Top-K 1%', (0, 1))):
    cols = [(G.DS_NAME[d], d) for d in ('c10', 'c100', 'gn')]
    rows = [('HFedAvg + EF', lambda c, sd=sd: cell([G.ct(c[1], setting, 'hfedavg', s) for s in sd], 'comp', setting, c[1], 'hfedavg')),
            ('MTGC + EF', lambda c, sd=sd: cell([G.ct(c[1], setting, 'mtgc', s) for s in sd], 'comp', setting, c[1], 'mtgc')),
            ('Ours (shared table, differential compression)', lambda c, sd=sd: cell([G.ct(c[1], setting, 'mtgc_x', s) for s in sd], 'comp', setting, c[1], 'mtgc_x')),
            ('(reference) HFedAvg, uncompressed', lambda c: cell([G.ct(c[1], 'sync', 'hfedavg', s) for s in S3], 'comp', 'sync', c[1], 'hfedavg')),
            ('(reference) MTGC, uncompressed', lambda c: cell([G.ct(c[1], 'sync', 'mtgc', s) for s in S3], 'comp', 'sync', c[1], 'mtgc'))]
    if setting == 'top10':
        rows.append(('(analysis) re-centring with the exact edge corrections, not implementable', lambda c: cell([G.ct(c[1], 'top10', 'mtgc_rc', 0)], 'comp', 'top10', c[1], 'oracle')))
    table('Compressed uplinks, %s, synchronous contacts' % name, cols, rows)

cols = [(r, r) for r in ('top1', 'top5', 'top10', 'top25', 'sync')]
rows = [(lab, (lambda c, m=m: cell([G.ct('c10', c[1], m, 0)], 'sweep', c[1], 'c10', m))) for lab, m in
        (('HFedAvg (+EF)', 'hfedavg'), ('MTGC (+EF)', 'mtgc'), ('Ours', 'mtgc_x'))]
table('Compression-ratio sweep (CIFAR-10, seed 0; columns are Top-K ratios, sync = uncompressed)', cols, rows)

cols = [('CIFAR-10 staggered', ('c10', 'stagger')), ('CIFAR-10 heterogeneous', ('c10', 'hetero')),
        ('CIFAR-100 staggered', ('c100', 'stagger')), ('CIFAR-100 heterogeneous', ('c100', 'hetero')),
        ('GN-CNN staggered', ('gn', 'stagger')), ('CIFAR-10 random', ('c10', 'random'))]
seeds = lambda c: (0, 1)
rows = [(lab, (lambda c, m=m: cell([G.ct(c[1][0], c[1][1], m, s) for s in seeds(c)], 'async', c[1][1], c[1][0], m)))
        for lab, m in (('HFedAvg', 'hfedavg'), ('MTGC', 'mtgc'), ('Ours (cloud re-centring)', 'mtgc_rc'), ('Ours (table)', 'mtgc_x'))]
rows.append(('(reference) MTGC, synchronous every 25 edge rounds', lambda c: cell([G.ct(c[1][0], 'sync25', 'mtgc', s) for s in (0, 1)], 'async', 'sync25', c[1][0], 'mtgc')
             if c[1] in (('c10', 'hetero'), ('c100', 'hetero')) else ''))
rows.append(('(reference) HFedAvg, synchronous every 25 edge rounds', lambda c: cell([G.ct(c[1][0], 'sync25', 'hfedavg', s) for s in (0, 1)], 'async', 'sync25', c[1][0], 'hfedavg')
             if c[1] in (('c10', 'hetero'), ('c100', 'hetero')) else ''))
table('Asynchronous edge-cloud contacts (robustness; uncompressed; as many uploads as synchronous rounds every 10 edge rounds; 2 seeds)', cols, rows,
      note='Note: with heterogeneous periods, MTGC synchronized every 25 edge rounds (the slowest link) is not worse than asynchronous training; the paper claims no system gain from asynchrony.')

with open('grid_tables.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['table', 'setting', 'dataset', 'method', 'n', 'mean', 'std', 'values'])
    w.writeheader()
    for r in rows_csv:
        w.writerow(r)
print('\n(%d finished runs found; cells written to grid_tables.csv)' % len(idx))
