"""
grid_common.py -- shared by grid.py (runner) and grid_read.py (tables).
Finds results by their SETTINGS, not their file names: every results*/ folder is scanned, each run's recorded
configuration is completed with the current defaults (older versions recorded fewer keys) and normalised, so a
run made by an earlier probe counts as long as it used exactly the same settings.
"""
import os, json, glob

HET = '5,5,5,10,10,25,25,25,25,25'
DS = {'c10': [], 'c100': ['--dataset', 'CIFAR100', '--model', 'cnn100'], 'gn': ['--dataset', 'CIFAR10', '--model', 'cnn_gn']}
DS_NAME = {'c10': 'CIFAR-10', 'c100': 'CIFAR-100', 'gn': 'GN-CNN (CIFAR-10)'}
MODEL_OF = {'CIFAR10': 'cifar10', 'CIFAR100': 'cifar100'}
IGNORE = {'tag', 'out_dir', 'overwrite', 'chunk', 'data_on_gpu', 'prepare_only', 'lean', 'z_cpu'}
CT_SET = {'sync': ['--contact', 'sync'],
          'sync25': ['--contact', 'sync', '--E', '25', '--eval_every', '10'],
          'stagger': ['--contact', 'stagger'],
          'hetero': ['--contact', 'hetero', '--periods', HET],
          'random': ['--contact', 'random']}
for _r, _s in (('top1', '0.01'), ('top5', '0.05'), ('top10', '0.1'), ('top25', '0.25'), ('top50', '0.5')):
    CT_SET[_r] = ['--contact', 'sync', '--topk', _s, '--ef']
_parsers = {}


def parser(engine):
    if engine not in _parsers:
        if engine == 'mobile':
            import mobile_hfl as M
            _parsers[engine] = M.get_args
        else:
            import contact_hfl as CH
            _parsers[engine] = CH.get_args
    return _parsers[engine]


def defaults(engine):
    return vars(parser(engine)(['--tag', 'x']))


def norm(engine, cfg):
    """complete a recorded/planned config with current defaults and make equivalent settings compare equal"""
    c = dict(defaults(engine))
    had_mob = 'mob_seed' in cfg
    c.update({k: v for k, v in cfg.items() if k in c})
    c['model'] = c.get('model') or MODEL_OF.get(c['dataset'], c['dataset'])
    if engine == 'mobile':
        # versions before probe I had no --mob_seed and always used participation trace 0
        c['mob_seed'] = (c['mob_seed'] if c['mob_seed'] is not None else c['seed']) if had_mob else 0
        if c['drop'] == 'none' and c.get('move_rate', 0) == 0:
            c['drop_rate'], c['mob_seed'], c['cell_weights'] = 0.0, 0, 'clients'
    else:
        if c['eval_every'] is None:
            c['eval_every'] = c['E']
        if c['contact'] != 'hetero':
            c['periods'] = None
        if c['topk'] >= 1.0 or c['method'] == 'mtgc_x':      # error feedback is unused in these cases
            c['ef'] = False
    for k in IGNORE:
        c.pop(k, None)
    return c


def same(a, b):
    if a.keys() != b.keys():
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, float) or isinstance(y, float):
            try:
                if abs(float(x) - float(y)) > 1e-9:
                    return False
            except (TypeError, ValueError):
                return False
        elif x != y:
            return False
    return True


def load_index(root='.'):
    """all finished runs: list of (engine, normalised config, path, json)"""
    idx = []
    dirs = sorted(glob.glob(os.path.join(root, 'results*')))
    dirs.sort(key=lambda d: 0 if d.endswith('results_grid') else 1)       # prefer grid runs on duplicates
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, '*.json'))):
            try:
                j = json.load(open(f))
            except Exception:
                continue
            cfg = j.get('config')
            if not isinstance(cfg, dict) or 'acc' not in j:
                continue
            eng = 'contact' if 'contact' in cfg else 'mobile'
            try:
                idx.append((eng, norm(eng, cfg), f, j))
            except Exception:
                continue
    return idx


def find(idx, engine, cfg):
    for eng, c, f, j in idx:
        if eng == engine and same(c, cfg):
            return f, j
    return None


# ------------------------------------------------------------------ the experiment plan
def pp(ds, rate, meth, seed):
    """partial participation (mobile engine): rate 20 or 50 (% of clients per round)"""
    dr = {20: '0.8', 50: '0.5', 10: '0.9'}[rate]
    m, drop, extra = meth, 'client', []
    if meth == 'mtgc_u':
        m, extra = 'mtgc', ['--cell_weights', 'uniform']
    elif meth == 'mtgc_x_u':
        m, extra = 'mtgc_x', ['--cell_weights', 'uniform']
    elif meth == 'mtgc_c':
        m, drop = 'mtgc', 'percell'
    elif meth == 'hfedavg_c':
        m, drop = 'hfedavg', 'percell'
    argv = ['--method', m, '--drop', drop, '--drop_rate', dr, '--seed', str(seed), '--mob_seed', str(seed)] + extra + DS[ds]
    return ('mobile', 'g_pp%d_%s_%s_s%d' % (rate, ds, meth, seed), argv)


def ct(ds, setting, meth, seed):
    argv = ['--method', meth] + CT_SET[setting] + ['--seed', str(seed)] + DS[ds]
    return ('contact', 'g_%s_%s_%s_s%d' % (setting, ds, meth, seed), argv)


S3 = (0, 1, 2)
PP_MAIN = ('hfedavg', 'mtgc', 'mtgc_u', 'mtgc_c', 'scaffold', 'mtgc_x')
PP_50 = ('hfedavg', 'mtgc', 'mtgc_u', 'scaffold', 'mtgc_x')
COMP = ('hfedavg', 'mtgc', 'mtgc_x')
ASYNC = ('hfedavg', 'mtgc', 'mtgc_rc', 'mtgc_x')


def plan():
    """(tier, engine, tag, argv).  Tier 1 = main tables (3 seeds); tier 2 = generality (GN-CNN 3 seeds; 50%
    participation and Top-K 1% with 2 seeds); tier 3 = ablations (3 seeds) and asynchrony / sweep (2 seeds or 1)."""
    P = []
    add = lambda tier, item: P.append((tier,) + item)
    for ds in ('c10', 'c100'):
        for s in S3:
            for m in PP_MAIN:
                add(1, pp(ds, 20, m, s))
            for m in COMP:
                add(1, ct(ds, 'top10', m, s))
            for m in ('hfedavg', 'mtgc'):
                add(1, ct(ds, 'sync', m, s))
    for s in S3:
        for m in PP_MAIN:
            add(2, pp('gn', 20, m, s))
        for m in COMP:
            add(2, ct('gn', 'top10', m, s))
        for m in ('hfedavg', 'mtgc'):
            add(2, ct('gn', 'sync', m, s))
    for s in (0, 1):
        for ds in ('c10', 'c100'):
            for m in PP_50:
                add(2, pp(ds, 50, m, s))
        for ds in ('c10', 'c100', 'gn'):
            for m in COMP:
                add(2, ct(ds, 'top1', m, s))
    for s in S3:
        for ds in ('c10', 'c100'):
            for m in ('mtgc_rc', 'mtgc_x_u'):
                add(3, pp(ds, 20, m, s))
    for s in (0, 1):
        for ds in ('c10', 'c100'):
            for setting in ('stagger', 'hetero'):
                for m in ASYNC:
                    add(3, ct(ds, setting, m, s))
            for m in ('hfedavg', 'mtgc'):
                add(3, ct(ds, 'sync25', m, s))
        for m in ASYNC:
            add(3, ct('gn', 'stagger', m, s))
            add(3, ct('c10', 'random', m, s))
    for setting in ('top5', 'top25'):
        for m in COMP:
            add(3, ct('c10', setting, m, 0))
    return P
