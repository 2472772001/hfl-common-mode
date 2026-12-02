"""
supp_plan.py -- the supplementary experiments (shared by supp.py and supp_read.py).
Extends grid_common's dataset/setting tables; tags follow the grid's naming, so every run is found by its settings.

  tier 1  ResNet-18 (the official MTGC repo's GroupNorm ResNet-18, 11.2M parameters) on CIFAR-100, 2 seeds:
          Top-K 10% and 1% uplinks (HFedAvg+EF, MTGC+EF, ours), 20% participation (6 methods),
          uncompressed synchronous references (HFedAvg, MTGC)
  tier 2  CNN sensitivity, cheap, 2 seeds: 10% participation (CIFAR-10/100); Dirichlet alpha 0.5 and 1.0 at
          20% participation (CIFAR-10)
  tier 3  CNN sensitivity under Top-K 10% (1 seed): alpha 0.5 / 1.0; E = 5 / 20; K = 10 / 40;
          plus the exact re-centring oracle for ResNet-18 (1 run)
"""
import grid_common as G

G.DS.update({'r18': ['--dataset', 'CIFAR100', '--model', 'Resnet18'],
             'c10a05': ['--rule_arg', '0.5'],
             'c10a10': ['--rule_arg', '1.0']})
G.DS_NAME.update({'r18': 'ResNet-18 (CIFAR-100)', 'c10a05': 'CIFAR-10, alpha 0.5', 'c10a10': 'CIFAR-10, alpha 1.0'})
for _n, _x in (('top10E5', ['--E', '5', '--eval_every', '10']), ('top10E20', ['--E', '20', '--eval_every', '10']),
               ('top10K10', ['--epoch', '1']), ('top10K40', ['--epoch', '4'])):
    G.CT_SET[_n] = G.CT_SET['top10'] + _x

COMP = ('hfedavg', 'mtgc', 'mtgc_x')
PP_R18 = ('hfedavg', 'mtgc', 'mtgc_u', 'mtgc_c', 'mtgc_x', 'mtgc_x_u')
PP_SENS = ('hfedavg', 'mtgc', 'mtgc_u', 'mtgc_x')
SENS_CT = ('top10E5', 'top10E20', 'top10K10', 'top10K40')
TIER_NAME = {1: 'ResNet-18 on CIFAR-100', 2: 'CNN sensitivity (participation, alpha)', 3: 'CNN sensitivity under Top-K 10%'}

# cost of a run relative to the probed time per global round of its kind (K = 10 / 40 halves / doubles the work)
REL = {'top10K10': 0.5, 'top10K40': 2.0}


def plan():
    """-> list of (tier, engine, tag, argv); within a tier the most informative runs come first."""
    P = []
    add = lambda tier, item: P.append((tier,) + item)
    for s in (0, 1):
        for m in COMP:
            add(1, G.ct('r18', 'top10', m, s))
        for m in PP_R18:
            add(1, G.pp('r18', 20, m, s))
        for m in COMP:
            add(1, G.ct('r18', 'top1', m, s))
        for m in ('hfedavg', 'mtgc'):
            add(1, G.ct('r18', 'sync', m, s))
    for s in (0, 1):
        for ds in ('c10', 'c100'):
            for m in PP_SENS:
                add(2, G.pp(ds, 10, m, s))
        for ds in ('c10a05', 'c10a10'):
            for m in PP_SENS:
                add(2, G.pp(ds, 20, m, s))
    for ds in ('c10a05', 'c10a10'):
        for m in COMP:
            add(3, G.ct(ds, 'top10', m, 0))
    for setting in SENS_CT:
        for m in COMP:
            add(3, G.ct('c10', setting, m, 0))
    add(3, G.ct('r18', 'top10', 'mtgc_rc', 0))
    return P


def kind(eng, tag):
    """cost class of a run: (engine, model family, participation) -> key of the probed time per global round"""
    big = '_r18_' in tag
    if eng == 'contact':
        return 'contact_r18' if big else 'contact_cnn'
    if big:
        return 'mobile_r18_pp20'
    return 'mobile_cnn_pp10' if tag.startswith('g_pp10_') else 'mobile_cnn_pp20'


def rel_cost(tag):
    for k, v in REL.items():
        if '_%s_' % k in tag:
            return v
    return 1.0


def is_big(tag):
    return '_r18_' in tag
