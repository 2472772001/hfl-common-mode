"""
selftest_k.py -- checks for --cell_weights uniform (tiny synthetic data, CPU ok, ~1 min).
Run from MTGC_Implementation/:   python selftest_k.py
  K1  with equal active counts per edge (--drop percell) both weightings give the same aggregation
  K2  independent participation: with uniform edge weights MTGC and the table form (mtgc_x) nearly coincide
      (they differ only through rounds in which an edge has nobody active); with client weights they do not
"""
import numpy as np
import torch

import mobile_hfl as M
from selftest import FakeData, quiet, init_vec
from utils_models import client_model

d = FakeData('mnist', n_client=12, num_cells=4, n=16, n_tst=100, shape=(1, 28, 28))
mf = lambda: client_model('mnist')
_, iv = init_vec(mf)


def final(meth, **kw):
    torch.manual_seed(0)
    tr = M.FastTrainer(d, mf, 16, 3, 1e-3, chunk=5)
    return quiet(M.train_mobile_batched, tr, iv, 12, 4, meth, 0.05, 6, 3, **kw)['final_params']


def rel(a, b):
    return np.abs(a - b).max() / np.abs(a - iv).max()


def k1():
    worst = max(rel(final(m, drop='percell', drop_rate=0.67), final(m, drop='percell', drop_rate=0.67, cell_weights='uniform'))
                for m in ('hfedavg', 'mtgc_x'))
    print('K1  equal counts: uniform vs client weights, relative param diff %.1e' % worst)
    assert worst < 1e-4, 'K1 failed'


def k2():
    kw = dict(drop='client', drop_rate=0.5)
    r_cl = rel(final('mtgc', **kw), final('mtgc_x', **kw))
    r_un = rel(final('mtgc', cell_weights='uniform', **kw), final('mtgc_x', cell_weights='uniform', **kw))
    print('K2  MTGC vs mtgc_x, independent participation: client weights %.1e, uniform edge weights %.1e' % (r_cl, r_un))
    assert r_un < 0.2 * r_cl, 'K2 failed'


if __name__ == '__main__':
    k1()
    k2()
    print('ALL K SELF-TESTS PASSED')
