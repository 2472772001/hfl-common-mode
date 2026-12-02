"""
selftest_k2.py -- checks for contact_hfl.py --method mtgc_rc (tiny synthetic data, CPU ok, ~1 min).
Run from MTGC_Implementation/:   python selftest_k2.py
  R1  synchronous contacts, nothing compressed: MTGC's corrections already sum to zero, so mtgc_rc = mtgc = mtgc_x
  R2  staggered contacts: re-centring moves MTGC most of the way to the table form (mtgc_x)
"""
import numpy as np
import torch

import mobile_hfl as M
import contact_hfl as CH
from selftest import FakeData, quiet, init_vec
from utils_models import client_model

d = FakeData('mnist', n_client=12, num_cells=4, n=16, n_tst=100, shape=(1, 28, 28))
mf = lambda: client_model('mnist')
_, iv = init_vec(mf)


def final(meth, contact):
    torch.manual_seed(0)
    tr = M.FastTrainer(d, mf, 16, 3, 1e-3, chunk=5)
    return quiet(CH.train_contact, tr, iv, 12, 4, meth, 0.05, 24, 4, contact=contact)['final_params']


def rel(a, b):
    return np.abs(a - b).max() / np.abs(a - iv).max()


def r1():
    f = {m: final(m, 'sync') for m in ('mtgc', 'mtgc_rc', 'mtgc_x')}
    w = max(rel(f['mtgc_rc'], f['mtgc']), rel(f['mtgc_rc'], f['mtgc_x']))
    print('R1  sync: mtgc_rc vs mtgc / mtgc_x, relative param diff %.1e' % w)
    assert w < 1e-4, 'R1 failed'


def r2():
    f = {m: final(m, 'stagger') for m in ('mtgc', 'mtgc_rc', 'mtgc_x')}
    a, b = rel(f['mtgc'], f['mtgc_x']), rel(f['mtgc_rc'], f['mtgc_x'])
    print('R2  stagger: distance to mtgc_x  -- mtgc %.1e, mtgc_rc %.1e' % (a, b))
    assert b < 0.5 * a, 'R2 failed'


if __name__ == '__main__':
    r1()
    r2()
    print('ALL K2 SELF-TESTS PASSED')
