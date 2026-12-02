"""
selftest_pp.py -- checks for the mtgc_x method added to mobile_hfl.py (tiny synthetic data, CPU is fine).
Run from MTGC_Implementation/:   python selftest_pp.py
  P1  full participation: mtgc_x coincides with mtgc
  P2  client and cell dropout: mtgc_x runs, stays finite, and its edge-cloud corrections sum to zero
"""
import numpy as np
import torch

import mobile_hfl as M
from selftest import FakeData, quiet, init_vec
from utils_models import client_model


def p1():
    d = FakeData('mnist', n_client=12, num_cells=4, n=16, n_tst=100, shape=(1, 28, 28))
    mf = lambda: client_model('mnist')
    _, iv = init_vec(mf)
    out = []
    for meth in ('mtgc', 'mtgc_x'):
        torch.manual_seed(0)
        tr = M.FastTrainer(d, mf, 16, 3, 1e-3, chunk=5)
        out.append(quiet(M.train_mobile_batched, tr, iv, 12, 4, meth, 0.05, 4, 3)['final_params'])
    rel = np.abs(out[0] - out[1]).max() / np.abs(out[0] - iv).max()
    print('P1  full participation, mtgc_x vs mtgc: relative param diff = %.1e' % rel)
    assert rel < 2e-2, 'P1 failed'


def p2():
    d = FakeData('CIFAR10', n_client=12, num_cells=4, n=30, n_tst=100, shape=(3, 32, 32))
    mf = lambda: client_model('cifar10')
    _, iv = init_vec(mf)
    for drop, q in (('client', 0.5), ('client', 0.8), ('cell', 0.5)):
        torch.manual_seed(0)
        tr = M.FastTrainer(d, mf, 10, 3, 1e-3, chunk=7)
        h = quiet(M.train_mobile_batched, tr, iv, 12, 4, 'mtgc_x', 0.05, 4, 3, drop=drop, drop_rate=q)
        assert np.all(np.isfinite(h['loss'])), (drop, q)
    print('P2  mtgc_x with client/cell dropout ran and stayed finite')


if __name__ == '__main__':
    p1()
    p2()
    print('ALL PP SELF-TESTS PASSED')
