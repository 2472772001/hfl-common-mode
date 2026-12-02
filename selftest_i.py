"""
selftest_i.py -- checks for the coordinated participation mode (--drop percell). Tiny synthetic data, CPU ok, ~1 min.
Run from MTGC_Implementation/:   python selftest_i.py
  I1  percell_mask: every edge has exactly k active members (all of them when it has fewer than k)
  I2  with coordinated participation the aggregation weights are uniform, so MTGC and the table form (mtgc_x)
      must coincide; with independent participation they must not (shows the check is sensitive)
  I3  both engines run with --drop percell and stay finite
"""
import numpy as np
import torch

import mobile_hfl as M
from selftest import FakeData, quiet, init_vec
from utils_models import client_model


def i1():
    rng = np.random.default_rng(0)
    assign = np.repeat(np.arange(10), 10)
    for k in (1, 2, 5, 10, 12):
        act = M.percell_mask(rng, assign, 10, k)
        cnt = np.bincount(assign[act], minlength=10)
        assert np.all(cnt == min(k, 10)), (k, cnt)
    print('I1  percell_mask gives exactly k active members per edge (k = 1, 2, 5, 10, 12)')


def i2():
    d = FakeData('mnist', n_client=12, num_cells=4, n=16, n_tst=100, shape=(1, 28, 28))
    mf = lambda: client_model('mnist')
    _, iv = init_vec(mf)
    rel = {}
    for drop in ('percell', 'client'):
        out = []
        for meth in ('mtgc', 'mtgc_x'):
            torch.manual_seed(0)
            tr = M.FastTrainer(d, mf, 16, 3, 1e-3, chunk=5)
            out.append(quiet(M.train_mobile_batched, tr, iv, 12, 4, meth, 0.05, 6, 3, drop=drop, drop_rate=0.67)['final_params'])
        rel[drop] = np.abs(out[0] - out[1]).max() / np.abs(out[0] - iv).max()
    print('I2  MTGC vs mtgc_x, relative param diff: coordinated %.1e (must be tiny), independent %.1e (must not)'
          % (rel['percell'], rel['client']))
    assert rel['percell'] < 2e-2 and rel['client'] > 10 * rel['percell'], 'I2 failed'


def i3():
    d = FakeData('mnist', n_client=12, num_cells=4, n=16, n_tst=100, shape=(1, 28, 28))
    mf = lambda: client_model('mnist')
    _, iv = init_vec(mf)
    for meth in ('hfedavg', 'mtgc'):
        tr = M.FastTrainer(d, mf, 16, 3, 1e-3, chunk=5)
        for eng in (M.train_mobile, M.train_mobile_batched):
            h = quiet(eng, tr, iv, 12, 4, meth, 0.05, 3, 3, drop='percell', drop_rate=0.67)
            assert np.all(np.isfinite(h['loss'])), (meth, eng.__name__)
    print('I3  --drop percell runs in both engines and stays finite')


if __name__ == '__main__':
    i1()
    i2()
    i3()
    print('ALL I SELF-TESTS PASSED')
