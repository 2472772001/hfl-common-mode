"""
selftest.py -- quick checks for mobile_hfl.py on tiny synthetic data (no dataset download, CPU is fine).
Run from MTGC_Implementation/:   python selftest.py

  T1  with nobody moving, the 'mtgc' arm of train_mobile reproduces the repo's own train_MTGC
  T2  FastTrainer performs the same local update as the repo's train_MTGC_mdl
  T3  with nobody moving, 'portable' and 'adaptive' coincide with 'mtgc'
  T4  every method x timing x pattern x dropout combination runs and stays finite
"""
import os, io, hashlib, contextlib
import numpy as np
import torch

import mobile_hfl as M
from utils_models import client_model


class FakeData:
    def __init__(self, dataset, n_client, num_cells, n, n_tst, shape, n_cls=10, seed=0):
        r = np.random.default_rng(seed)
        self.dataset, self.n_client, self.num_cells, self.n_cls = dataset, n_client, num_cells, n_cls
        self.name = 'selftest_%s' % dataset
        proto = r.normal(size=(n_cls,) + shape).astype(np.float32)
        m = n_client // num_cells
        ys = []
        for i in range(n_client):                      # cell-level + client-level label skew
            pri = r.dirichlet(2.0 * r.dirichlet([0.3] * n_cls) + 1e-2) if i % m == 0 else pri
            ys.append(r.choice(n_cls, size=n, p=r.dirichlet(3.0 * pri + 1e-2)))
        self.clnt_y = np.stack(ys).reshape(n_client, n, 1).astype(np.int64)
        self.clnt_x = (proto[self.clnt_y[:, :, 0]] + r.normal(size=(n_client, n) + shape)).astype(np.float32)
        ty = r.integers(0, n_cls, size=n_tst)
        self.tst_y = ty.reshape(-1, 1).astype(np.int64)
        self.tst_x = (proto[ty] + r.normal(size=(n_tst,) + shape)).astype(np.float32)


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def init_vec(model_func, seed=0):
    torch.manual_seed(seed)
    m = model_func()
    return m, torch.nn.utils.parameters_to_vector(list(m.parameters())).detach().cpu().numpy()


def t1_loop_matches_repo():
    import utils_general as UG
    import utils_methods as UM
    os.makedirs('training_log', exist_ok=True)
    d = FakeData('CIFAR10', n_client=8, num_cells=4, n=40, n_tst=200, shape=(3, 32, 32))
    mf = lambda: client_model('cifar10')
    init_model, _ = init_vec(mf)
    # NOTE: the repo's train_MTGC ignores `init_model` and starts from a freshly initialised model
    # (its 2nd model_func() call). Reproduce that starting point so both loops begin identically.
    torch.manual_seed(123); mf(); second = mf()
    iv = torch.nn.utils.parameters_to_vector(list(second.parameters())).detach().cpu().numpy()
    orig = UG.train_MTGC_mdl

    def keyed(model, model_func, state, trn_x, trn_y, *rest):
        # seed the mini-batch order from the call's content, so the result does not depend on call order
        h = hashlib.md5(UG.get_mdl_params([model]).tobytes() + np.asarray(trn_y).tobytes()).hexdigest()
        s = int(h[:8], 16)
        torch.manual_seed(s); np.random.seed(s % (2 ** 31))
        return orig(model, model_func, state, trn_x, trn_y, *rest)

    UG.train_MTGC_mdl = keyed; UM.train_MTGC_mdl = keyed
    try:
        K, E, T, lr = 4, 3, 4, 0.05
        torch.manual_seed(123)
        ref = quiet(UM.train_MTGC, data_obj=d, learning_rate=lr, batch_size=10, n_minibatch=K, com_amount=T, E=E,
                    print_per=1, weight_decay=1e-3, model_func=mf, init_model=init_model, lr_decay_per_round=1)
        tr = M.OfficialTrainer(d, mf, 10, K, 1e-3)
        mine = quiet(M.train_mobile, tr, iv, 8, 4, 'mtgc', lr, T, E)
    finally:
        UG.train_MTGC_mdl = orig; UM.train_MTGC_mdl = orig
    dl = np.abs(np.array(mine['loss']) - ref[:, 0]).max()
    da = np.abs(np.array(mine['acc']) - ref[:, 1]).max()
    print('T1  repo train_MTGC vs train_mobile(mtgc):  max|loss diff| = %.2e   max|acc diff| = %.2e' % (dl, da))
    assert dl < 1e-4 and da < 1e-6, 'T1 failed'


def t2_fast_matches_repo_step():
    import utils_general as UG
    d = FakeData('mnist', n_client=2, num_cells=1, n=32, n_tst=50, shape=(1, 28, 28))
    mf = lambda: client_model('mnist')
    _, iv = init_vec(mf)
    corr = (np.random.default_rng(1).normal(size=iv.shape) * 0.05).astype(np.float32)
    K, B, lr, wd = 5, 32, 0.05, 1e-3          # one batch = the whole client set, so shuffling cannot matter
    a = M.FastTrainer(d, mf, B, K, wd).train(0, iv, corr, lr)
    b = M.OfficialTrainer(d, mf, B, K, wd).train(0, iv, corr, lr)
    diff, moved = np.abs(a - b).max(), np.abs(a - iv).max()
    print('T2  FastTrainer vs repo train_MTGC_mdl:     max|param diff| = %.2e  (params moved by up to %.2e)' % (diff, moved))
    assert diff < 1e-5 * max(1.0, moved / 1e-2), 'T2 failed'


def t3_static_equivalence():
    d = FakeData('CIFAR10', n_client=8, num_cells=4, n=40, n_tst=200, shape=(3, 32, 32))
    mf = lambda: client_model('cifar10')
    _, iv = init_vec(mf)
    res = {}
    for meth in ('mtgc', 'portable', 'adaptive'):
        torch.manual_seed(0); np.random.seed(0)
        tr = M.FastTrainer(d, mf, 10, 4, 1e-3)
        res[meth] = quiet(M.train_mobile, tr, iv, 8, 4, meth, 0.05, 2, 3)   # short run: float rounding is amplified by training
    scale = np.abs(res['mtgc']['final_params'] - iv).max()
    for meth in ('portable', 'adaptive'):
        diff = np.abs(res[meth]['final_params'] - res['mtgc']['final_params']).max()
        print('T3  static: %-8s vs mtgc:               max|param diff| = %.2e  (training moved params by %.2e)' % (meth, diff, scale))
        assert diff < 1e-4 * scale, 'T3 failed for ' + meth


def t4_smoke():
    d = FakeData('CIFAR10', n_client=12, num_cells=4, n=30, n_tst=100, shape=(3, 32, 32))
    mf = lambda: client_model('cifar10')
    _, iv = init_vec(mf)
    cases = [dict(timing='global', pattern='swap', move_rate=0.5), dict(timing='global', pattern='commute', move_rate=0.34),
             dict(timing='edge', pattern='swap', move_rate=0.2), dict(timing='edge', pattern='commute', move_rate=0.34),
             dict(drop='cell', drop_rate=0.5), dict(drop='client', drop_rate=0.5),
             dict(timing='edge', pattern='swap', move_rate=0.2, drop='client', drop_rate=0.3)]
    n = 0
    for c in cases:
        for meth in M.METHODS:
            torch.manual_seed(0); np.random.seed(0)
            tr = M.FastTrainer(d, mf, 10, 3, 1e-3)
            h = quiet(M.train_mobile, tr, iv, 12, 4, meth, 0.05, 3, 3, **c)
            assert len(h['acc']) == 3 and np.all(np.isfinite(h['loss'])), (c, meth)
            n += 1
    print('T4  %d method x mobility x dropout combinations ran and stayed finite' % n)


if __name__ == '__main__':
    t2_fast_matches_repo_step()
    t3_static_equivalence()
    t4_smoke()
    t1_loop_matches_repo()
    print('ALL SELF-TESTS PASSED')
