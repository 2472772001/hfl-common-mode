"""
selftest_lean.py -- checks for the memory-lean paths used by the ResNet-18 runs (synthetic data, about 3-6 min).
Run from MTGC_Implementation/:   python selftest_lean.py
  L1  contact_hfl on the CPU: lean (one edge at a time, Z on the device or in CPU memory) = default path, bit for bit
  L2  mobile_hfl on the CPU: lean (active clients only, one edge at a time) = default batched engine, bit for bit
  D1  the lean paths on the training device (the GPU if there is one), with pinned CPU memory for Z. GPU sums are
      not bit-reproducible (atomic adds, kernel choice), and the small CNN of L1/L2 is chaotic on these tiny data:
      a 1e-7 change of the start point grows to ~10% within a few rounds. So D1 uses a smooth linear model, on which
      such last-bit differences stay ~1e-7, and requires agreement to 1e-4 relative; a logic error gives order 1
  L3  the official ResNet-18 (GroupNorm) works with the batched per-client gradients: vmap = plain autograd.
      TF32 is switched off for this comparison only (with TF32 the two differ by its ~1e-3 rounding)
"""
import io, sys, contextlib, traceback
import numpy as np
import torch

import mobile_hfl as M
import contact_hfl as CH
from extra_models import make_model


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


@contextlib.contextmanager
def cpu_only():
    """FastTrainer trains on the GPU whenever torch.cuda.is_available(); hide the GPU for the exact checks"""
    orig = torch.cuda.is_available
    torch.cuda.is_available = lambda: False
    try:
        yield
    finally:
        torch.cuda.is_available = orig


N, C = 12, 4                       # 3 clients per edge
d = FakeData('CIFAR10', n_client=N, num_cells=C, n=16, n_tst=64, shape=(3, 32, 32))   # CIFAR -> augmentation on
mf = lambda: make_model('cnn_gn')
torch.manual_seed(0)
iv = torch.nn.utils.parameters_to_vector(list(mf().parameters())).detach().cpu().numpy()
GPU = torch.cuda.is_available()
DEV = 'cuda (%s)' % torch.cuda.get_device_name(0) if GPU else 'cpu'


def rel(a, b):
    return float(np.abs(a - b).max() / (np.abs(a - iv).max() + 1e-12))


def contact(meth, chunk, lean, z_cpu=False, **kw):
    torch.manual_seed(0)
    tr = M.FastTrainer(d, mf, 8, 3, 1e-3, chunk=chunk)
    return quiet(CH.train_contact, tr, iv, N, C, meth, 0.05, 8, 2, lean=lean, z_cpu=z_cpu, **kw)


def mobile(fn, meth, chunk, **kw):
    torch.manual_seed(0)
    tr = M.FastTrainer(d, mf, 8, 3, 1e-3, chunk=chunk)
    return quiet(fn, tr, iv, N, C, meth, 0.05, 3, 2, **kw)


CONTACT_CASES = [('hfedavg', dict(topk=0.1, ef=True)), ('mtgc', dict(topk=0.1, ef=True)), ('mtgc_x', dict(topk=0.1)),
                 ('mtgc_recv', dict(topk=0.1, ef=True)), ('mtgc_rc', {}), ('mtgc', dict(contact='stagger')),
                 ('mtgc_x', dict(contact='hetero', periods=(1, 2, 4))), ('mtgc', {})]
MOBILE_CASES = [(drop, rate, cw) for drop, rate in (('client', 0.5), ('percell', 0.67), ('cell', 0.5), ('none', 0.0))
                for cw in ('clients', 'uniform')]


def l1():
    worst = 0.0
    with cpu_only():
        for meth, kw in CONTACT_CASES:
            for chunk in (3, 1):
                ref = contact(meth, chunk, False, **kw)
                for zc in ((False, True) if meth != 'hfedavg' else (False,)):
                    out = contact(meth, chunk, True, z_cpu=zc, **kw)
                    r = rel(ref['final_params'], out['final_params'])
                    a = max(abs(x - y) for x, y in zip(ref['acc'], out['acc']))
                    worst = max(worst, r)
                    assert r < 1e-5 and a < 1e-6, ('L1 failed', meth, kw, chunk, zc, r, a)
    print('L1  contact_hfl lean = default on the CPU (8 settings, chunk 3 and 1, Z in place / in CPU memory): '
          'max relative param diff %.1e' % worst, flush=True)


def l2():
    worst = 0.0
    with cpu_only():
        for meth in M.LEAN_METHODS:
            for drop, rate, cw in MOBILE_CASES:
                kw = dict(drop=drop, drop_rate=rate, mob_seed=1, cell_weights=cw)
                ref = mobile(M.train_mobile_batched, meth, 1, **kw)
                out = mobile(M.train_mobile_lean, meth, 1, **kw)
                r = rel(ref['final_params'], out['final_params'])
                a = max(abs(x - y) for x, y in zip(ref['acc'], out['acc']))
                worst = max(worst, r)
                assert r < 1e-5 and a < 1e-6, ('L2 failed', meth, kw, r, a)
    print('L2  mobile_hfl lean = default batched engine on the CPU (%d methods x 4 participation modes x 2 weightings): '
          'max relative param diff %.1e' % (len(M.LEAN_METHODS), worst), flush=True)


def d1():
    lin = lambda: torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 32 * 32, 10))
    torch.manual_seed(0)
    ivl = torch.nn.utils.parameters_to_vector(list(lin().parameters())).detach().cpu().numpy()
    rl = lambda a, b: float(np.abs(a - b).max() / (np.abs(a - ivl).max() + 1e-12))

    def ct(meth, lean, z_cpu=False, **kw):
        torch.manual_seed(0)
        tr = M.FastTrainer(d, lin, 8, 3, 1e-3, chunk=3)
        out = quiet(CH.train_contact, tr, ivl, N, C, meth, 0.05, 8, 2, lean=lean, z_cpu=z_cpu, **kw)['final_params']
        assert np.isfinite(out).all(), ('D1 failed: not finite', meth, lean, z_cpu, kw)
        return out

    def mb(fn, meth, **kw):
        torch.manual_seed(0)
        tr = M.FastTrainer(d, lin, 8, 3, 1e-3, chunk=1)
        out = quiet(fn, tr, ivl, N, C, meth, 0.05, 3, 2, **kw)['final_params']
        assert np.isfinite(out).all(), ('D1 failed: not finite', fn.__name__, meth, kw)
        return out

    worst = worst_z = 0.0
    # (a) lean vs default without Top-K (Top-K is discontinuous: a last-bit difference may swap two coordinates)
    for meth, kw in (('hfedavg', {}), ('mtgc', {}), ('mtgc_x', {}), ('mtgc', dict(contact='stagger'))):
        ref = ct(meth, False, **kw)
        for zc in ((False, True) if meth != 'hfedavg' else (False,)):
            r = rl(ref, ct(meth, True, z_cpu=zc, **kw))
            worst = max(worst, r)
            assert r < 1e-4, ('D1 failed (contact, lean vs default)', meth, kw, zc, r)
    for meth in ('hfedavg', 'mtgc', 'mtgc_x'):
        for kw in (dict(drop='client', drop_rate=0.5, mob_seed=1),
                   dict(drop='percell', drop_rate=0.67, mob_seed=1, cell_weights='uniform')):
            r = rl(mb(M.train_mobile_batched, meth, **kw), mb(M.train_mobile_lean, meth, **kw))
            worst = max(worst, r)
            assert r < 1e-4, ('D1 failed (mobile, lean vs default)', meth, kw, r)
    # (b) Z in pinned CPU memory vs on the device, with Top-K + EF: the same arithmetic, only Z's storage differs
    for meth, kw in (('mtgc', dict(topk=0.1, ef=True)), ('mtgc_x', dict(topk=0.1))):
        r = rl(ct(meth, True, z_cpu=False, **kw), ct(meth, True, z_cpu=True, **kw))
        worst_z = max(worst_z, r)
        assert r < 1e-4, ('D1 failed (Z in CPU memory vs on the device)', meth, kw, r)
    spread = rl(ct('mtgc', False), ct('mtgc', False))           # for information: run-to-run spread on this device
    print('D1  on %s, smooth linear model: lean vs default max relative diff %.1e; Z in CPU memory vs on the device '
          '%.1e; run-to-run spread of the default path %.1e' % (DEV, worst, worst_z, spread), flush=True)


def l3():
    from torch.func import functional_call, vmap, grad
    import torch.nn.functional as F
    dev = torch.device('cuda' if GPU else 'cpu')
    old = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(0)
        net = make_model('Resnet18').to(dev)                 # the repo's GroupNorm ResNet-18 (100 classes)
        assert len(list(net.named_buffers())) == 0, 'ResNet-18 has buffers -> batched engine unusable'
        names = [n for n, _ in net.named_parameters()]
        shapes = [tuple(p.shape) for p in net.parameters()]
        sizes = [p.numel() for p in net.parameters()]
        vg = vmap(grad(lambda p, x, y: F.cross_entropy(functional_call(net, p, (x,)), y)))
        k, B = 3, 8
        P = torch.nn.utils.parameters_to_vector(list(net.parameters())).detach().repeat(k, 1)
        P[1] += 0.01 * torch.randn(P.shape[1], device=dev)
        x = torch.randn(k, B, 3, 32, 32, device=dev)
        y = torch.randint(0, 100, (k, B), device=dev)
        g = vg({nm: v.reshape((k,) + s) for nm, v, s in zip(names, P.split(sizes, dim=1), shapes)}, x, y)
        net2 = make_model('Resnet18').to(dev)
        torch.nn.utils.vector_to_parameters(P[1].clone(), net2.parameters())
        ga = torch.cat([q.reshape(-1) for q in torch.autograd.grad(F.cross_entropy(net2(x[1]), y[1]),
                                                                   list(net2.parameters()))])
        gv = torch.cat([g[nm][1].reshape(-1) for nm in names])
        err = float((gv - ga).norm() / ga.norm())
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = old
    print('L3  ResNet-18 (%d parameters) on %s: batched vs plain gradient, relative error %.1e'
          % (sum(sizes), DEV, err), flush=True)
    assert err < 1e-3, ('L3 failed', err)


if __name__ == '__main__':
    print('torch %s | device %s' % (torch.__version__, DEV), flush=True)
    for test in (l1, l2, d1, l3):
        try:
            test()
        except Exception:
            traceback.print_exc()
            print('SELF-TEST %s FAILED (see the lines above)' % test.__name__.upper())
            sys.exit(1)
    print('ALL LEAN SELF-TESTS PASSED')
