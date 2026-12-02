"""
mobile_hfl.py  --  Hierarchical FL under client handover (re-association) and churn.

Drop this file into MTGC_Implementation/ (https://github.com/wenzhifang/MTGC).
It reuses the repo's DatasetObject and client_model, but does NOT import utils_general.py,
because that file hard-codes CUDA_VISIBLE_DEVICES="1" (on a single-GPU machine this silently
falls back to CPU).

Methods (all share one training loop; they differ only in the correction added to local gradients)
  hfedavg   hierarchical FedAvg, no correction
  mtgc      MTGC exactly as released: Z (client-group) reset every global round and accumulated
            in-round, Y (group-global) stored per cell
  mtgc_zr   mtgc, but a client that changes cell has its Z reset to 0
  mtgc_rc   mtgc, with the corrections re-centred to zero mean over the clients active in that edge round
  mtgc_y    mtgc with the group-global term only (Z not applied)   -- diagnostic
  mtgc_z    mtgc with the client-group term only (Y not applied)   -- diagnostic
  scaffold  SCAFFOLD-style single-timescale correction  Gbar - G_i, fixed within a global round
  portable  every client carries two references (g_last: last edge round, G: last global round);
            each edge recomputes Z and Y from the references of its CURRENT members
  adaptive  Y = a * (cell-held estimate) + b * (member-recomputed estimate); (a, b) are re-fitted
            after every global round against the correction that was actually realised

Mobility
  --timing  global : association may change only at global-round boundaries
            edge   : association may change before every edge round
  --pattern swap   : round(rate*N/2) random pairs of clients in different cells swap (cells mix)
            commute: a fixed fraction `rate` of every cell toggles home <-> next cell (no mixing)
Churn
  --drop cell|client --drop_rate q : each cell / client is absent for a whole global round w.p. q
"""
import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn.functional as F

METHODS = ['hfedavg', 'mtgc', 'mtgc_zr', 'mtgc_rc', 'mtgc_y', 'mtgc_z', 'scaffold', 'portable', 'adaptive']
MTGC_FAMILY = ('mtgc', 'mtgc_zr', 'mtgc_rc', 'mtgc_y', 'mtgc_z')
# mtgc_x (batched engine only): MTGC's client-edge term Z unchanged, but the edge-cloud term is computed from an
# explicit table instead of being inferred from the model difference: after each global round every cell with
# active members stores g_j = -(Xe_j - x)/(K*lr*E) - Y_j (its uncorrected average gradient), and every cell
# gets Y_j = mean_k g_k - g_j. Identical to mtgc with full participation (see selftest_pp.py).
# mtgc_xx (batched engine only): explicit tables at BOTH levels. Each edge keeps, for every member client, that
# client's latest uncorrected gradient (updated whenever the client trains); every edge round a client uses
# z_i = (mean of its edge's stored entries) - (its own entry), so absent clients still count through their last
# entry. After each global round every edge sends the mean of its entries to the cloud, which sets
# y_j = (mean over edges) - (edge j's mean). Nothing is reset between rounds. Not identical to MTGC even with full
# participation (MTGC resets z each round and averages over the round); compare it, do not assume it.
EXTRA_METHODS = ['mtgc_x', 'mtgc_xx']
F32 = np.float32


# --------------------------------------------------------------------------------------
# Local training back-ends
# --------------------------------------------------------------------------------------
class FastTrainer:
    """Same local update rule as the repo's train_MTGC_mdl (CE loss + <params, corr>, grad clipping at
    max_norm, SGD with weight decay, shuffled mini-batches, CIFAR flip/crop augmentation), but batched
    on the GPU without a per-sample DataLoader, and with one reusable model object."""

    def __init__(self, data_obj, model_func, batch_size, n_minibatch, weight_decay, max_norm=10.0,
                 data_on_gpu='auto', chunk=50):
        self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model_func().to(self.dev)
        self.params = list(self.model.parameters())
        self.sizes = [p.numel() for p in self.params]
        self.n_par = int(sum(self.sizes))
        self.buf0 = {k: v.detach().clone() for k, v in self.model.named_buffers()}
        self.B, self.K, self.wd, self.max_norm = int(batch_size), int(n_minibatch), float(weight_decay), float(max_norm)
        self.is_cifar = data_obj.dataset in ('CIFAR10', 'CIFAR100')
        nbytes = sum(np.asarray(x).nbytes for x in data_obj.clnt_x)
        on_gpu = (data_on_gpu == 'yes') or (data_on_gpu == 'auto' and self.dev.type == 'cuda' and nbytes < 3e9)
        ddev = self.dev if on_gpu else torch.device('cpu')
        self.X = [torch.as_tensor(np.asarray(x, dtype=np.float32)).to(ddev) for x in data_obj.clnt_x]
        self.Y = [torch.as_tensor(np.asarray(y).reshape(-1).astype(np.int64)).to(ddev) for y in data_obj.clnt_y]
        self.tx = torch.as_tensor(np.asarray(data_obj.tst_x, dtype=np.float32))
        self.ty = torch.as_tensor(np.asarray(data_obj.tst_y).reshape(-1).astype(np.int64))
        # ---- batched mode: train many clients in one go with per-client weights (torch.func.vmap)
        self.chunk = int(chunk)
        self.names = [n for n, _ in self.model.named_parameters()]
        self.shapes = [tuple(p.shape) for p in self.params]
        same_size = len({int(x.shape[0]) for x in self.X}) == 1
        self.batched_ok = same_size and len(self.buf0) == 0
        if self.batched_ok:
            from torch.func import functional_call, vmap, grad
            self.Xs = torch.stack(self.X); self.Ys = torch.stack(self.Y)
            self.X = list(self.Xs); self.Y = list(self.Ys)          # views, no second copy
            model = self.model

            def loss_fn(params, x, y):
                return F.cross_entropy(functional_call(model, params, (x,)), y)
            self._vgrad = vmap(grad(loss_fn))

    def _load(self, vec):
        v = torch.from_numpy(np.ascontiguousarray(vec, dtype=np.float32)).to(self.dev)
        with torch.no_grad():
            # copy into the existing tensors (vector_to_parameters would alias the caller's numpy array on CPU)
            for p, c in zip(self.params, v.split(self.sizes)):
                p.copy_(c.view_as(p))
            for k, b in self.model.named_buffers():
                b.copy_(self.buf0[k])

    def _dump(self):
        with torch.no_grad():
            return torch.nn.utils.parameters_to_vector(self.params).detach().cpu().numpy().astype(F32)

    def _augment(self, xb):
        # horizontal flip w.p. 0.5; w.p. 0.5 a random 32x32 crop of the zero-padded (pad=4) image
        n, c, h, w = xb.shape
        d = xb.device
        flip = torch.rand(n, device=d) > 0.5
        xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
        pad = 4
        crop = torch.rand(n, device=d) > 0.5
        d1 = torch.where(crop, torch.randint(0, 2 * pad + 1, (n,), device=d), torch.full((n,), pad, device=d))
        d2 = torch.where(crop, torch.randint(0, 2 * pad + 1, (n,), device=d), torch.full((n,), pad, device=d))
        xp = F.pad(xb, (pad, pad, pad, pad))
        ih = (d1[:, None] + torch.arange(h, device=d))[:, None, :, None]
        iw = (d2[:, None] + torch.arange(w, device=d))[:, None, None, :]
        return xp[torch.arange(n, device=d)[:, None, None, None], torch.arange(c, device=d)[None, :, None, None], ih, iw]

    def train(self, clnt, start_vec, corr_vec, lr):
        self._load(start_vec)
        self.model.train()
        corr = None
        if corr_vec is not None:
            cv = torch.from_numpy(np.ascontiguousarray(corr_vec, dtype=np.float32)).to(self.dev)
            corr = [c.view_as(p) for c, p in zip(cv.split(self.sizes), self.params)]
        X, Y = self.X[clnt], self.Y[clnt]
        n, step = X.shape[0], 0
        while step < self.K:
            perm = torch.randperm(n, device=X.device)
            for s in range(0, n, self.B):
                if step >= self.K:
                    break
                idx = perm[s:s + self.B]
                xb, yb = X[idx].to(self.dev), Y[idx].to(self.dev)
                if self.is_cifar:
                    xb = self._augment(xb)
                loss = F.cross_entropy(self.model(xb), yb)
                grads = torch.autograd.grad(loss, self.params)
                with torch.no_grad():
                    if corr is not None:
                        grads = [g + c for g, c in zip(grads, corr)]
                    tot = torch.sqrt(sum((g * g).sum() for g in grads))
                    coef = torch.clamp(self.max_norm / (tot + 1e-6), max=1.0)
                    for p, g in zip(self.params, grads):
                        p.add_(g * coef + self.wd * p, alpha=-lr)
                step += 1
        return self._dump()

    def train_many(self, clients, start, corr, lr):
        """Same local update as train(), for many clients at once.
        clients: 1-D int array; start, corr: (n, n_par) tensors on self.dev (corr may be None)"""
        dev = self.dev
        out = torch.empty_like(start)
        cl_all = torch.as_tensor(np.asarray(clients), dtype=torch.long)
        self.model.train()
        for s in range(0, len(cl_all), self.chunk):
            cl = cl_all[s:s + self.chunk].to(self.Xs.device)
            m = len(cl)
            Pf = start[s:s + self.chunk].clone()
            cr = None if corr is None else corr[s:s + self.chunk]
            Xc, Yc = self.Xs[cl], self.Ys[cl]                       # (m, n_data, ...)
            nd = Xc.shape[1]
            ar = torch.arange(m, device=Xc.device)[:, None]
            step = 0
            while step < self.K:
                perm = torch.rand(m, nd, device=Xc.device).argsort(1)   # an independent shuffle per client
                for b in range(0, nd, self.B):
                    if step >= self.K:
                        break
                    idx = perm[:, b:b + self.B]
                    xb, yb = Xc[ar, idx].to(dev), Yc[ar, idx].to(dev)   # (m, B, ...)
                    if self.is_cifar:
                        sh = xb.shape
                        xb = self._augment(xb.reshape((-1,) + sh[2:])).reshape(sh)
                    params = {nm: v.reshape((m,) + shp) for nm, v, shp in zip(self.names, Pf.split(self.sizes, dim=1), self.shapes)}
                    g = self._vgrad(params, xb, yb)
                    with torch.no_grad():
                        gf = torch.cat([g[nm].reshape(m, -1) for nm in self.names], dim=1)
                        if cr is not None:
                            gf = gf + cr
                        coef = torch.clamp(self.max_norm / (gf.norm(dim=1, keepdim=True) + 1e-6), max=1.0)
                        Pf = Pf - lr * (gf * coef + self.wd * Pf)
                    step += 1
            out[s:s + self.chunk] = Pf
        return out

    def evaluate(self, vec):
        if torch.is_tensor(vec):
            vec = vec.detach().cpu().numpy()
        self._load(vec)
        self.model.eval()
        loss, correct, n = 0.0, 0, self.tx.shape[0]
        with torch.no_grad():
            for s in range(0, n, 1000):
                xb, yb = self.tx[s:s + 1000].to(self.dev), self.ty[s:s + 1000].to(self.dev)
                out = self.model(xb)
                loss += F.cross_entropy(out, yb, reduction='sum').item()
                correct += (out.argmax(1) == yb).sum().item()
        return loss / n, correct / n


class OfficialTrainer:
    """Calls the repo's own train_MTGC_mdl / get_acc_loss. Slow; meant for cross-checking only.
    Importing utils_general pins CUDA_VISIBLE_DEVICES=1 (see header)."""

    def __init__(self, data_obj, model_func, batch_size, n_minibatch, weight_decay):
        import utils_general as UG
        self.UG, self.d, self.mf = UG, data_obj, model_func
        self.B, self.K, self.wd = batch_size, n_minibatch, weight_decay
        self.n_par = UG.get_mdl_params([model_func()]).shape[1]

    def train(self, clnt, start_vec, corr_vec, lr):
        UG = self.UG
        m = UG.set_client_from_params(self.mf().to(UG.device), np.asarray(start_vec, dtype=F32))
        for p in m.parameters():
            p.requires_grad = True
        corr = np.zeros(self.n_par, F32) if corr_vec is None else np.asarray(corr_vec, dtype=F32)
        st = torch.tensor(corr, dtype=torch.float32, device=UG.device)
        m = UG.train_MTGC_mdl(m, self.mf, st, self.d.clnt_x[clnt], self.d.clnt_y[clnt], lr, self.B, self.K, 1,
                              self.wd, self.d.dataset)
        return UG.get_mdl_params([m], self.n_par)[0]

    def evaluate(self, vec):
        UG = self.UG
        m = UG.set_client_from_params(self.mf().to(UG.device), np.asarray(vec, dtype=F32))
        return UG.get_acc_loss(self.d.tst_x, self.d.tst_y, m, self.d.dataset)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def cell_mean(V, assign, C, mask):
    """Row-mean of V over the masked members of every cell -> (C, n_par) array and member counts."""
    out = np.zeros((C, V.shape[1]), F32)
    cnt = np.zeros(C)
    for j in range(C):
        idx = np.nonzero((assign == j) & mask)[0]
        cnt[j] = len(idx)
        if len(idx):
            out[j] = V[idx].mean(0)
    return out, cnt


def percell_mask(rng, assign, C, k):
    """Coordinated participation: every edge samples exactly k of its current members (all of them if fewer)."""
    act = np.zeros(len(assign), bool)
    for j in range(C):
        mem = np.nonzero(assign == j)[0]
        if len(mem):
            act[rng.choice(mem, min(k, len(mem)), replace=False)] = True
    return act


def move(rng, assign, home, C, pattern, rate, commuters, toggle):
    if rate <= 0:
        return assign.copy()
    a = assign.copy()
    if pattern == 'swap':
        for _ in range(int(round(rate * len(a) / 2))):
            i, j = rng.integers(0, len(a), 2)
            if a[i] != a[j]:
                a[i], a[j] = a[j], a[i]
    elif pattern == 'commute':
        a = home.copy()
        if toggle:
            a[commuters] = (home[commuters] + 1) % C
    else:
        raise ValueError(pattern)
    return a


# --------------------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------------------
def train_mobile(trainer, init_vec, n_clnt, num_cells, method, lr, com_amount, E, lr_decay=1.0,
                 timing='global', pattern='swap', move_rate=0.0, drop='none', drop_rate=0.0,
                 mob_seed=0, log=print):
    assert method in METHODS, method
    N, C, K = n_clnt, num_cells, trainer.K
    m = N // C
    assert m * C == N, 'n_client must be a multiple of num_cells'
    npar = trainer.n_par
    mrng = np.random.default_rng(10007 + mob_seed)     # mobility trace: identical for every method
    drng = np.random.default_rng(20011 + mob_seed)     # dropout trace
    home = np.repeat(np.arange(C), m)                  # the repo's contiguous blocks
    assign = home.copy()
    commuters = np.concatenate([np.arange(j * m, j * m + int(round(move_rate * m))) for j in range(C)]).astype(int)
    toggle = False

    x = np.asarray(init_vec, dtype=F32).copy()
    P = np.tile(x, (N, 1))                                              # latest client models
    is_mtgc = method in MTGC_FAMILY
    use_ref = method in ('scaffold', 'portable', 'adaptive')
    Z = np.zeros((N, npar), F32) if is_mtgc else None                   # MTGC client-group state
    Yc = np.zeros((C, npar), F32) if is_mtgc else None                  # MTGC group-global state (per cell)
    if use_ref:
        G = np.zeros((N, npar), F32)        # client reference from its last completed global round
        g_last = np.zeros((N, npar), F32)   # client reference from its last edge round
        Gacc = np.zeros((N, npar), F32)
    has_G = np.zeros(N, bool)
    Yreal = np.zeros((C, npar), F32) if method == 'adaptive' else None  # cell-held estimate (adaptive)
    ca, cb = 0.5, 0.5
    hist = dict(acc=[], loss=[], coef=[], time=[], moved=[])
    t0 = time.time()

    for t in range(com_amount):
        lr_t = lr * (lr_decay ** t)
        act_cell = np.ones(C, bool)
        act = np.ones(N, bool)
        if drop == 'cell' and drop_rate > 0:
            act_cell = drng.random(C) >= drop_rate
            if not act_cell.any():
                act_cell[drng.integers(C)] = True
        if drop == 'percell':
            act = percell_mask(drng, assign, C, max(1, int(round((1 - drop_rate) * (N // C)))))
        if drop == 'client' and drop_rate > 0:
            act = drng.random(N) >= drop_rate
            if not act.any():
                act[drng.integers(N)] = True

        Xe = np.tile(x, (C, 1))
        fresh = np.zeros(N, bool)
        gcnt = np.zeros(N)
        if is_mtgc:
            Z[:] = 0
        if use_ref:
            Gacc[:] = 0
        if method == 'adaptive':
            Yr_acc = np.zeros((C, npar), F32)
            Pm_acc = np.zeros((C, npar), F32)
        n_moved = 0

        for e in range(E):
            if timing == 'edge' or (e == 0 and t > 0):
                toggle = not toggle
                new = move(mrng, assign, home, C, pattern, move_rate, commuters, toggle)
                moved = new != assign
                n_moved += int(moved.sum())
                if method == 'mtgc_zr':
                    Z[moved] = 0
                assign = new
            on = act & act_cell[assign]
            on_idx = np.nonzero(on)[0]

            # ---- cell-level pieces of the correction
            if method == 'scaffold':
                Gbar = G[has_G].mean(0) if has_G.any() else None
            elif method in ('portable', 'adaptive'):
                ok = has_G & on
                Gbar = G[has_G].mean(0) if has_G.any() else np.zeros(npar, F32)
                cmG, cG = cell_mean(G, assign, C, ok)
                Ymem = np.where((cG > 0)[:, None], Gbar - cmG, 0.0).astype(F32)   # recomputed from current members
                okf = fresh & on
                cmg, cg = cell_mean(g_last, assign, C, okf)
                if method == 'adaptive':
                    Pm_acc += Ymem
                    Ycell = (ca * Yreal + cb * Ymem).astype(F32)
                else:
                    Ycell = Ymem

            if method == 'mtgc_rc':
                rc = (Z[on_idx] + Yc[assign[on_idx]]).mean(0)

            # ---- local training of every active client (edge-major order)
            for i in on_idx:
                j = assign[i]
                if method == 'hfedavg':
                    corr = None
                elif method == 'mtgc_rc':
                    corr = Z[i] + Yc[j] - rc
                elif method == 'mtgc_y':
                    corr = Yc[j].copy()
                elif method == 'mtgc_z':
                    corr = Z[i].copy()
                elif is_mtgc:
                    corr = Z[i] + Yc[j]
                elif method == 'scaffold':
                    corr = (Gbar - G[i]) if (Gbar is not None and has_G[i]) else None
                else:
                    corr = Ycell[j].copy()
                    if okf[i] and cg[j] > 0:
                        corr += cmg[j] - g_last[i]
                P[i] = trainer.train(int(i), Xe[j], corr, lr_t)
                if use_ref:
                    raw = (Xe[j] - P[i]) / (K * lr_t)          # average un-corrected gradient of this edge round
                    if corr is not None:
                        raw -= corr
                    g_last[i] = raw
                    Gacc[i] += raw
                gcnt[i] += 1
            fresh |= on

            # ---- edge aggregation over active members
            em, ec = cell_mean(P, assign, C, on)
            upd = ec > 0
            Xe[upd] = em[upd]
            if is_mtgc:
                Z[on_idx] += (1 / K / lr_t) * (P[on_idx] - Xe[assign[on_idx]])      # same expression as the repo
            if method == 'adaptive' and len(on_idx):
                cr, cc = cell_mean(g_last, assign, C, on)
                Yr_acc += np.where((cc > 0)[:, None], g_last[on_idx].mean(0) - cr, 0.0).astype(F32)

        # ---- global aggregation (mean over the clients active in the last edge round)
        x_new = P[on_idx].mean(0) if len(on_idx) < N else P.mean(0)
        if is_mtgc:
            for j in np.nonzero(ec > 0)[0]:
                Yc[j] += (1 / K / lr_t / E) * (Xe[j] - x_new)                       # same expression as the repo
        if use_ref:
            part = gcnt > 0
            G[part] = Gacc[part] / gcnt[part, None]
            has_G |= part
        if method == 'adaptive':
            Ynew, Pm, Pc = Yr_acc / E, Pm_acc / E, Yreal
            if t > 0:   # which predictor explained the realised correction better?
                A = np.array([[np.vdot(Pc, Pc), np.vdot(Pc, Pm)], [np.vdot(Pc, Pm), np.vdot(Pm, Pm)]], dtype=np.float64)
                rhs = np.array([np.vdot(Pc, Ynew), np.vdot(Pm, Ynew)], dtype=np.float64)
                sol = np.linalg.solve(A + (1e-6 * np.trace(A) + 1e-12) * np.eye(2), rhs)
                sol = np.clip(sol, 0.0, 1.0)
                if sol.sum() > 1.0:
                    sol = sol / sol.sum()
                ca, cb = 0.5 * ca + 0.5 * float(sol[0]), 0.5 * cb + 0.5 * float(sol[1])
            Yreal = Ynew.astype(F32)
        x = x_new.astype(F32)

        loss, acc = trainer.evaluate(x)
        hist['acc'].append(float(acc)); hist['loss'].append(float(loss))
        hist['coef'].append([round(ca, 4), round(cb, 4)]); hist['time'].append(round(time.time() - t0, 1))
        hist['moved'].append(n_moved)
        extra = '  coef(cell,member)=(%.2f,%.2f)' % (ca, cb) if method == 'adaptive' else ''
        log('[%s] round %3d/%d  acc %.4f  loss %.4f  moved %3d  %6.0fs%s'
            % (method, t + 1, com_amount, acc, loss, n_moved, time.time() - t0, extra))
        if not np.isfinite(loss):
            log('loss is not finite -> stopping this run')
            break
    hist['final_params'] = x
    return hist


def train_mobile_batched(trainer, init_vec, n_clnt, num_cells, method, lr, com_amount, E, lr_decay=1.0,
                         timing='global', pattern='swap', move_rate=0.0, drop='none', drop_rate=0.0,
                         mob_seed=0, log=print, cell_weights='clients'):
    """Same algorithm, mobility trace and bookkeeping as train_mobile(), but every state lives on the
    training device and all active clients are trained together through trainer.train_many()."""
    assert method in METHODS + EXTRA_METHODS, method
    assert cell_weights in ('clients', 'uniform'), cell_weights
    explicit = method == 'mtgc_x'
    if explicit:
        method = 'mtgc'                      # same client-edge machinery; only the edge-cloud update differs
    T = torch
    dev = trainer.dev
    N, C, K = n_clnt, num_cells, trainer.K
    m = N // C
    assert m * C == N, 'n_client must be a multiple of num_cells'
    npar = trainer.n_par
    mrng = np.random.default_rng(10007 + mob_seed)
    drng = np.random.default_rng(20011 + mob_seed)
    home = np.repeat(np.arange(C), m)
    assign = home.copy()
    commuters = np.concatenate([np.arange(j * m, j * m + int(round(move_rate * m))) for j in range(C)]).astype(int)
    toggle = False
    tt = lambda a: T.as_tensor(np.asarray(a), device=dev)
    zeros = lambda *sh: T.zeros(*sh, dtype=T.float32, device=dev)

    def cmean(V, mask):                      # per-cell mean of V over the masked members
        idx = np.nonzero(mask)[0]
        cnt = np.bincount(assign[idx], minlength=C).astype(np.float64)
        out = zeros(C, npar)
        if len(idx):
            out.index_add_(0, tt(assign[idx]), V[tt(idx)])
            out /= tt(np.maximum(cnt, 1.0)).to(T.float32)[:, None]
        return out, cnt

    x = T.as_tensor(np.asarray(init_vec, dtype=F32), device=dev).clone()
    P = x.repeat(N, 1)
    is_mtgc = method in MTGC_FAMILY
    use_ref = method in ('scaffold', 'portable', 'adaptive')
    if is_mtgc:
        Z, Yc = zeros(N, npar), zeros(C, npar)
    if explicit:
        Gx, hasx = zeros(C, npar), np.zeros(C, bool)
    two_level = method == 'mtgc_xx'
    if two_level:
        Gt, hasc = zeros(N, npar), np.zeros(N, bool)                 # client tables, kept at the edges
        Gcell, hascell, Yc = zeros(C, npar), np.zeros(C, bool), zeros(C, npar)
    if use_ref:
        G, g_last, Gacc = zeros(N, npar), zeros(N, npar), zeros(N, npar)
    has_G = np.zeros(N, bool)
    Yreal = zeros(C, npar) if method == 'adaptive' else None
    ca, cb = 0.5, 0.5
    hist = dict(acc=[], loss=[], coef=[], time=[], moved=[])
    t0 = time.time()

    with T.no_grad():
        for t in range(com_amount):
            lr_t = lr * (lr_decay ** t)
            act_cell = np.ones(C, bool)
            act = np.ones(N, bool)
            if drop == 'cell' and drop_rate > 0:
                act_cell = drng.random(C) >= drop_rate
                if not act_cell.any():
                    act_cell[drng.integers(C)] = True
            if drop == 'percell':
                act = percell_mask(drng, assign, C, max(1, int(round((1 - drop_rate) * (N // C)))))
            if drop == 'client' and drop_rate > 0:
                act = drng.random(N) >= drop_rate
                if not act.any():
                    act[drng.integers(N)] = True

            Xe = x.repeat(C, 1)
            fresh = np.zeros(N, bool)
            gcnt = np.zeros(N)
            if is_mtgc:
                Z.zero_()
            if use_ref:
                Gacc.zero_()
            if method == 'adaptive':
                Yr_acc, Pm_acc = zeros(C, npar), zeros(C, npar)
            n_moved = 0

            for e in range(E):
                if timing == 'edge' or (e == 0 and t > 0):
                    toggle = not toggle
                    new = move(mrng, assign, home, C, pattern, move_rate, commuters, toggle)
                    moved = new != assign
                    n_moved += int(moved.sum())
                    if method == 'mtgc_zr' and moved.any():
                        Z[tt(np.nonzero(moved)[0])] = 0
                    assign = new
                on = act & act_cell[assign]
                on_idx = np.nonzero(on)[0]
                oi, aj = tt(on_idx), tt(assign[on_idx])

                # ---- correction for every active client
                if method == 'hfedavg':
                    corr = None
                elif two_level:
                    cm_, _ = cmean(Gt, hasc)
                    corr = (cm_[aj] - Gt[oi]) * tt(hasc[on_idx]).to(T.float32)[:, None] + Yc[aj]
                elif method == 'mtgc_rc':
                    corr = Z[oi] + Yc[aj]
                    corr = corr - corr.mean(0)
                elif method == 'mtgc_y':
                    corr = Yc[aj]
                elif method == 'mtgc_z':
                    corr = Z[oi]
                elif is_mtgc:
                    corr = Z[oi] + Yc[aj]
                elif method == 'scaffold':
                    if has_G.any():
                        Gbar = G[tt(np.nonzero(has_G)[0])].mean(0)
                        corr = (Gbar - G[oi]) * tt(has_G[on_idx]).to(T.float32)[:, None]
                    else:
                        corr = None
                else:
                    ok = has_G & on
                    Gbar = G[tt(np.nonzero(has_G)[0])].mean(0) if has_G.any() else zeros(npar)
                    cmG, cG = cmean(G, ok)
                    Ymem = (Gbar - cmG) * tt(cG > 0).to(T.float32)[:, None]        # recomputed from current members
                    okf = fresh & on
                    cmg, cg = cmean(g_last, okf)
                    if method == 'adaptive':
                        Pm_acc += Ymem
                        Ycell = ca * Yreal + cb * Ymem
                    else:
                        Ycell = Ymem
                    zmask = tt(okf[on_idx] & (cg[assign[on_idx]] > 0)).to(T.float32)[:, None]
                    corr = Ycell[aj] + (cmg[aj] - g_last[oi]) * zmask

                # ---- local training of all active clients at once
                start = Xe[aj]
                end = trainer.train_many(on_idx, start, corr, lr_t)
                P[oi] = end
                if two_level:
                    Gt[oi] = (start - end) / (K * lr_t) - corr
                    hasc[on_idx] = True
                if use_ref:
                    raw = (start - end) / (K * lr_t)
                    if corr is not None:
                        raw -= corr
                    g_last[oi] = raw
                    Gacc[oi] += raw
                gcnt[on_idx] += 1
                fresh |= on

                # ---- edge aggregation over active members
                em, ec = cmean(P, on)
                upd = tt(np.nonzero(ec > 0)[0])
                Xe[upd] = em[upd]
                if is_mtgc:
                    Z[oi] += (1 / K / lr_t) * (P[oi] - Xe[aj])
                if method == 'adaptive' and len(on_idx):
                    cr, cc = cmean(g_last, on)
                    Yr_acc += (g_last[oi].mean(0) - cr) * tt(cc > 0).to(T.float32)[:, None]

            # ---- global aggregation: each active client counts once ('clients', as in every earlier run), or
            # every edge with an active client counts once ('uniform', the aggregation written in the MTGC paper)
            x_new = P[oi].mean(0) if cell_weights == 'clients' else Xe[upd].mean(0)
            if explicit:
                Gx[upd] = -(Xe[upd] - x) / (K * lr_t * E) - Yc[upd]
                hasx[upd.cpu().numpy()] = True
                hx = tt(np.nonzero(hasx)[0])
                Yc[hx] = Gx[hx].mean(0) - Gx[hx]
            elif is_mtgc:
                Yc[upd] += (1 / K / lr_t / E) * (Xe[upd] - x_new)
            if two_level:
                cm_, cc_ = cmean(Gt, hasc)
                okc = tt(np.nonzero(cc_ > 0)[0])
                Gcell[okc] = cm_[okc]
                hascell |= cc_ > 0
                hc = tt(np.nonzero(hascell)[0])
                Yc[hc] = Gcell[hc].mean(0) - Gcell[hc]
            if use_ref:
                part = tt(np.nonzero(gcnt > 0)[0])
                G[part] = Gacc[part] / tt(gcnt[gcnt > 0]).to(T.float32)[:, None]
                has_G |= gcnt > 0
            if method == 'adaptive':
                Ynew, Pm, Pc = Yr_acc / E, Pm_acc / E, Yreal
                if t > 0:
                    dot = lambda a, b: float((a.double() * b.double()).sum())
                    A = np.array([[dot(Pc, Pc), dot(Pc, Pm)], [dot(Pc, Pm), dot(Pm, Pm)]], dtype=np.float64)
                    rhs = np.array([dot(Pc, Ynew), dot(Pm, Ynew)], dtype=np.float64)
                    sol = np.linalg.solve(A + (1e-6 * np.trace(A) + 1e-12) * np.eye(2), rhs)
                    sol = np.clip(sol, 0.0, 1.0)
                    if sol.sum() > 1.0:
                        sol = sol / sol.sum()
                    ca, cb = 0.5 * ca + 0.5 * float(sol[0]), 0.5 * cb + 0.5 * float(sol[1])
                Yreal = Ynew
            x = x_new

            loss, acc = trainer.evaluate(x)
            hist['acc'].append(float(acc)); hist['loss'].append(float(loss))
            hist['coef'].append([round(ca, 4), round(cb, 4)]); hist['time'].append(round(time.time() - t0, 1))
            hist['moved'].append(n_moved)
            extra = '  coef(cell,member)=(%.2f,%.2f)' % (ca, cb) if method == 'adaptive' else ''
            log('[%s] round %3d/%d  acc %.4f  loss %.4f  moved %3d  %6.0fs%s'
                % (method, t + 1, com_amount, acc, loss, n_moved, time.time() - t0, extra))
            if not np.isfinite(loss):
                log('loss is not finite -> stopping this run')
                break
    hist['final_params'] = x.detach().cpu().numpy()
    return hist


LEAN_METHODS = ('hfedavg', 'mtgc', 'mtgc_x', 'mtgc_y', 'mtgc_z')


def train_mobile_lean(trainer, init_vec, n_clnt, num_cells, method, lr, com_amount, E, lr_decay=1.0,
                      timing='global', pattern='swap', move_rate=0.0, drop='none', drop_rate=0.0,
                      mob_seed=0, log=print, cell_weights='clients'):
    """Memory-lean train_mobile_batched() for large models (no mobility; methods in LEAN_METHODS).
    Without mobility the active set is fixed within a global round, so the client-edge corrections Z and the
    client models P are kept for the active clients only, and the clients are trained one edge at a time
    (no n_active x n_par copies of start models and corrections). Same participation draws and the same
    arithmetic as train_mobile_batched(); with --chunk 1 also the same random draws (selftest_lean.py)."""
    assert method in LEAN_METHODS, method
    assert move_rate == 0.0, 'the lean path needs --move_rate 0'
    assert cell_weights in ('clients', 'uniform'), cell_weights
    explicit = method == 'mtgc_x'
    if explicit:
        method = 'mtgc'
    T = torch
    dev = trainer.dev
    N, C, K = n_clnt, num_cells, trainer.K
    m = N // C
    assert m * C == N, 'n_client must be a multiple of num_cells'
    npar = trainer.n_par
    mrng = np.random.default_rng(10007 + mob_seed)
    drng = np.random.default_rng(20011 + mob_seed)
    home = np.repeat(np.arange(C), m)
    assign = home.copy()
    commuters = np.zeros(0, int)
    toggle = False
    tt = lambda a: T.as_tensor(np.asarray(a), device=dev)
    zeros = lambda *sh: T.zeros(*sh, dtype=T.float32, device=dev)

    x = T.as_tensor(np.asarray(init_vec, dtype=F32), device=dev).clone()
    is_mtgc = method in MTGC_FAMILY
    if is_mtgc:
        Yc = zeros(C, npar)
    if explicit:
        Gx, hasx = zeros(C, npar), np.zeros(C, bool)
    hist = dict(acc=[], loss=[], coef=[], time=[], moved=[])
    t0 = time.time()

    with T.no_grad():
        for t in range(com_amount):
            lr_t = lr * (lr_decay ** t)
            act_cell = np.ones(C, bool)
            act = np.ones(N, bool)
            if drop == 'cell' and drop_rate > 0:
                act_cell = drng.random(C) >= drop_rate
                if not act_cell.any():
                    act_cell[drng.integers(C)] = True
            if drop == 'percell':
                act = percell_mask(drng, assign, C, max(1, int(round((1 - drop_rate) * (N // C)))))
            if drop == 'client' and drop_rate > 0:
                act = drng.random(N) >= drop_rate
                if not act.any():
                    act[drng.integers(N)] = True

            Xe = x.repeat(C, 1)
            n_moved = 0
            on_idx = None
            for e in range(E):
                if timing == 'edge' or (e == 0 and t > 0):
                    toggle = not toggle
                    new = move(mrng, assign, home, C, pattern, move_rate, commuters, toggle)
                    assert (new == assign).all()
                    assign = new
                on = act & act_cell[assign]
                if on_idx is None:                          # fixed for the whole global round
                    on_idx = np.nonzero(on)[0]
                    na = len(on_idx)
                    ajn = assign[on_idx]
                    aj = tt(ajn)
                    cnt = np.bincount(ajn, minlength=C).astype(np.float64)
                    rows = [np.nonzero(ajn == j)[0] for j in range(C)]   # contiguous blocks (home order)
                    Za = zeros(na, npar) if is_mtgc else None
                    Pa = zeros(na, npar)
                else:
                    assert (np.nonzero(on)[0] == on_idx).all()

                # ---- local training, one edge at a time
                for j in range(C):
                    if not len(rows[j]):
                        continue
                    r0, r1 = int(rows[j][0]), int(rows[j][-1]) + 1
                    nj = r1 - r0
                    if method == 'hfedavg':
                        cj = None
                    elif method == 'mtgc_y':
                        cj = Yc[j].expand(nj, npar)
                    elif method == 'mtgc_z':
                        cj = Za[r0:r1]
                    else:
                        cj = Za[r0:r1] + Yc[j]
                    Pa[r0:r1] = trainer.train_many(on_idx[r0:r1], Xe[j].expand(nj, npar), cj, lr_t)
                    del cj

                # ---- edge aggregation over active members (same reduction as cmean() in the batched engine)
                em = zeros(C, npar)
                if na:
                    em.index_add_(0, aj, Pa)
                    em /= tt(np.maximum(cnt, 1.0)).to(T.float32)[:, None]
                upd = tt(np.nonzero(cnt > 0)[0])
                Xe[upd] = em[upd]
                del em
                if is_mtgc:
                    for j in range(C):
                        if len(rows[j]):
                            r0, r1 = int(rows[j][0]), int(rows[j][-1]) + 1
                            Za[r0:r1] += (1 / K / lr_t) * (Pa[r0:r1] - Xe[j])

            x_new = Pa.mean(0) if cell_weights == 'clients' else Xe[upd].mean(0)
            if explicit:
                Gx[upd] = -(Xe[upd] - x) / (K * lr_t * E) - Yc[upd]
                hasx[upd.cpu().numpy()] = True
                hx = tt(np.nonzero(hasx)[0])
                Yc[hx] = Gx[hx].mean(0) - Gx[hx]
            elif is_mtgc:
                Yc[upd] += (1 / K / lr_t / E) * (Xe[upd] - x_new)
            x = x_new
            del Pa, Za

            loss, acc = trainer.evaluate(x)
            hist['acc'].append(float(acc)); hist['loss'].append(float(loss))
            hist['coef'].append([0.5, 0.5]); hist['time'].append(round(time.time() - t0, 1))
            hist['moved'].append(n_moved)
            log('[%s|lean] round %3d/%d  acc %.4f  loss %.4f  active %3d  %6.0fs'
                % ('mtgc_x' if explicit else method, t + 1, com_amount, acc, loss, na, time.time() - t0))
            if not np.isfinite(loss):
                log('loss is not finite -> stopping this run')
                break
    hist['final_params'] = x.detach().cpu().numpy()
    return hist


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------
MODEL_OF = {'CIFAR10': 'cifar10', 'CIFAR100': 'cifar100', 'mnist': 'mnist', 'fashion_mnist': 'fashion_mnist',
            'emnist': 'emnist', 'TinyImageNet': 'TinyImageNet'}


def make_tag(a):
    mob = 'static' if a.move_rate <= 0 else '%s-%s%g' % (a.timing, a.pattern, a.move_rate)
    drp = '' if a.drop == 'none' or a.drop_rate <= 0 else '_drop-%s%g' % (a.drop, a.drop_rate)
    return '%s_%s_%s%s_s%d' % (a.dataset, a.method, mob, drp, a.seed)


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--method', default='adaptive', choices=METHODS + EXTRA_METHODS)
    p.add_argument('--dataset', default='CIFAR10')
    p.add_argument('--model', default=None)
    p.add_argument('--num_cells', type=int, default=10)
    p.add_argument('--num_client_per', type=int, default=10)
    p.add_argument('--E', type=int, default=10, help='edge rounds per global round')
    p.add_argument('--com_amount', type=int, default=50, help='global rounds')
    p.add_argument('--epoch', type=int, default=2, help='local epochs per edge round')
    p.add_argument('--rule', default='noniid')
    p.add_argument('--rule_arg', type=float, default=0.1)
    p.add_argument('--lr', type=float, default=0.1)
    p.add_argument('--lr_decay', type=float, default=1.0)
    p.add_argument('--batch_size', type=int, default=50)
    p.add_argument('--weight_decay', type=float, default=1e-3)
    p.add_argument('--timing', default='global', choices=['global', 'edge'])
    p.add_argument('--pattern', default='swap', choices=['swap', 'commute'])
    p.add_argument('--move_rate', type=float, default=0.0)
    p.add_argument('--drop', default='none', choices=['none', 'cell', 'client', 'percell'],
                   help="percell: every edge samples exactly round((1-drop_rate)*clients_per_edge) clients per round")
    p.add_argument('--drop_rate', type=float, default=0.0)
    p.add_argument('--cell_weights', default='clients', choices=['clients', 'uniform'],
                   help="global aggregation: each active client once (clients) or each active edge once (uniform); batched engine only")
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--mob_seed', type=int, default=None, help='defaults to --seed')
    p.add_argument('--local', default='fast', choices=['fast', 'official'])
    p.add_argument('--data_on_gpu', default='auto', choices=['auto', 'yes', 'no'])
    p.add_argument('--engine', default='batched', choices=['batched', 'sequential'],
                   help='batched: train all active clients together on the GPU (fast); sequential: one client at a time')
    p.add_argument('--chunk', type=int, default=50, help='clients trained together per chunk (lower it if GPU memory runs out)')
    p.add_argument('--lean', default='auto', choices=['auto', 'yes', 'no'],
                   help='memory-lean batched engine (auto: models above 2M parameters; needs --move_rate 0)')
    p.add_argument('--out_dir', default='results_mobile')
    p.add_argument('--tag', default=None)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--prepare_only', action='store_true', help='build the data partition + initial model, then exit')
    return p.parse_args(argv)


def main(argv=None):
    a = get_args(argv)
    if a.mob_seed is None:
        a.mob_seed = a.seed
    model_name = a.model or MODEL_OF[a.dataset]
    tag = a.tag or make_tag(a)
    for d in ('Data', 'Output', a.out_dir):
        os.makedirs(d, exist_ok=True)
    out_path = os.path.join(a.out_dir, tag + '.json')
    if os.path.exists(out_path) and not a.overwrite and not a.prepare_only:
        print('result exists, skipping:', out_path)
        return

    from utils_dataset import DatasetObject
    from utils_models import client_model
    n_client = a.num_cells * a.num_client_per
    data_obj = DatasetObject(dataset=a.dataset, n_client=n_client, num_cells=a.num_cells, rule=a.rule,
                             unbalanced_sgm=0, rule_arg=a.rule_arg)
    # the repo's cache name ignores num_cells: refuse to silently reuse a partition built for another value
    meta = os.path.join('Data', data_obj.name, 'mobile_meta.json')
    if os.path.exists(meta):
        old = json.load(open(meta))['num_cells']
        if old != a.num_cells:
            sys.exit('Data/%s was partitioned for num_cells=%d, not %d. Delete that folder (and Output/%s) first.'
                     % (data_obj.name, old, a.num_cells, data_obj.name))
    else:
        json.dump({'num_cells': a.num_cells}, open(meta, 'w'))

    from extra_models import make_model                     # repo models + cnn_gn / cnn_gn100
    model_func = lambda: make_model(model_name)
    init_model = model_func()
    os.makedirs('Output/%s' % data_obj.name, exist_ok=True)
    init_path = 'Output/%s/%s_init_mdl.pt' % (data_obj.name, model_name)
    if os.path.exists(init_path):
        init_model.load_state_dict(torch.load(init_path, map_location='cpu'))
    else:
        torch.save(init_model.state_dict(), init_path)
    if a.prepare_only:
        print('prepared:', data_obj.name)
        return

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    n_data = np.concatenate([np.asarray(y).reshape(-1) for y in data_obj.clnt_y]).shape[0] / n_client
    n_minibatch = int(a.epoch * np.ceil(n_data / a.batch_size))
    if a.local == 'fast':
        trainer = FastTrainer(data_obj, model_func, a.batch_size, n_minibatch, a.weight_decay, data_on_gpu=a.data_on_gpu,
                              chunk=a.chunk)
        if a.engine == 'batched' and not trainer.batched_ok:
            print('batched engine needs equal client data sizes and a model without BatchNorm buffers -> using sequential')
            a.engine = 'sequential'
        print('device:', trainer.dev, '| engine:', a.engine, '| parameters:', trainer.n_par,
              '| local steps per edge round:', n_minibatch)
    else:
        trainer = OfficialTrainer(data_obj, model_func, a.batch_size, n_minibatch, a.weight_decay)
        a.engine = 'sequential'
    init_vec = torch.nn.utils.parameters_to_vector(list(init_model.parameters())).detach().cpu().numpy()

    run = train_mobile_batched if a.engine == 'batched' else train_mobile
    want_lean = a.lean == 'yes' or (a.lean == 'auto' and a.local == 'fast' and trainer.n_par > 2_000_000)
    if want_lean and a.engine == 'batched':
        if a.method in LEAN_METHODS and a.move_rate == 0.0:
            run = train_mobile_lean
            torch.backends.cudnn.benchmark = True
            print('lean path: active clients only, one edge at a time | chunk %d' % trainer.chunk)
        else:
            print('lean path not available for --method %s / --move_rate %g -> default batched engine'
                  % (a.method, a.move_rate))
    hist = run(trainer, init_vec, n_client, a.num_cells, a.method, a.lr, a.com_amount, a.E,
               lr_decay=a.lr_decay, timing=a.timing, pattern=a.pattern, move_rate=a.move_rate,
               drop=a.drop, drop_rate=a.drop_rate, mob_seed=a.mob_seed, **({} if a.cell_weights == 'clients' else {'cell_weights': a.cell_weights}))
    hist.pop('final_params')
    if torch.cuda.is_available():
        hist['peak_gpu_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        print('peak GPU memory allocated: %.2f GB' % hist['peak_gpu_gb'])
    json.dump(dict(config=vars(a), tag=tag, n_minibatch=n_minibatch, **hist), open(out_path, 'w'))
    print('saved', out_path)


if __name__ == '__main__':
    main()
