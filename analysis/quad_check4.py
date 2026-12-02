# Lock-in check. Prediction (exact when every client of a cell has the same curvature-1 quadratic, E=K=1):
# under partial participation MTGC's descent direction becomes the gradient of the objective weighted by the
# participation of the FIRST round, so x -> c_{w0} = sum_j w0_j c_j, not the optimum. If the first round has
# full participation, w0 is uniform and the bias disappears. Table form: optimum either way.
import numpy as np
C, m, d = 10, 10, 50
rng = np.random.default_rng(0)
N = C * m
cell = np.arange(N) // m
c_cell = rng.normal(0, 3, (C, d))

def make(curv_spread, intra):
    a = rng.uniform(1 - curv_spread, 1 + curv_spread, N) if curv_spread > 0 else np.ones(N)
    b = c_cell[cell] + intra * rng.normal(0, 1, (N, d))
    return a, b

def run(form, a, b, part, K, E, eta, T, full_first=False, seed=1):
    xs = (a[:, None] * b).sum(0) / a.sum()
    r = np.random.default_rng(seed)
    x = np.zeros(d); y = np.zeros((C, d)); G = np.zeros((C, d)); has = np.zeros(C, bool)
    w0 = None
    for t in range(T):
        act = np.ones(N, bool) if (full_first and t == 0) else (r.random(N) < part)
        if not act.any(): act[r.integers(N)] = True
        on = np.unique(cell[act])
        w = np.zeros(C); w[on] = [np.sum(act & (cell == j)) for j in on]; w /= w.sum()
        if w0 is None: w0 = w.copy()
        z = np.zeros((N, d)); Xe = np.tile(x, (C, 1))
        for e in range(E):
            P = Xe[cell].copy()
            for k in range(K):
                P -= eta * (a[:, None] * (P - b) + z + y[cell])
            for j in on:
                idx = np.nonzero(act & (cell == j))[0]
                Xe[j] = P[idx].mean(0)
                z[idx] += (P[idx] - Xe[j]) / (K * eta)
        x_new = x + (w[on][:, None] * (Xe[on] - x)).sum(0)
        if form == 'incremental':
            y[on] += (Xe[on] - x_new) / (K * eta * E)
        else:
            G[on] = -(Xe[on] - x) / (K * eta * E) - y[on]; has[on] = True
            y[has] = G[has].mean(0) - G[has]
        x = x_new
    cw0 = (w0[cell][:, None] / np.bincount(cell)[cell][:, None] * (a[:, None] * b)).sum(0) / \
          (w0[cell] / np.bincount(cell)[cell] * a).sum()          # minimizer of the w0-weighted objective
    return np.linalg.norm(x - xs), np.linalg.norm(x - cw0), np.linalg.norm(cw0 - xs)

print('distance of the final model to: the optimum | the first-round-weighted optimum   (20% participation)')
for label, cs, intra, K, E, eta, T in (('exact model: same quadratic in a cell, E=K=1', 0.0, 0.0, 1, 1, 0.3, 300),
                                       ('heterogeneous curvature + intra-cell, E=K=5', 0.5, 1.0, 5, 5, 0.02, 400)):
    a, b = make(cs, intra)
    print(label)
    for form in ('incremental', 'table'):
        for ff in (False, True):
            d_opt, d_w0, gap = run(form, a, b, 0.2, K, E, eta, T, full_first=ff)
            print('   %-11s first round %-7s  %8.4f | %8.4f     (gap between the two targets %.2f)'
                  % (form, 'full' if ff else '20%', d_opt, d_w0, gap))
