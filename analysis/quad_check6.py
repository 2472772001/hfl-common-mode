# MTGC's paper aggregates groups UNIFORMLY (x = mean over groups), while our partial-participation runs weighted
# groups by their number of active clients. Compare both aggregation rules under independent participation.
# Same quadratics as quad_check.py (exact gradients, 400 rounds). Groups with no active client are skipped.
import numpy as np
C, m, d, K, E, eta, T = 10, 10, 50, 5, 5, 0.02, 400
rng = np.random.default_rng(0)
N = C * m
a = rng.uniform(0.5, 2.0, N)
b = rng.normal(0, 1, (C, 1, d)).repeat(m, 1).reshape(N, d) * 3 + rng.normal(0, 1, (N, d))
xstar = (a[:, None] * b).sum(0) / a.sum()
cell = np.arange(N) // m

def run(form, weights, part, seed=1):
    r = np.random.default_rng(seed)
    x = np.zeros(d); y = np.zeros((C, d)); G = np.zeros((C, d)); has = np.zeros(C, bool)
    for t in range(T):
        act = r.random(N) < part
        if not act.any(): act[r.integers(N)] = True
        on = np.unique(cell[act])
        cnt = np.array([np.sum(act & (cell == j)) for j in on], float)
        w = cnt / cnt.sum() if weights == 'clients' else np.ones(len(on)) / len(on)
        z = np.zeros((N, d)); Xe = np.tile(x, (C, 1))
        for e in range(E):
            P = Xe[cell].copy()
            for k in range(K):
                P -= eta * (a[:, None] * (P - b) + z + y[cell])
            for j in on:
                idx = np.nonzero(act & (cell == j))[0]
                Xe[j] = P[idx].mean(0)
                z[idx] += (P[idx] - Xe[j]) / (K * eta)
        x_new = x + (w[:, None] * (Xe[on] - x)).sum(0)
        if form == 'incremental':
            y[on] += (Xe[on] - x_new) / (K * eta * E)
        else:
            G[on] = -(Xe[on] - x) / (K * eta * E) - y[on]; has[on] = True
            y[has] = G[has].mean(0) - G[has]
        x = x_new
    return np.linalg.norm(x - xstar)

print('distance to optimum after %d rounds, independent participation' % T)
print('%-14s %-22s %10s %10s' % ('participation', 'group weights', 'MTGC', 'table'))
for part in (0.5, 0.2, 0.1):
    for wts in ('clients', 'uniform'):
        print('%-14s %-22s %10.3f %10.3f' % ('%.0f%%' % (100 * part), 'by active clients' if wts == 'clients' else 'uniform over active',
                                             run('incremental', wts, part), run('table', wts, part)))
