# Prediction from the direction-error decomposition: MTGC's extra error under partial participation comes from
# UNEQUAL per-edge active counts (weights w_j != 1/C). If every edge samples the same number of clients each
# round, the weights are uniform and MTGC should behave like the table form. Same quadratics as quad_check.py.
import numpy as np
C, m, d, K, E, eta, T = 10, 10, 50, 5, 5, 0.02, 400
rng = np.random.default_rng(0)
N = C * m
a = rng.uniform(0.5, 2.0, N)
b = rng.normal(0, 1, (C, 1, d)).repeat(m, 1).reshape(N, d) * 3 + rng.normal(0, 1, (N, d))
xstar = (a[:, None] * b).sum(0) / a.sum()
cell = np.arange(N) // m

def run(form, mode, part, seed=1):
    r = np.random.default_rng(seed)
    x = np.zeros(d); y = np.zeros((C, d)); G = np.zeros((C, d)); has = np.zeros(C, bool)
    for t in range(T):
        if mode == 'independent':
            act = r.random(N) < part
            if not act.any(): act[r.integers(N)] = True
        else:                                                   # every edge samples exactly round(part*m) clients
            act = np.zeros(N, bool); k = max(1, int(round(part * m)))
            for j in range(C):
                act[j * m + r.choice(m, k, replace=False)] = True
        on = np.unique(cell[act])
        w = np.array([np.sum(act & (cell == j)) for j in on], float); w /= w.sum()
        z = np.zeros((N, d)); Xe = np.tile(x, (C, 1))
        for e in range(E):
            P = Xe[cell].copy()
            for k_ in range(K):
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

print('distance to optimum after %d rounds' % T)
for part in (0.5, 0.2):
    for mode in ('independent', 'per-edge fixed'):
        print('participation %.0f%%  %-15s  incremental %7.3f   table %7.3f' % (100 * part, mode, run('incremental', mode, part), run('table', mode, part)))
