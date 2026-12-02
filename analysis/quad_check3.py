# Does MTGC's common-mode correction m_t = sum_j w_j^t y_j^t random-walk under random participation?
# Same quadratics as quad_check.py; exact gradients; track |m_t| and the distance to the optimum over rounds.
import numpy as np
C, m, d, K, E, eta = 10, 10, 50, 5, 5, 0.02
rng = np.random.default_rng(0)
N = C * m
a = rng.uniform(0.5, 2.0, N)
b = rng.normal(0, 1, (C, 1, d)).repeat(m, 1).reshape(N, d) * 3 + rng.normal(0, 1, (N, d))
xstar = (a[:, None] * b).sum(0) / a.sum()
cell = np.arange(N) // m

def run(form, part, T, seed=1, inter=1.0):
    bb = b.copy()
    if inter != 1.0:                                   # scale only the between-cell part of the heterogeneity
        cm = bb.reshape(C, m, d).mean(1); gm = cm.mean(0)
        bb = bb - cm.repeat(m, 0) + (gm + inter * (cm - gm)).repeat(m, 0)
    xs = (a[:, None] * bb).sum(0) / a.sum()
    r = np.random.default_rng(seed)
    x = np.zeros(d); y = np.zeros((C, d)); G = np.zeros((C, d)); has = np.zeros(C, bool)
    mt, dist = [], []
    for t in range(T):
        act = r.random(N) < part
        if not act.any(): act[r.integers(N)] = True
        on = np.unique(cell[act])
        w = np.zeros(C); w[on] = [np.sum(act & (cell == j)) for j in on]; w /= w.sum()
        mt.append(np.linalg.norm((w[:, None] * y).sum(0)))
        z = np.zeros((N, d)); Xe = np.tile(x, (C, 1))
        for e in range(E):
            P = Xe[cell].copy()
            for k in range(K):
                P -= eta * (a[:, None] * (P - bb) + z + y[cell])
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
        dist.append(np.linalg.norm(x - xs))
    return np.array(mt), np.array(dist)

T = 1600
print('|common-mode correction| and distance to optimum at rounds 100 / 400 / 1600   (participation 20%)')
for form in ('incremental', 'table'):
    for inter in (0.5, 1.0, 2.0):
        mt, dist = run(form, 0.2, T, inter=inter)
        q = lambda v: '  '.join('%7.2f' % v[i - 1] for i in (100, 400, 1600))
        slope = np.polyfit(np.log(np.arange(200, T + 1)), np.log(np.maximum(mt[199:], 1e-12)), 1)[0]
        print('%-11s between-cell x%.1f   |m|: %s   (log-log slope %.2f)   dist: %s' % (form, inter, q(mt), slope, q(dist)))
