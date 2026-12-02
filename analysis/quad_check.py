# Sanity check of the three failure lemmas on heterogeneous quadratics f_i(x) = 0.5*a_i*||x - b_i||^2 (exact gradients).
import numpy as np
C, m, d, K, E, eta, T = 10, 10, 50, 5, 5, 0.02, 400
rng = np.random.default_rng(0)
N = C * m
a = rng.uniform(0.5, 2.0, N)
b = rng.normal(0, 1, (C, 1, d)).repeat(m, 1).reshape(N, d) * 3 + rng.normal(0, 1, (N, d))   # cell + client heterogeneity
xstar = (a[:, None] * b).sum(0) / a.sum()
cell = np.arange(N) // m

def run(form, part=1.0, topk=None, seed=1):
    r = np.random.default_rng(seed)
    x = np.zeros(d); y = np.zeros((C, d)); G = np.zeros((C, d)); has = np.zeros(C, bool)
    err = np.zeros((C, d)); ysum = []
    for t in range(T):
        act = r.random(N) < part
        if not act.any(): act[r.integers(N)] = True
        z = np.zeros((N, d)); Xe = np.tile(x, (C, 1))
        for e in range(E):
            P = Xe[cell].copy()
            for k in range(K):
                P -= eta * (a[:, None] * (P - b) + z + y[cell])
            for j in range(C):
                idx = np.nonzero(act & (cell == j))[0]
                if len(idx):
                    Xe[j] = P[idx].mean(0)
                    z[idx] += (P[idx] - Xe[j]) / (K * eta)
        on = np.unique(cell[act])
        d_ = Xe[on] - x
        if topk is not None:                                   # Top-K of the edge->cloud upload
            if form == 'table':
                gh = -d_ / (K * eta * E) - y[on]
                q = gh - G[on]
                k_ = max(1, int(topk * d)); keep = np.argsort(-np.abs(q), 1)[:, :k_]
                qq = np.zeros_like(q); np.put_along_axis(qq, keep, np.take_along_axis(q, keep, 1), 1)
                G[on] += qq; has[on] = True
                x_new = x + (-(K * eta * E) * (G[on] + y[on])).mean(0)
                y[has] = G[has].mean(0) - G[has]
            else:                                              # incremental, from what was received (EF)
                v = d_ + err[on]
                k_ = max(1, int(topk * d)); keep = np.argsort(-np.abs(v), 1)[:, :k_]
                c = np.zeros_like(v); np.put_along_axis(c, keep, np.take_along_axis(v, keep, 1), 1)
                err[on] = v - c
                x_new = x + c.mean(0)
                y[on] += (c - c.mean(0)) / (K * eta * E)
        else:
            w = np.array([np.sum(act & (cell == j)) for j in on], float); w /= w.sum()
            x_new = x + (w[:, None] * d_).sum(0)               # active-client weighted, as in MTGC
            if form == 'table':
                G[on] = -d_ / (K * eta * E) - y[on]; has[on] = True
                y[has] = G[has].mean(0) - G[has]
            else:
                y[on] += (Xe[on] - x_new) / (K * eta * E)
        x = x_new
        ysum.append(np.linalg.norm(y.sum(0)))
        if not np.isfinite(x).all() or np.linalg.norm(x) > 1e6:
            return float('inf'), ysum[-1]
    return np.linalg.norm(x - xstar), ysum[-1]

print('distance to optimum after %d rounds  (|sum_j y_j| at the end)' % T)
for part in (1.0, 0.5, 0.2):
    for form in ('incremental', 'table'):
        dist, ys = run(form, part=part)
        print('participation %.0f%%  %-12s  %10.4f  (%.3f)' % (100 * part, form, dist, ys))
for tk in (0.5, 0.1):
    for form in ('incremental', 'table'):
        dist, ys = run(form, topk=tk)
        print('Top-K %.0f%% + EF     %-12s  %10.4g  (%.3g)' % (100 * tk, form, dist, ys))
