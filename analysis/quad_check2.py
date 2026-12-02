# Theory prediction check on the same quadratics as quad_check.py: under partial participation the edge-level table
# (mtgc_x) leaves an error from WHICH clients of a cell happen to be active; tables at the client level too
# (two-level, mtgc_xx) should remove it.
import numpy as np
C, m, d, K, E, eta, T = 10, 10, 50, 5, 5, 0.02, 400
rng = np.random.default_rng(0)
N = C * m
a = rng.uniform(0.5, 2.0, N)
b = rng.normal(0, 1, (C, 1, d)).repeat(m, 1).reshape(N, d) * 3 + rng.normal(0, 1, (N, d))
xstar = (a[:, None] * b).sum(0) / a.sum()
cell = np.arange(N) // m

def cmean(V, mask):
    out = np.zeros((C, d)); cnt = np.bincount(cell[mask], minlength=C)
    np.add.at(out, cell[mask], V[mask]); return out / np.maximum(cnt, 1)[:, None], cnt

def run(form, part, intra=1.0, seed=1):
    bb = b if intra == 1.0 else (b - b.reshape(C, m, d).mean(1).repeat(m, 0)) * intra + b.reshape(C, m, d).mean(1).repeat(m, 0)
    xs = (a[:, None] * bb).sum(0) / a.sum()
    r = np.random.default_rng(seed)
    x = np.zeros(d); y = np.zeros((C, d)); G = np.zeros((C, d)); has = np.zeros(C, bool)
    gt = np.zeros((N, d)); hasc = np.zeros(N, bool)
    for t in range(T):
        act = r.random(N) < part
        if not act.any(): act[r.integers(N)] = True
        z = np.zeros((N, d)); Xe = np.tile(x, (C, 1))
        for e in range(E):
            if form == 'two-level':
                cm, _ = cmean(gt, hasc)
                z = (cm[cell] - gt) * hasc[:, None]
            P = Xe[cell].copy(); start = P.copy(); corr = z + y[cell]
            for k in range(K):
                P -= eta * (a[:, None] * (P - bb) + corr)
            if form == 'two-level':
                raw = (start - P) / (K * eta) - corr
                gt[act] = raw[act]; hasc |= act
            for j in range(C):
                idx = np.nonzero(act & (cell == j))[0]
                if len(idx):
                    Xe[j] = P[idx].mean(0)
                    if form != 'two-level':
                        z[idx] += (P[idx] - Xe[j]) / (K * eta)
        on = np.unique(cell[act])
        w = np.array([np.sum(act & (cell == j)) for j in on], float); w /= w.sum()
        x_new = x + (w[:, None] * (Xe[on] - x)).sum(0)
        if form == 'incremental':
            y[on] += (Xe[on] - x_new) / (K * eta * E)
        elif form == 'edge table':
            G[on] = -(Xe[on] - x) / (K * eta * E) - y[on]; has[on] = True
            y[has] = G[has].mean(0) - G[has]
        else:
            cm, cnt = cmean(gt, hasc); ok = cnt > 0
            G[ok] = cm[ok]; has |= ok
            y[has] = G[has].mean(0) - G[has]
        x = x_new
        if not np.isfinite(x).all() or np.linalg.norm(x) > 1e6:
            return float('inf')
    return np.linalg.norm(x - xs)

print('distance to optimum after %d rounds (exact gradients)' % T)
print('%-24s %12s %12s %12s' % ('', 'incremental', 'edge table', 'two-level'))
for intra in (1.0, 0.3, 3.0):
    for part in (1.0, 0.5, 0.2):
        row = [run(f, part, intra) for f in ('incremental', 'edge table', 'two-level')]
        print('intra-cell x%.1f, part %3.0f%% %12.4f %12.4f %12.4f' % (intra, 100 * part, *row))
