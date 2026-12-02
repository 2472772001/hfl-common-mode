# Is the table form just "MTGC with its common-mode error removed"?
# Lemma 1 says MTGC's y_j = (table form's y_j) + c^t with c^t the same vector for every edge. So re-centring MTGC's
# y at the cloud (subtract the uniform mean) once per round should give EXACTLY the table form when every edge has
# an active client (A-act), and nearly so otherwise.  Part B asks the same for asynchronous contacts and Top-K
# compression, using a numpy copy of contact_hfl.py's loop on the same quadratics.
import numpy as np
C, m, d, K, E, eta, T = 10, 10, 50, 5, 5, 0.02, 400
rng = np.random.default_rng(0)
N = C * m
a = rng.uniform(0.5, 2.0, N)
b = rng.normal(0, 1, (C, 1, d)).repeat(m, 1).reshape(N, d) * 3 + rng.normal(0, 1, (N, d))
xstar = (a[:, None] * b).sum(0) / a.sum()
cell = np.arange(N) // m


def pp(form, weights, part, aact, seed=1):
    r = np.random.default_rng(seed)
    x = np.zeros(d); y = np.zeros((C, d)); G = np.zeros((C, d)); has = np.zeros(C, bool); traj = []
    for t in range(T):
        act = r.random(N) < part
        if aact:                                   # force at least one active client per edge
            for j in range(C):
                if not act[cell == j].any(): act[j * m + r.integers(m)] = True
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
        if form == 'table':
            G[on] = -(Xe[on] - x) / (K * eta * E) - y[on]; has[on] = True
            y[has] = G[has].mean(0) - G[has]
        else:
            y[on] += (Xe[on] - x_new) / (K * eta * E)
            if form == 'recentre':
                y -= y.mean(0)
        x = x_new
        traj.append(x.copy())
    return np.array(traj)


print('Part A: partial participation, distance to optimum after %d rounds' % T)
print('%-6s %-9s %-26s %8s %10s %8s %22s' % ('part', 'A-act', 'group weights', 'MTGC', 'MTGC+rc', 'table', 'max |rc - table| iterate'))
for part in (0.5, 0.2, 0.1):
    for aact in (True, False):
        for wts in ('clients', 'uniform'):
            tr = {f: pp(f, wts, part, aact) for f in ('incremental', 'recentre', 'table')}
            dist = {f: np.linalg.norm(tr[f][-1] - xstar) for f in tr}
            gap = np.abs(tr['recentre'] - tr['table']).max()
            print('%-6s %-9s %-26s %8.3f %10.3f %8.3f %22.1e' % ('%.0f%%' % (100 * part), 'forced' if aact else 'no',
                  'by active clients' if wts == 'clients' else 'uniform over active edges', dist['incremental'],
                  dist['recentre'], dist['table'], gap))


# ---------------- Part B: asynchronous contacts / compression (numpy copy of contact_hfl.train_contact, plain agg)
def schedule(pattern, Ep, R, periods, seed):
    r_ = np.random.default_rng(30011 + seed)
    S = np.zeros((R + 1, C), bool); r = np.arange(R + 1)
    if pattern == 'sync':
        S[:, :] = (r % Ep == 0)[:, None]
    elif pattern == 'stagger':
        for j in range(C): S[:, j] = (r + (j * Ep) // C) % Ep == 0
    elif pattern == 'hetero':
        for j in range(C):
            p = int(periods[j % len(periods)]); S[:, j] = (r + int(r_.integers(p))) % p == 0
    elif pattern == 'random':
        S = r_.random((R + 1, C)) < 1.0 / Ep
    S[0] = False
    return S


def topk(v, rho):
    k = max(1, int(round(rho * v.shape[1])))
    idx = np.argsort(-np.abs(v), axis=1)[:, :k]
    out = np.zeros_like(v)
    np.put_along_axis(out, idx, np.take_along_axis(v, idx, 1), 1)
    return out


def contact(method, pattern, lr=0.02, Ep=5, R=2000, periods=(3, 5, 12), rho=1.0, ef=False, seed=0):
    S = schedule(pattern, Ep, R, periods, seed)
    x = np.zeros(d); Xe = np.zeros((C, d)); x0 = np.zeros((C, d))
    Z = np.zeros((N, d)); Y = np.zeros((C, d)); G = np.zeros((C, d)); has = np.zeros(C, bool)
    err = np.zeros((C, d)); since = np.zeros(C, int)
    is_m = method != 'hfedavg'
    if method == 'mtgc_x':
        ef = False
    for r in range(1, R + 1):
        P = Xe[cell].copy()
        corr = (Z + Y[cell]) if is_m else 0.0
        for k in range(K):
            P -= lr * (a[:, None] * (P - b) + corr)
        Xe = P.reshape(C, m, d).mean(1)
        if is_m:
            Z += (P - Xe[cell]) / (K * lr)
        since += 1
        js = np.nonzero(S[r])[0]
        if not len(js):
            continue
        dl = Xe[js] - x0[js]; gap = since[js][:, None].astype(float)
        if method == 'mtgc_x':
            q = (-dl / (K * lr * gap) - Y[js]) - G[js]
            if rho < 1: q = topk(q, rho)
            G[js] += q; has[js] = True
            x_new = x + (-(K * lr) * gap * (G[js] + Y[js])).sum(0) / C
            Y[js] = G[has].mean(0) - G[js]
        else:
            if rho < 1:
                v = dl + err[js] if ef else dl
                c = topk(v, rho)
                if ef: err[js] = v - c
            else:
                c = dl
            x_new = x + c.sum(0) / C
            if is_m:
                held = x0[js] + c if method.startswith('mtgc_recv') else Xe[js]
                Y[js] += (held - x_new) / (K * lr * gap)
                if method.endswith('_rc'):           # cloud sends y_j minus the current mean of all stored y's
                    Y[js] -= Y.mean(0)
        Z.reshape(C, m, d)[js] = 0
        Xe[js] = x_new; x0[js] = x_new; since[js] = 0
        x = x_new
        if not np.isfinite(x).all() or np.abs(x).max() > 1e6:
            return float('inf')
    return np.linalg.norm(x - xstar)


print('\nPart B: asynchronous contacts, distance to optimum after 2000 edge rounds (no compression)')
meths = ('hfedavg', 'mtgc', 'mtgc_rc', 'mtgc_x')
print('%-9s' % 'contacts' + ''.join('%10s' % mm for mm in meths))
for pat in ('sync', 'stagger', 'hetero', 'random'):
    print('%-9s' % pat + ''.join('%10.3f' % contact(mm, pat) for mm in meths))
print('\nPart B2: synchronous contacts, Top-K 10% with error feedback')
meths = ('hfedavg', 'mtgc', 'mtgc_rc', 'mtgc_recv', 'mtgc_recv_rc', 'mtgc_x')
print(''.join('%14s' % mm for mm in meths))
print(''.join('%14.3f' % contact(mm, 'sync', rho=0.1, ef=True) for mm in meths))
print('\nPart B3: stagger contacts + Top-K 10% with error feedback')
print(''.join('%14.3f' % contact(mm, 'stagger', rho=0.1, ef=True) for mm in meths))
