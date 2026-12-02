# Exact algebra check of the identities in the theory draft (float64, exact gradients, every edge always has >= 1
# active client but the per-edge counts vary).
#   (1)   Delta_j = -gamma (G_j + y_j), G_j = average uncorrected gradient of the active members over the round
#   Prop 1: MTGC:   D^t - Gbar_u^t = (w^0-u).h^0 + sum_{s=1..t} (w^s-u).(h^s - h^{s-1})
#   Prop 2: table:  D^t - Gbar_u^t = (w^t-u).(h^t - h^{t-1})            (t >= 1)
import numpy as np
C, m, d, E, K, eta, T, p = 5, 6, 8, 3, 2, 0.03, 60, 0.3
rng = np.random.default_rng(3)
N = C * m
cell = np.arange(N) // m
A = rng.uniform(0.5, 2.0, (N, d))                      # diagonal curvatures, different per client
B = rng.normal(0, 3, (C, d))[cell] + rng.normal(0, 1, (N, d))
grad = lambda i, v: A[i] * (v - B[i])
gamma = eta * K * E

def run(form):
    r = np.random.default_rng(7)
    x = np.zeros(d); y = np.zeros((C, d)); Gtab = np.zeros((C, d))
    W, H, D, Gu, worst1 = [], [], [], [], 0.0
    for t in range(T):
        act = np.zeros(N, bool)
        for j in range(C):
            n = 1 + r.binomial(m - 1, p)
            act[j * m + r.choice(m, n, replace=False)] = True
        cnt = np.bincount(cell[act], minlength=C).astype(float)
        w = cnt / cnt.sum()
        z = np.zeros((N, d)); Xe = np.tile(x, (C, 1)); gsum = np.zeros((C, d))
        for e in range(E):
            P = Xe[cell].copy()
            for k in range(K):
                g = np.stack([grad(i, P[i]) for i in range(N)])
                for j in range(C):
                    idx = np.nonzero(act & (cell == j))[0]
                    gsum[j] += g[idx].mean(0)
                P = P - eta * (g + z + y[cell])
            for j in range(C):
                idx = np.nonzero(act & (cell == j))[0]
                Xe[j] = P[idx].mean(0)
                z[idx] += (P[idx] - Xe[j]) / (K * eta)
        G = gsum / (E * K)                                 # computed directly from the gradients
        Delta = Xe - x
        worst1 = max(worst1, np.abs(Delta + gamma * (G + y)).max())
        x_new = (w[:, None] * Xe).sum(0)
        if form == 'incremental':
            y = y + (Xe - x_new) / gamma
        else:
            Gtab = -Delta / gamma - y
            y = Gtab.mean(0) - Gtab
        W.append(w); Gu.append(G.mean(0)); H.append(G - G.mean(0)); D.append(-(x_new - x) / gamma)
        x = x_new
    return np.array(W), np.array(H), np.array(D), np.array(Gu), worst1

u = 1.0 / C
dot = lambda w, h: ((w - u)[:, None] * h).sum(0)
for form in ('incremental', 'table'):
    W, H, D, Gu, w1 = run(form)
    err = D - Gu
    if form == 'incremental':
        pred = np.array([dot(W[0], H[0]) + sum(dot(W[s], H[s] - H[s - 1]) for s in range(1, t + 1)) for t in range(T)])
        rng_t = range(T)
    else:
        pred = np.array([np.zeros(d)] + [dot(W[t], H[t] - H[t - 1]) for t in range(1, T)])
        rng_t = range(1, T)
    gap = max(np.abs(err[t] - pred[t]).max() for t in rng_t)
    scale = max(np.abs(err[t]).max() for t in rng_t)
    print('%-11s  identity (1): max |Delta + gamma(G+y)| = %.1e   proposition: max |error - formula| = %.1e   (size of error %.2f)'
          % (form, w1, gap, scale))
