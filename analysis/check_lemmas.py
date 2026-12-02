# Numerical checks for the partial-participation theorem of the table form (theory version).
#   Part 1  participation constants; covariance identity for exchangeable weights (used for the stale-table term)
#   Part 2  finite-population sampling variance  E||mean_A - mean_S||^2 = kappa(n) * pop. variance
#   Part 3  one simulated run with exact gradients: Prop-2 identity, lemma R3 (pathwise), drift lemma R1 (pathwise)
# Theory version of the algorithm (as in MTGC's analysis): at the start of every global round the client-edge
# correction is z_i = g_A - g_i with fresh gradients at x^t; the edge table starts from fresh gradients at x^0.
import numpy as np

rng = np.random.default_rng(0)
C, m, p = 10, 10, 0.2


def counts(r, size):
    """counts per edge for independent participation with prob p, conditioned on every edge having >= 1 active"""
    out = np.empty((size, C), int)
    for s in range(size):
        while True:
            n = r.binomial(m, p, C)
            if (n >= 1).all():
                out[s] = n
                break
    return out


kap = lambda n: (m - n) / (n * (m - 1))
NN = counts(rng, 200000)
W = NN / NN.sum(1, keepdims=True)
u = 1.0 / C
print('Part 1: participation constants (p=%.1f, m=%d, C=%d, A-act), count weights' % (p, m, C))
print('  E w_j  = %s  (should all be 1/C = %.3f)' % (np.round(W.mean(0), 4), u))
Vw = ((W - u) ** 2).sum(1).mean()
chi = ((W - u) ** 2 / NN).sum(1).mean()
chi2 = ((W - u) ** 2 * kap(NN)).sum(1).mean()
ku = kap(NN).mean()
kw = (W * kap(NN)).sum(1).mean()
nu = (1.0 / NN).mean()
print('  V_w = %.4f  chi_w = %.4f  chi\'_w = %.4f  kappa_u = %.4f  kappa_w = %.4f  E[1/n] = %.4f' % (Vw, chi, chi2, ku, kw, nu))
v = rng.normal(size=(C, 7)) + rng.normal(size=7)           # fixed vectors with a common part
lhs = (((W - u)[:, :, None] * v[None]).sum(1) ** 2).sum(1).mean()
rhs = Vw / (C - 1) * ((v ** 2).sum() - (v.sum(0) ** 2).sum() / C)
print('  E||sum_j (w_j-u)v_j||^2 = %.5f   (V_w/(C-1))(sum||v_j||^2 - ||sum v_j||^2/C) = %.5f' % (lhs, rhs))

print('\nPart 2: E||mean over a uniform n-subset - population mean||^2 = kappa(n) * population variance')
pop = rng.normal(size=(m, 5)) * 3
pv = ((pop - pop.mean(0)) ** 2).sum(1).mean()
for n in (1, 2, 4, 9):
    est = np.mean([((pop[rng.choice(m, n, replace=False)].mean(0) - pop.mean(0)) ** 2).sum() for _ in range(40000)])
    print('  n=%d  Monte Carlo %.4f   formula %.4f' % (n, est, kap(n) * pv))

# ---------------------------------------------------------------- Part 3: simulate, exact gradients (sigma = 0)
d, K, E, eta, T = 20, 5, 4, 0.002, 300
R = E * K
Gam = eta * R
a_grp = rng.uniform(0.5, 2.0, C)                           # curvature per edge (equal inside an edge)
a = np.repeat(a_grp, m)
cent = rng.normal(size=(C, d)) * 3
b = np.repeat(cent, m, 0) + rng.normal(size=(C * m, d))
L = a.max()
cell = np.arange(C * m) // m
grad_i = lambda X: a[:, None] * (X - b)                    # all clients, X is (N, d)
fj = lambda x: a_grp[:, None] * (x[None] - b.reshape(C, m, d).mean(1))   # edge gradients at a point, (C, d)
print('\nPart 3: one run, exact gradients, theta = Gamma*L = %.3f' % (Gam * L))
x = np.zeros(d)
G = fj(x)                                                   # table initialised with (exact) edge gradients at x^0
y = G.mean(0) - G
x_prev = x.copy()
worst = dict(prop2=0.0, r3=-np.inf, r1=-np.inf)
r = np.random.default_rng(1)
for t in range(T):
    n = counts(r, 1)[0]
    act = np.zeros(C * m, bool)
    for j in range(C):
        act[j * m + r.choice(m, n[j], replace=False)] = True
    w = n / n.sum()
    # correction errors at x^t
    gfx = fj(x)
    Yerr = y + gfx - gfx.mean(0)
    s = np.array([grad_i(np.tile(x, (C * m, 1)))[act & (cell == j)].mean(0) - gfx[j] for j in range(C)])
    # local training (theory version: fresh z at the round start)
    P = np.tile(x, (C * m, 1))
    g0 = grad_i(P)
    z = np.zeros((C * m, d))
    for j in range(C):
        idx = np.nonzero(act & (cell == j))[0]
        z[idx] = g0[idx].mean(0) - g0[idx]
    Gsum = np.zeros((C, d)); dev = np.zeros(C)
    for e in range(E):
        gacc = np.zeros((C * m, d))
        for k in range(K):
            for j in range(C):
                idx = np.nonzero(act & (cell == j))[0]
                dev[j] += ((P[idx] - x) ** 2).sum(1).mean()
            g = grad_i(P)
            gacc += g
            for j in range(C):
                idx = np.nonzero(act & (cell == j))[0]
                Gsum[j] += g[idx].mean(0)
            P = P - eta * (g + z + y[cell])
        for j in range(C):
            idx = np.nonzero(act & (cell == j))[0]
            P[idx] = P[idx].mean(0)
            z[idx] = (gacc[idx].mean(0) - gacc[idx]) / K
    Xe = np.array([P[act & (cell == j)].mean(0) for j in range(C)])
    Gt = Gsum / R                                            # G_j^t: mean uncorrected gradient over the round
    Xi = dev / R                                             # drift Xi_j^t (pathwise; exact gradients)
    eps = ((w - 1.0 / C)[:, None] * (Gt - G)).sum(0)
    x_new = x + (w[:, None] * (Xe - x)).sum(0)
    worst['prop2'] = max(worst['prop2'], np.abs(x_new - (x - Gam * (Gt.mean(0) + eps))).max())
    bound1 = 82 * Gam ** 2 * ((gfx.mean(0) ** 2).sum() + (s ** 2).sum(1) + (Yerr ** 2).sum(1))
    worst['r1'] = max(worst['r1'], (Xi / bound1).max())
    e_err = Gt - gfx                                         # estimation error e_j^t
    G = Gt.copy(); y = G.mean(0) - G
    gfn = fj(x_new)
    Ynext = y + gfn - gfn.mean(0)
    lhs3 = (Ynext ** 2).sum(1).mean()
    rhs3 = 2 * L ** 2 * ((x_new - x) ** 2).sum() + 2 * (e_err ** 2).sum(1).mean()
    worst['r3'] = max(worst['r3'], lhs3 / rhs3)
    x_prev, x = x, x_new
print('  Prop-2 identity x^{t+1}-x^t = -Gamma(Gbar^t + eps^t): max abs error %.1e' % worst['prop2'])
print('  lemma R3 (pathwise): max over rounds of LHS/RHS = %.3f   (must be <= 1)' % worst['r3'])
print('  drift lemma R1 (pathwise, exact gradients): max of Xi_j / bound = %.4f   (must be <= 1)' % worst['r1'])
