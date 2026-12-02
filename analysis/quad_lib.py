# Does the stationary error behave as the theorem says?  Table form (theory version) vs MTGC, partial participation.
# Problem: f_i(x) = a_j/2 ||x - b_i||^2 with the same curvature a_j inside edge j, so the intra-edge gradient
# dissimilarity a_j^2 ||b_i - mean_j b|| does not depend on x or on how far apart the edges are.
#   s_out scales the spread of the edge centres (inter-edge heterogeneity), s_in the spread inside an edge.
# Theorem: table form has no inter-edge term; error grows with s_in^2 and (to first order) linearly in Gamma.
import numpy as np

C, m, d, K, E, p = 10, 10, 20, 5, 4, 0.2
N = C * m
R = E * K
cell = np.arange(N) // m
OH = np.eye(C)[cell]                                       # one-hot (N, C)


def problem(s_out, s_in, seed=0):
    r = np.random.default_rng(seed)
    a_grp = r.uniform(0.5, 2.0, C)
    cent = r.normal(size=(C, d)) * s_out
    b = np.repeat(cent, m, 0) + r.normal(size=(N, d)) * s_in
    b -= b.reshape(C, m, d).mean(1).repeat(m, 0) - np.repeat(cent, m, 0)   # exact edge centres
    return a_grp, b


def run(method, s_out, s_in, eta, sigma, seed, T=400, theory=True):
    a_grp, b = problem(s_out, s_in)
    a = a_grp[cell]
    bj = b.reshape(C, m, d).mean(1)
    xstar = (a_grp[:, None] * bj).sum(0) / a_grp.sum()
    gradf = lambda x: (a_grp[:, None] * (x - bj)).mean(0)
    r = np.random.default_rng(100 + seed)
    sg = lambda X: a[:, None] * (X - b) + sigma * r.normal(size=X.shape)
    x = np.zeros(d)
    y = np.zeros((C, d))
    if method == 'table' and theory:                       # table starts from fresh full-edge gradients at x^0
        G = OH.T @ sg(np.tile(x, (N, 1))) / m
        y = G.mean(0) - G
    else:
        G = np.zeros((C, d))
    hist = []
    for t in range(T):
        while True:
            act = r.random(N) < p
            n = OH[act].sum(0)
            if (n >= 1).all():
                break
        M = OH * act[:, None]                              # active one-hot
        w = n / n.sum()
        P = np.tile(x, (N, 1))
        z = np.zeros((N, d))
        if method != 'hfedavg' and theory:                 # fresh client-edge correction at the round start
            g0 = sg(P)
            z = (M @ ((M.T @ g0) / n[:, None]) - g0) * act[:, None]
        yc = y[cell] if method != 'hfedavg' else 0.0
        Gsum = np.zeros((C, d))
        for e in range(E):
            gacc = np.zeros((N, d))
            for k in range(K):
                g = sg(P)
                gacc += g
                Gsum += (M.T @ g) / n[:, None]
                P = P - eta * (g + (z + yc if method != 'hfedavg' else 0.0))
            em = (M.T @ P) / n[:, None]
            P = np.where(act[:, None], em[cell], P)
            if method != 'hfedavg':
                z = (M @ ((M.T @ gacc) / n[:, None]) - gacc) / K * act[:, None]
        Xe = (M.T @ P) / n[:, None]
        x_new = x + (w[:, None] * (Xe - x)).sum(0)
        if method == 'table':
            G = Gsum / R
            y = G.mean(0) - G
        elif method == 'mtgc':
            y = y + (Xe - x_new) / (eta * R)
        x = x_new
        hist.append((gradf(x) ** 2).sum())
    return np.mean(hist[-100:])


def avg(method, s_out=2.0, s_in=1.0, eta=0.002, sigma=1.0, seeds=(0, 1, 2), **kw):
    return np.mean([run(method, s_out, s_in, eta, sigma, s, **kw) for s in seeds])


