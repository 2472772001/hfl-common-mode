# Assemble the lemmas into the final bound with exact arithmetic, so the theorem's constants are not hand-waved.
# Per round t (all in gradient^2 units):  f = E||grad f(x^t)||^2,  x = L^2 E||x^t - x^{t-1}||^2,  p = P_t,
# y <= 2x + 2p.  Noise symbols: ku = kappa_u zeta^2, kw = kappa_w zeta^2, st = sigma_tilde^2, A1, B1, B0.
import sympy as sp

th, VC, Vp = sp.symbols('theta VC Vp', nonnegative=True)       # theta = Gamma L, VC = V_w C, Vp = V_w C/(C-1)
f, x, p = sp.symbols('f x p', nonnegative=True)
ku, kw, st, A1, B1, B0 = sp.symbols('ku kw st A1 B1 B0', nonnegative=True)
y = 2 * x + 2 * p
Xi = 82 * th**2 * (f + ku + y) + 6 * th**2 * st                 # L^2 * mean drift             (lemma R1)
Wt = 82 * th**2 * (2 * f + ku + kw + 2 * y) + 12 * th**2 * st   # L^2 * sum_j (w_j+u_j) drift   (lemma R1)
S = 4 * f + 4 * Xi + 2 * A1 + 3 * VC * x + 3 * Vp * p + 18 * Wt + 9 * B1   # E||Gbar||^2 + E||eps||^2 (R4a,b)
loss = sp.expand(f / 2 - Xi - 2 * Wt - th * S)                  # descent: E f^{t+1} <= E f^t - Gamma * loss
xn = sp.expand(2 * th**2 * S)                                   # x_{t+1}                       (R4)
pn = sp.expand(3 * B0 + 3 * Xi)                                 # p_{t+1}                       (R2)
coef = lambda e, v: sp.expand(e).coeff(v)
const = lambda e: sp.expand(e).subs({f: 0, x: 0, p: 0})
print('descent bracket  = c_f f - c_x x - c_p p - Noise')
cf, cx, cp = coef(loss, f), -coef(loss, x), -coef(loss, p)
Noise = -const(loss)
print('  c_f   =', sp.factor(cf))
print('  c_x   =', sp.factor(cx))
print('  c_p   =', sp.factor(cp))
print('  Noise =', sp.collect(sp.expand(Noise), [th]))
# summed recursions: Sx <= a11 Sx + a12 Sp + b1 Sf + T k1 ;  Sp <= a21 Sx + a22 Sp + b2 Sf + T k2 + p0
a11, a12, b1, k1 = coef(xn, x), coef(xn, p), coef(xn, f), const(xn)
a21, a22, b2, k2 = coef(pn, x), coef(pn, p), coef(pn, f), const(pn)
M = sp.Matrix([[1 - a11, -a12], [-a21, 1 - a22]])
Minv = M.inv()
Sf, T, p0, F0G = sp.symbols('Sf T p0 F0G', positive=True)       # F0G = (f(x^0) - f*)/Gamma
rhs = Minv * sp.Matrix([b1 * Sf + T * k1, b2 * Sf + T * k2 + p0])
eff = sp.expand(cf - (cx * Minv[0, 0] * b1 + cx * Minv[0, 1] * b2 + cp * Minv[1, 0] * b1 + cp * Minv[1, 1] * b2))
for t0 in (sp.Rational(1, 40), sp.Rational(1, 50), sp.Rational(1, 60)):
    sub = {th: t0, VC: 1, Vp: 1}
    ok = all(v >= 0 for v in Minv.subs(sub)) and (1 - a22).subs(sub) > 0
    print('theta = %s (V_w C <= 1): (I-A)^-1 >= 0: %s ; effective c_f = %.4f' % (t0, ok, float(eff.subs(sub))))
# final bound: (1/T) Sf <= [F0G + cx*rhs_x + cp*rhs_p + T*Noise] / (T * eff), leading orders in theta
t0 = sp.Rational(1, 60)
bound = (F0G + cx * rhs[0] + cp * rhs[1] + T * Noise) / T
bound = sp.expand(bound.subs(Sf, 0))                              # the Sf parts were moved into eff

# ---- final bound: (1/T) sum_t f_t <= (1/eff) * [ F0G/T + Noise + cx*rhs_x/T + cp*rhs_p/T ]   (Sf parts in eff)
fin = sp.expand(((cx * rhs[0] + cp * rhs[1]) / T).subs(Sf, 0) + Noise)   # everything except F0G/T
syms = {'A1': A1, 'B1': B1, 'B0': B0, 'ku': ku, 'kw': kw, 'st': st}
print('\nseries in theta of each coefficient in  Noise + c_x Sx/T + c_p Sp/T  (V_w C and Vp kept):')
coeffs = {}
for name, sym in list(syms.items()):
    c = sp.diff(fin, sym)
    ser = sp.series(c, th, 0, 3).removeO()
    coeffs[name] = (c, sp.expand(ser))
    print('  %-3s: %s' % (name, sp.expand(ser)))
cp0 = sp.diff(fin, p0) * T
ser0 = sp.expand(sp.series(cp0, th, 0, 3).removeO())
coeffs['p0/T'] = (cp0, ser0)
print('  p0/T: %s' % ser0)
# stated constants: series terms inflated by 25%; check exact <= stated on a grid of theta <= 1/60, VC, Vp in [0,1]
import itertools
worst = 0
for name, (c, ser) in coeffs.items():
    stated = sp.expand(sp.Rational(5, 4) * ser)
    for tv, vc, vp in itertools.product([sp.Rational(k, 600) for k in range(1, 11)], [0, sp.Rational(1, 2), 1], [0, sp.Rational(1, 2), 1]):
        ex, sv = c.subs({th: tv, VC: vc, Vp: vp}), stated.subs({th: tv, VC: vc, Vp: vp})
        if sv > 0:
            worst = max(worst, float(ex / sv))
        elif ex > 0:
            worst = float('inf')
print('max over grid of exact/stated (must be <= 1): %.4f' % worst)
print('min over theta<=1/60 of effective c_f: %.4f' % min(float(eff.subs({th: sp.Rational(k, 600), VC: 1, Vp: 1})) for k in range(1, 11)))

print('\nper-coefficient worst ratio exact / (inflation * series to theta^2), theta <= 1/60, VC,Vp in [0,1]:')
for infl in (sp.Rational(5, 4), sp.Rational(3, 2), sp.Rational(2)):
    row = []
    for name, (c, ser) in coeffs.items():
        w = 0
        for tv, vc, vp in itertools.product([sp.Rational(k, 600) for k in range(1, 11)], [0, sp.Rational(1, 2), 1], [0, sp.Rational(1, 2), 1]):
            ex, sv = c.subs({th: tv, VC: vc, Vp: vp}), (infl * ser).subs({th: tv, VC: vc, Vp: vp})
            w = max(w, float(ex / sv)) if sv > 0 else (w if ex == 0 else float('inf'))
        row.append('%s %.3f' % (name, w))
    print('  inflation %-4s: %s' % (infl, ', '.join(row)))
