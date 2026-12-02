# Analytic version of the 'synthesis' step of Theorem 1 (replaces the numerical grid check).
# Every step below is a simple inequality valid for ALL theta <= theta0 = 1/60 and V_w C <= 1 (so V' <= 1):
#   (a) higher powers are bounded by lower ones:  theta^k <= theta0^(k-j) theta^j ;
#   (b) the summed 2x2 recursion is solved by explicit elimination with explicit denominators;
#   (c) the Sum f coefficient is decreasing in theta, so its value at theta0 is a lower bound.
# Exact rational arithmetic; the end checks that the analytic constants dominate the exact coefficients.
from fractions import Fraction as Fr
import sympy as sp

t0 = Fr(1, 60)
# lemma constants (R1-R5), as in constants.py
c1, c2 = 82, 6
# recursion coefficients:  x_{t+1} <= 2 th^2 S_t,  S_t <= (4+3280 th^2) f + (6560 th^2 + 3 VC) x + (6560 th^2 + 3 V') p + cS
#                          p_{t+1} <= 3 B0 + 246 th^2 f + 492 th^2 (x+p) + 246 th^2 ku + 18 th^2 st
beta = 2 * (6560 * t0**2 + 3)          # beta(theta) <= beta * theta^2   (x-recursion, VC, V' <= 1)
gam = Fr(492)                          # gamma(theta) = 492 theta^2      (p-recursion)
bt, gt = beta * t0**2, gam * t0**2     # their values at theta0
Dp = (1 - gt) - gt * bt / (1 - bt)     # denominator after eliminating Sx
k_p_a2 = 1 / Dp                        # Sp <= k_p_a2 * a2 + k_p_a1 * theta^2 * a1
k_p_a1 = gam / (Dp * (1 - bt))
k_x_a1 = (1 + beta * k_p_a1 * t0**4) / (1 - bt)   # Sx <= k_x_a1 * a1 + k_x_a2 * theta^2 * a2
k_x_a2 = beta * k_p_a2 / (1 - bt)
print('elimination:  Sp <= %.4f a2 + %.2f th^2 a1 ;  Sx <= %.4f a1 + %.2f th^2 a2' % (k_p_a2, k_p_a1, k_x_a1, k_x_a2))
# c_X <= th (3 VC + cA th),  c_P <= th (3 V' + cA th)  with cA >= 820 + 6560 theta0
cA = 820 + 6560 * t0
print('c_X <= th (3 VC + %.2f th),  c_P <= th (3 V\' + %.2f th)' % (cA, cA))
# a2 = P0 + 3T B0 + 246 th^2 Sf + T(246 th^2 ku + 18 th^2 st);  a1 = af th^2 Sf + 2 th^2 T cS,  af >= 2(4+3280 theta0^2)
af = 2 * (4 + 3280 * t0**2)
# coefficient multiplying a2 in c_X Sx + c_P Sp:  th [ 3 V' k_p_a2 + th (cA k_p_a2 + 3 VC k_x_a2 th + cA k_x_a2 th^2) ]
A2_Vp = 3 * k_p_a2
A2_th = cA * k_p_a2 + 3 * k_x_a2 * t0 + cA * k_x_a2 * t0**2
# coefficient multiplying a1:  th [ 3 VC k_x_a1 + th (cA k_x_a1 + 3 V' k_p_a1 th + cA k_p_a1 th^2) ]
A1_VC = 3 * k_x_a1
A1_th = cA * k_x_a1 + 3 * k_p_a1 * t0 + cA * k_p_a1 * t0**2
print('c_X Sx + c_P Sp <= th(%.3f V\' + %.1f th) a2 + th(%.4f VC + %.1f th) a1' % (A2_Vp, A2_th, A1_VC, A1_th))
# Sum f coefficient (lower bound at theta0, VC = V' = 1)
cf0 = Fr(1, 2) - 4 * t0 - 410 * t0**2 - 3280 * t0**3
sub = t0 * (A1_VC + A1_th * t0) * af * t0**2 + t0 * (A2_Vp + A2_th * t0) * 246 * t0**2
eff = cf0 - sub
print('effective Sum f coefficient >= %.4f  (c_f %.4f minus %.4f)' % (eff, cf0, sub))
inv = 1 / eff
# collect the constant (per round) terms;   Noise <= th(2A1+9B1) + th^2[(246+1804 t0)ku + (164+1476 t0)kw + (30+240 t0)st]
first = {'A1': 2, 'B1': 9, "V'B0": 3 * A2_Vp}                       # coefficients of theta
second = {'B0': 3 * A2_th,
          'ku': 246 + 1804 * t0 + 246 * (A2_Vp * t0 + A2_th * t0**2),  # noise + a2's 246 th^2 ku part
          'kw': 164 + 1476 * t0,
          'st': 30 + 240 * t0 + 18 * (A2_Vp * t0 + A2_th * t0**2)}
# a1's constant part 2 th^2 T cS, times th(A1_VC + A1_th th) <= th^2 * 2 (A1_VC t0 + A1_th t0^2) * cS
k_cs = 2 * (A1_VC * t0 + A1_th * t0**2)
second['A1'] = 2 * k_cs; second['B1'] = 9 * k_cs
second['ku'] += k_cs * 1804 * t0**2; second['kw'] += k_cs * 1476 * t0**2; second['st'] += k_cs * 240 * t0**2
init = {"V'": A2_Vp, 'th': A2_th}
print('\nper-round terms before the factor 1/eff = %.4f:' % inv)
print('  theta   * [' + ', '.join('%s %.3f' % (k, v) for k, v in first.items()) + ']')
print('  theta^2 * [' + ', '.join('%s %.2f' % (k, v) for k, v in second.items()) + ']')
print('  P0/T * theta * [V\' %.3f, theta %.1f]' % (init["V'"], init['th']))
# fold the theta^2 A1, B1 terms into the first-order ones (theta^2 <= theta0 * theta), and B0 >= ku-part
fA1 = inv * (first['A1'] + second['A1'] * t0)
fB1 = inv * (first['B1'] + second['B1'] * t0)
fVB0 = inv * first["V'B0"]
C1 = max(fA1, fB1, fVB0)
C2 = inv * max(second['B0'] + second['ku'], second['kw'], second['st'])
C3 = inv * max(init["V'"], init['th'])
print('\nfinal: (1/T) sum E||grad f||^2 <= %.3f F0/(Gamma T) + %.2f theta Phi1 + %.0f theta^2 Phi2 + %.0f theta (theta+V\') P0/T'
      % (inv, C1, C2, C3))
print('  (A1 %.2f, B1 %.2f, V\'B0 %.2f inside Phi1)' % (fA1, fB1, fVB0))

# ---- sanity check against the exact rational-function coefficients (from constants.py's construction)
th, VC, Vp = sp.symbols('theta VC Vp', nonnegative=True)
f, x, p = sp.symbols('f x p', nonnegative=True)
ku, kw, st, A1, B1, B0 = sp.symbols('ku kw st A1 B1 B0', nonnegative=True)
y = 2 * x + 2 * p
Xi = 82 * th**2 * (f + ku + y) + 6 * th**2 * st
Wt = 82 * th**2 * (2 * f + ku + kw + 2 * y) + 12 * th**2 * st
S = 4 * f + 4 * Xi + 2 * A1 + 3 * VC * x + 3 * Vp * p + 18 * Wt + 9 * B1
loss = sp.expand(f / 2 - Xi - 2 * Wt - th * S)
xn, pn = sp.expand(2 * th**2 * S), sp.expand(3 * B0 + 3 * Xi)
co = lambda e, v: sp.expand(e).coeff(v)
cst = lambda e: sp.expand(e).subs({f: 0, x: 0, p: 0})
cf, cx, cp, Noise = co(loss, f), -co(loss, x), -co(loss, p), -cst(loss)
M = sp.Matrix([[1 - co(xn, x), -co(xn, p)], [-co(pn, x), 1 - co(pn, p)]]).inv()
T, p0 = sp.symbols('T p0', positive=True)
rhs = M * sp.Matrix([T * cst(xn), T * cst(pn) + p0])
effx = cf - (cx * M[0, 0] * co(xn, f) + cx * M[0, 1] * co(pn, f) + cp * M[1, 0] * co(xn, f) + cp * M[1, 1] * co(pn, f))
fin = sp.expand((cx * rhs[0] + cp * rhs[1]) / T + Noise)
stated = {A1: C1 * th, B1: C1 * th, B0: C1 * Vp * th + C2 * th**2, ku: C2 * th**2, kw: C2 * th**2, st: C2 * th**2}
worst = 0.0
for k in range(1, 13):
    tv = sp.Rational(k, 720)
    for vc in (0, sp.Rational(1, 3), 1):
        for vp in (0, sp.Rational(1, 9), sp.Rational(1, 2), 1):
            sb = {th: tv, VC: vc, Vp: vp}
            e = effx.subs(sb)
            for sym, stc in stated.items():
                ex = sp.diff(fin, sym).subs(sb) / e
                sv = stc.subs(sb)
                if ex > 0:
                    worst = max(worst, float(ex / sv) if sv > 0 else float('inf'))
            ex0 = (sp.diff(fin, p0) * T).subs(sb) / e
            sv0 = C3 * tv * (tv + vp)
            if ex0 > 0:
                worst = max(worst, float(ex0 / sv0) if sv0 > 0 else float('inf'))
print('sanity: max over a grid of exact coefficient / stated constant = %.3f (must be <= 1)' % worst)
