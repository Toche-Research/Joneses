"""Check kept for the record; they support the discussion of recursive
preferences and no table or figure comes from them. Checks of the Weil (1993) hybrid closed form in continuous time, Joneses units
(relative consumption, wealth in units of average consumption, detrended return rh = r - g, two income states).

Checks
 (a) Continuous-time limit. Discrete Kreps-Porteus recursion with period dt:
        V_t = [ (1 - e^{-rho dt}) c^{1-s} dt/dt ... ]  precisely  V^{1-s} = (1-e^{-rho dt}) c^{1-s} + e^{-rho dt} CE^{1-s},
        CE = -(1/b) log E exp(-b V_{t+dt}),  switch probability 1 - e^{-lam dt},  a' = a + (rh a + y - c) dt.
     Evaluated at the claimed closed form, the one-step residual (RHS - V)/dt must vanish as dt -> 0 (O(dt));
     with the jump term replaced by risk-neutral lam (V' - V) the residual does not vanish (sanity check).
 (b) Algebra: FOC and HJB residuals of the closed form for several sigma (including sigma < 1).
 (c) sigma -> infinity. Plain limit: m -> rh, phi -> rh, c -> rh (a + h_inf) (Leontief aggregator, no tilt).
     Time-additive CARA, u = -exp(-alpha c)/alpha, has c = rh (a + htil_z) + Gamma/(alpha rh), with
        rh htil_z = y_z + (lam/(alpha rh)) (1 - exp(-alpha rh (htil_z' - htil_z))).
     Claim tested here: it is the limit sigma -> infinity with beta = alpha and the consumption origin shifted by
     cbar = sigma/alpha (household also endowed with cbar/rh, which finances cbar); consumption above cbar converges.
 (d) Drift of wealth under the linear rule: da/dt = -(Gamma/sigma) a + (y_z - m h_z).
"""
import numpy as np
from scipy.optimize import fsolve

rh, rho, lam = 0.02, 0.05, 0.10
y = np.array([1 - 1/6, 1 + 1/6])
G = rho - rh


def closed_form(s, b):
    m = rh + (rho - rh)/s
    phi = np.exp((s*np.log(m) - np.log(rho))/(s - 1))   # logs: m**s underflows for large s
    A = b*phi
    eq = lambda h: [rh*h[0] - y[0] - lam/A*(1 - np.exp(-A*(h[1] - h[0]))),
                    rh*h[1] - y[1] - lam/A*(1 - np.exp(-A*(h[0] - h[1])))]
    h = fsolve(eq, y/rh, xtol=1e-13)
    return m, phi, h


def onestep(s, b, m, phi, h, a, z, dt, riskneutral=False):
    """Residual (RHS - V)/dt of the discrete recursion at the closed form."""
    X = a + h[z]; c = m*X; V = phi*X
    a1 = a + (rh*a + y[z] - c)*dt
    Vs, Vo = phi*(a1 + h[z]), phi*(a1 + h[1 - z])
    p = 1 - np.exp(-lam*dt)
    if riskneutral:
        CE = (1 - p)*Vs + p*Vo
    else:
        CE = -np.log((1 - p)*np.exp(-b*Vs) + p*np.exp(-b*Vo))/b
    W = ((1 - np.exp(-rho*dt))*c**(1 - s) + np.exp(-rho*dt)*CE**(1 - s))**(1/(1 - s))
    return (W - V)/dt


print("(a) one-step residual / dt at the closed form, sigma = 2.5, beta = 3, a = 10, low state")
s, b = 2.5, 3.0
m, phi, h = closed_form(s, b)
for dt in (1e-1, 1e-2, 1e-3, 1e-4):
    print(f"   dt = {dt:7.0e}: exponential CE {onestep(s, b, m, phi, h, 10.0, 0, dt):+.3e}   "
          f"risk-neutral CE {onestep(s, b, m, phi, h, 10.0, 0, dt, True):+.3e}")

print("(b) FOC and HJB residuals (max over a in {-h_low/2, 0, 10, 1e3}, both states)")
for s in (0.5, 0.9, 1.5, 2.5, 10.0):
    m, phi, h = closed_form(s, 3.0)
    res = []
    for a in (-h[0]/2, 0.0, 10.0, 1e3):
        for z in (0, 1):
            X = a + h[z]; c = m*X; V = phi*X
            f = rho/(1 - s)*(c**(1 - s)*V**s - V)
            res += [abs(rho*c**(-s)*V**s - phi),
                    abs(f + phi*(rh*a + y[z] - c) + lam/3.0*(1 - np.exp(-3.0*phi*(h[1 - z] - h[z]))))]
    print(f"   sigma = {s:4.1f}: m = {m:.5f}, phi = {phi:.5f}, max residual {max(res):.1e}")

print("(c) sigma -> infinity, alpha = beta = 2, a = 5, low state")
al = 2.0
eq = lambda h: [rh*h[0] - y[0] - lam/(al*rh)*(1 - np.exp(-al*rh*(h[1] - h[0]))),
                rh*h[1] - y[1] - lam/(al*rh)*(1 - np.exp(-al*rh*(h[0] - h[1])))]
ht = fsolve(eq, y/rh, xtol=1e-13)
a = 5.0
c_cara = rh*(a + ht[0]) + G/(al*rh)
print(f"   time-additive CARA: c = {c_cara:.6f} (of which tilt Gamma/(alpha rh) = {G/(al*rh):.4f})")
for s in (10.0, 100.0, 1e3, 1e4, 1e5):
    m, phi, h = closed_form(s, al)
    plain = m*(a + h[0])
    cbar = s/al
    shifted = m*(a + cbar/rh + h[0]) - cbar
    print(f"   sigma = {s:7.0f}: plain c = {plain:.6f}   shifted c - cbar = {shifted:.6f}   phi = {phi:.5f}")

print("(d) drift under the linear rule, sigma = 2.5: da/dt + (Gamma/sigma) a should equal y_z - m h_z")
m, phi, h = closed_form(2.5, 3.0)
for a in (0.0, 50.0, 500.0):
    for z in (0, 1):
        d = rh*a + y[z] - m*(a + h[z])
        print(f"   a = {a:5.0f} z = {z}: {d + G/2.5*a:+.6f} vs {y[z] - m*h[z]:+.6f}")
