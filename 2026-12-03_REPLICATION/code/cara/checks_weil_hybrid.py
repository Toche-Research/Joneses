"""Check kept for the record; no table or figure comes from it.
Numerical check of the closed form with Weil (1993) hybrid preferences in continuous time, in the units of the
Joneses paper (relative consumption x = c/C, wealth in units of average consumption, detrended return rhat = r - g).

Preferences: recursive, isoelastic over time (elasticity of substitution 1/sigma; normalized Duffie-Epstein aggregator
f(c, V) = rho/(1 - sigma) * (c^(1-sigma) V^sigma - V), V in consumption units) and exponential over risk (certainty
equivalent -(1/beta) log E exp(-beta V')): with two income states switching at rate lambda the HJB is
    0 = max_c f(c, V) + V_a (rhat a + y_z - c) + (lambda/beta) (1 - exp(-beta (V(a, z') - V(a, z)))).
Guess V = phi (a + h_z), c = m (a + h_z). Then
    m = rhat + (rho - rhat)/sigma,        phi = (m^sigma/rho)^(1/(sigma - 1)),
    rhat h_z = y_z + (lambda/(beta phi)) (1 - exp(-beta phi (h_z' - h_z)))   (certainty-equivalent human wealth).
The script solves for h_z and evaluates the first-order condition and the HJB residual at several wealth levels."""
import numpy as np
from scipy.optimize import fsolve
rh, rho, s, b, lam, y = 0.03, 0.05, 2.5, 3.0, 0.3, np.array([0.8, 1.2])
m = rh + (rho - rh)/s
phi = (m**s/rho)**(1/(s - 1))
eq = lambda h: [rh*h[0] - y[0] - lam/(b*phi)*(1 - np.exp(-b*phi*(h[1] - h[0]))),
                rh*h[1] - y[1] - lam/(b*phi)*(1 - np.exp(-b*phi*(h[0] - h[1])))]
h = fsolve(eq, y/rh)
print("m =", m, " phi =", phi, " h =", h, " y/rhat =", y/rh)
for a in (-5.0, 0.0, 3.0, 40.0):
    for z in (0, 1):
        X = a + h[z]; c = m*X; V = phi*X
        f = rho/(1 - s)*(c**(1 - s)*V**s - V)
        foc = rho*c**(-s)*V**s - phi
        hjb = f + phi*(rh*a + y[z] - c) + lam/b*(1 - np.exp(-b*phi*(h[1 - z] - h[z])))
        print(f"a = {a:5.1f}, state {z}: first-order condition {foc:.1e}, HJB residual {hjb:.1e}")
