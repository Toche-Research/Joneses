"""Check kept for the record; no table, figure or number of the paper comes from
it. Saving rates across wealth in the Joneses economy, exponential (relative CARA,
time-additive) vs isoelastic (relative CRRA) preferences, on a balanced growth path.

Notation: C_t average consumption, growing at g; k wealth in levels, a = k/C (detrended); labor income w z = y_z C;
x = c/C. Detrended budget  da/dt = (r - g) a + y_z - x.

Two accountings (Fagereng, Holm, Moll, Natvik 2025, eqs. 7-8):
 * LEVELS / one-sector (asset price constant, return r is all income, as in the note's Cobb-Douglas economy):
      s = dk/dt = r k + w z - c = C [r a + y - x],   rate s/(r k + w z) = (r a + y - x)/(r a + y).
   This is FHMN's NET saving if the asset price is constant (bond or capital with price 1).
 * BGP Lucas-tree mapping (asset price grows at g: return r = dividend yield (r - g) + capital gain g):
      net saving   = (r - g) k + w z - c = C da/dt,        net rate   = (r̂ a + y - x)/(r̂ a + y);
      gross saving = r k + w z - c (as above),             gross rate = (r a + y - x)/(r a + y).

Policies at the top (unconstrained):
 * exponential, ARA eta in x:  x = r̂ (a + h_z) + Gamma/(eta r̂), h_z certainty-equivalent human wealth;
 * isoelastic, curvature gamma: x -> (r̂ + Gamma/gamma)(a + h_z) (perfect-foresight slope; precaution ignored).
Asymptotes as a -> inf: levels/gross rate -> g/r (exponential) and (g - Gamma/gamma)/r (isoelastic);
net (BGP mapping) rate -> 0 (exponential) and -Gamma/(gamma r̂) (isoelastic).
Numbers: GE values of the note's exponential economy with g = 0.02, phi = 0 (out/data/cara_wealth_distribution_80_na4000
_phi0.csv: r = 0.039671, Phi = 0.030329) and K/C, w/C from out/data/cara_constrained.csv. The isoelastic rows reuse the same
r and Gamma for illustration only (in its own GE r would differ)."""
import numpy as np
from scipy.optimize import fsolve

g, r, Gam = 0.02, 0.039671, 0.030329
rh = r - g
eta, lam, al = 20.0, 0.10, 1/3
K, C = 7.16470, 1.42629
ybar = (1 - al)*K**al/C
y = ybar*np.array([1 - 1/6, 1 + 1/6])
A = eta*rh
eq = lambda h: [rh*h[0] - y[0] - lam/A*(1 - np.exp(-A*(h[1] - h[0]))),
                rh*h[1] - y[1] - lam/A*(1 - np.exp(-A*(h[0] - h[1])))]
h = fsolve(eq, y/rh)
d = y - rh*h - Gam/(eta*rh)
print(f"r = {r}, g = {g}, r-g = {rh:.4f}, Gamma = {Gam}, y = {y.round(3)}, K/C = {K/C:.2f}")
print(f"exponential: detrended saving da/dt at the top = {d.round(4)} (state mean {d.mean():.4f}; "
      f"independent of a)")

def rates(x, a, yy):
    return (r*a + yy - x)/(r*a + yy), (rh*a + yy - x)/(rh*a + yy)

print("\n  a/C-units | exponential: levels(gross)  net(BGP) | isoelastic g=2: levels(gross) net | g=5: levels net")
for a in (2.0, 5.0, 20.0, 100.0, 1000.0, 1e6):
    yy = y.mean(); hh = h.mean()
    xe = rh*(a + hh) + Gam/(eta*rh)
    out = [*rates(xe, a, yy)]
    for gam in (2.0, 5.0):
        xi = (rh + Gam/gam)*(a + yy/rh)
        out += [*rates(xi, a, yy)]
    print(f"  {a:9.0f} | " + "  ".join(f"{v:+.3f}" for v in out))
print(f"\nasymptotes: exponential levels g/r = {g/r:.3f}, net 0;  isoelastic levels (g - Gamma/gamma)/r = "
      f"{(g - Gam/2)/r:.3f} (gamma 2), {(g - Gam/5)/r:.3f} (gamma 5); net -Gamma/(gamma r̂) = {-Gam/2/rh:.3f}, "
      f"{-Gam/5/rh:.3f}")
