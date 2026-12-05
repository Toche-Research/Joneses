"""Check kept for the record; no table or figure comes from it.
Weil (1993) hybrid preferences in continuous time WITH a borrowing limit a >= 0
(Joneses units: wealth in units of average consumption, detrended return rh = r - g, two income states).

HJB  0 = max_c f(c, V) + V_a (rh a + y_z - c) + (lam/b)(1 - exp(-b (V(a,z') - V(a,z)))),
     f(c, V) = rho/(1 - s) (c^{1-s} V^s - V),   FOC  c = V (rho/V_a)^{1/s}.
Solved by an implicit upwind scheme (Achdou et al. 2022) on a quadratic grid up to AMAX, with f and the jump term
linearized around the previous iterate (Newton-like; at the closed form f_V = -rh, so the scheme is stable).
At a = 0 the backward difference is replaced by the state-constraint value (zero drift, c = y_z); at AMAX the forward
slope is the closed-form slope phi.

Reports, for Gamma = rho - rh > 0:
 1. the gap between the constrained consumption rule and the closed form m (a + h_z), and its decay with wealth
    (is the closed form 'asymptotically exact at the top'?);
 2. the stationary distribution (Kolmogorov forward equation with the TRUE switching rate lam): its upper end,
    against the closed-form fixed point a_top = s (y_high - m h_high)/Gamma, and the mass near the limit.
Small grids only (shared CPU)."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import fsolve

rh, rho, lam = 0.02, 0.05, 0.10
y = np.array([1 - 1/6, 1 + 1/6])
G = rho - rh


def closed_form(s, b):
    m = rh + G/s
    phi = np.exp((s*np.log(m) - np.log(rho))/(s - 1))
    A = b*phi
    eq = lambda h: [rh*h[0] - y[0] - lam/A*(1 - np.exp(-A*(h[1] - h[0]))),
                    rh*h[1] - y[1] - lam/A*(1 - np.exp(-A*(h[0] - h[1])))]
    return m, phi, fsolve(eq, y/rh, xtol=1e-12)


def solve(s, b, amax=3000.0, n=900, dt=50.0, maxit=3000, tol=1e-11):
    m, phi, h = closed_form(s, b)
    a = amax*np.linspace(0, 1, n)**2
    da = np.diff(a)
    V = np.maximum(phi*(a[:, None] + h[None, :]), 1e-8)   # initial guess: closed form
    for it in range(maxit):
        Vf = np.empty_like(V); Vb = np.empty_like(V)
        Vf[:-1] = (V[1:] - V[:-1])/da[:, None]; Vf[-1] = phi
        Vb[1:] = (V[1:] - V[:-1])/da[:, None]
        Vb[0] = rho*V[0]**s*y**(-s)                     # c = y at a = 0 (zero drift)
        Vf = np.maximum(Vf, 1e-12); Vb = np.maximum(Vb, 1e-12)
        cf = V*(rho/Vf)**(1/s); cb = V*(rho/Vb)**(1/s)
        sf = rh*a[:, None] + y - cf; sb = rh*a[:, None] + y - cb
        If = sf > 0; Ib = (sb < 0) & ~If; I0 = ~If & ~Ib
        sf[-1] = np.minimum(sf[-1], 0.0)                 # no flow out at the top
        If[-1] = False
        c = np.where(If, cf, np.where(Ib, cb, rh*a[:, None] + y))
        drift = rh*a[:, None] + y - c
        f = rho/(1 - s)*(c**(1 - s)*V**s - V)
        fV = rho/(1 - s)*(s*c**(1 - s)*V**(s - 1) - 1)
        D = V[:, ::-1] - V
        J = lam/b*(1 - np.exp(-b*D)); JD = lam*np.exp(-b*D)
        # generator of the drift (upwind), per state
        blocks = []
        for z in range(2):
            up = np.zeros(n); lo = np.zeros(n)
            mu = np.where(If[:, z], drift[:, z], 0.0); md = np.where(Ib[:, z], drift[:, z], 0.0)
            up[:-1] = mu[:-1]/da; lo[1:] = -md[1:]/da
            dg = -up - lo
            blocks.append(sp.diags([dg, up[:-1], lo[1:]], [0, 1, -1], format="csr"))
        Adrift = sp.block_diag(blocks, format="csr")
        Sw = sp.bmat([[None, sp.eye(n)], [sp.eye(n), None]], format="csr")
        jd = JD.T.ravel()
        Ajump = sp.diags(-jd) + sp.diags(jd) @ Sw
        v = V.T.ravel()
        rhs = v/dt + (f - fV*V + J - JD*D).T.ravel()
        M = sp.diags(1/dt - fV.T.ravel()) - Adrift - Ajump
        vnew = spla.spsolve(M.tocsc(), rhs)
        err = np.max(np.abs(vnew - v))
        V = vnew.reshape(2, n).T
        if err < tol:
            break
    # stationary distribution with the true switching rate lam
    Gen = Adrift + lam*(Sw - sp.eye(2*n))
    w = np.concatenate([np.diff(a, prepend=0)[:1]*0 + da[0]/2, (a[2:] - a[:-2])/2, [da[-1]/2]])
    W = np.concatenate([w, w])
    B = (Gen.T @ sp.diags(W)).tolil()                    # density g: Gen^T (W g) = 0
    B[0, :] = W; rhsg = np.zeros(2*n); rhsg[0] = 1.0
    g = spla.spsolve(B.tocsc(), rhsg)
    mass = (W*g).reshape(2, n).T
    return dict(a=a, c=c, drift=drift, mass=mass, it=it, err=err, m=m, phi=phi, h=h)


for s, b in ((2.0, 5.0), (2.0, 40.0), (5.0, 40.0)):
    R = solve(s, b)
    a, c, m, h = R["a"], R["c"], R["m"], R["h"]
    lin = m*(a[:, None] + h[None, :])
    atop = s*(y[1] - m*h[1])/G
    print(f"sigma = {s}, beta = {b}: m = {m:.4f}, phi = {R['phi']:.4f}, beta*phi = {b*R['phi']:.3f}, "
          f"h = {h.round(2)}, iterations {R['it']}, last change {R['err']:.1e}")
    print(f"   closed-form drift intercepts y - m h = {(y - m*h).round(4)}, closed-form top a_top = {atop:.2f}")
    for aq in (0, 1, 5, 20, 50, 100, 300, 1000, 2000):
        k = np.searchsorted(a, aq)
        gap = lin[k] - c[k]
        print(f"   a = {a[k]:8.2f}: c = {c[k].round(4)}  linear - c = {gap.round(5)}  rel. gap {(gap/c[k]).round(5)}")
    mtot = R["mass"].sum(1); cm = np.cumsum(mtot)
    q = lambda p: a[np.searchsorted(cm, p)]
    print(f"   stationary: mass at a=0 {mtot[0]:.3f}; p50 {q(0.5):.2f}, p99 {q(0.99):.2f}, p99.9 {q(0.999):.2f}, "
          f"max a with mass > 1e-10: {a[mtot > 1e-10].max():.2f}")
    k99 = np.searchsorted(cm, 0.99)
    print(f"   at p99: rel. gap to closed form {((lin[k99] - c[k99])/c[k99]).round(4)}, local slope of c "
          f"{((c[k99+1] - c[k99-1])/(a[k99+1] - a[k99-1])).round(4)} vs m = {m:.4f}")
