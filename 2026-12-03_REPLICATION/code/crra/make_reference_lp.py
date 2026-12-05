"""Local projections on model panels for the economy with a gradually adjusting reference (crra_transition_reference.jl),
one for each adjustment speed nu, measured exactly as in make_transition_lp.py (the baseline news process: a permanent
jump in the level of technology once a year at a uniformly drawn date, annual GDP measured with an error whose variance
q is fitted to the data's projection of growth on its own shock; the panel estimator with the data's country lengths
and country fixed effects; R replications with common random numbers across nu and q). Feeds the figure and the table
of the section "A reference level that adjusts gradually" through make_reference_figures.py.

Input that is not in the repository: the fine-grid response files out/linear/F_ref_*_{x,s}_*.bin written by
crra_transition_reference_linear.jl (large binary intermediates). nu = Inf is the paper's baseline economy and must
reproduce the corresponding rows of out/data/linear/lp_model.csv (checked below).

For each economy (gamma, theta) the script reports, for each nu on the grid, the measurement-error variance q, the
projection coefficients b_h of saving on growth (h = 0..10) and the weighted distance D to the data; the nu that
minimizes D on the grid, and the minimizer of a quadratic through the three lowest grid points (in log nu); and the
half-life ln 2 / (nu + g) with which the detrended reference closes its gap to detrended average consumption.
The responses are read from the longest horizon available for each (gamma, theta, nu), and where two horizons exist
the projections are compared (out/data/linear/reference_checks.csv).
Writes out/data/linear/reference_lp.csv, reference_fits.csv and reference_checks.csv.
Usage: python3 make_reference_lp.py [R]   (R replications; the paper uses 50)"""
import numpy as np, pandas as pd, os, sys, glob, re
from scipy.optimize import minimize_scalar
from scipy.signal import fftconvolve
HERE = os.path.dirname(os.path.abspath(__file__)); LIN = os.path.join(HERE, 'out', 'linear')
LND = os.path.join(HERE, 'out', 'data', 'linear'); os.makedirs(LND, exist_ok=True)
EMP = os.path.join(HERE, '..', 'empirics')
LPg = pd.read_csv(os.path.join(EMP, 'out', 'data', 'lp_growth_on_growth.csv')); LPs = pd.read_csv(os.path.join(EMP, 'out', 'data', 'lp_saving_on_growth.csv'))
H = 10; R = int(sys.argv[1]) if len(sys.argv) > 1 else 50
PAN = pd.read_csv(os.path.join(EMP, 'out', 'data', 'panel.csv'))
LENGTHS = PAN[PAN.year >= 1950].dropna(subset=['g', 's_nat']).groupby('iso').size().to_numpy()
wg = 1 / LPg.se[1:H + 1].to_numpy() ** 2; tg = LPg.beta[1:H + 1].to_numpy()
ws = 1 / LPs.se.to_numpy() ** 2; ts = LPs.beta.to_numpy()
dist_s = lambda b: float(np.sum(ws * (b - ts) ** 2))
dist_g = lambda b: float(np.sum(wg * (b[1:] - tg) ** 2))
DT = 0.0625; T = 100; G0 = 0.02
# the half-life of the gap between the detrended reference and detrended average consumption, ln 2/(nu + g): the
# detrended reference obeys dR/dt = nu (C - R) - g R, so its gap to C closes at the rate nu + g, not nu
halflife = lambda nu: np.log(2) / (nu + G0) if np.isfinite(nu) else 0.0

# ---------------------------------------------------------------- the machinery of make_transition_lp.py, unchanged
def load_ref(ga, th, nu, T):
    tag = f"F_ref_{ga:g}-{th:g}_nu{'Inf' if np.isinf(nu) else f'{nu:g}'}_dt{DT:g}_T{T}"
    fx = glob.glob(os.path.join(LIN, f'{tag}_x_*.bin')); fs = glob.glob(os.path.join(LIN, f'{tag}_s_*.bin'))
    if not fx or not fs: return None
    nt, M = map(int, fx[0].rsplit('_', 1)[1][:-4].split('x'))
    rd = lambda f: np.fromfile(f, dtype=np.float64).reshape((M, nt)).T
    return rd(fx[0]), rd(fs[0])

def annual_from_path(x, s, k, dt, J):
    spy = int(round(1 / dt)); n = J * spy
    xs = np.r_[np.zeros(k), x][:n].reshape(J, spy).mean(1); ss = np.r_[np.zeros(k), s][:n].reshape(J, spy).mean(1)
    return np.diff(np.r_[0.0, xs]), ss

def responses(Rr, dt, J=60):
    """Level jump at the first fine step: annual growth and saving responses for each within-year offset."""
    X, S = Rr; x = X[:, 0]; s = S[:, 0]; spy = int(round(1 / dt))
    out = [annual_from_path(x, s, k, dt, J) for k in range(spy)]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])

class Panels:
    def __init__(self, rg, rs, R, seed=12345, burn=60):
        rng = np.random.default_rng(seed); spy = rg.shape[0]; self.reps = []
        for r in range(R):
            ser = []
            for L in LENGTHS:
                m = L + burn; eps = rng.standard_normal(m); k = rng.integers(0, spy, m); z = rng.standard_normal(m + 1)
                G = np.zeros(m); S = np.zeros(m)
                for kk in range(spy):
                    e = eps * (k == kk)
                    if e.any(): G += fftconvolve(e, rg[kk])[:m]; S += fftconvolve(e, rs[kk])[:m]
                ser.append((G[burn:], S[burn:], np.diff(z)[burn:]))
            self.reps.append(ser)
    def estimate(self, q):
        sq = np.sqrt(q); res = []
        for ser in self.reps:
            b = {'g': [], 's': []}
            for h in range(H + 1):
                Xa, Yg, Ys = [], [], []
                for G0, S, D in ser:
                    G = G0 + sq * D; Tn = len(G)
                    if Tn - h <= 3: continue
                    t = np.arange(2, Tn - h); X = np.column_stack([G[t], S[t - 1], S[t - 2], G[t - 1], G[t - 2]])
                    yg = G[t + h] - G[t - 1]; ys = S[t + h] - S[t - 1]
                    Xa.append(X - X.mean(0)); Yg.append(yg - yg.mean()); Ys.append(ys - ys.mean())
                X = np.vstack(Xa)
                coef = np.linalg.lstsq(X, np.column_stack([np.concatenate(Yg), np.concatenate(Ys)]), rcond=None)[0]
                b['g'].append(coef[0, 0]); b['s'].append(coef[0, 1])
            res.append({k: np.array(v) for k, v in b.items()})
        return res
    def mean(self, q):
        res = self.estimate(q); out = {}
        for y in ('g', 's'):
            A = np.array([r[y] for r in res]); out[y] = A.mean(0); out[y + '_mcse'] = A.std(0, ddof=1) / np.sqrt(len(A))
        return out

def fit_q_panel(P):
    f = lambda lq: dist_g(P.mean(np.exp(lq))['g'])
    r = minimize_scalar(f, bounds=(np.log(1e-4), np.log(1.0)), method='bounded', options=dict(xatol=1e-3))
    return float(np.exp(r.x)), float(r.fun)

# ---------------------------------------------------------------- the grid of nu, from the files present
# the horizon: the responses to the slowest adjustment speeds were computed on a 200-year horizon, so that the
# reference has returned to its steady state within it; when a (gamma, theta, nu) exists at both horizons the longer
# one is used and the two are compared (they should agree, since the responses have died out within 100 years)
files = glob.glob(os.path.join(LIN, f'F_ref_*_dt{DT:g}_T*_s_*.bin'))
allf = sorted({(float(m.group(1)), float(m.group(2)), float(m.group(3)), int(m.group(4))) for f in files
               for m in [re.search(r'F_ref_([\d.]+)-([\d.]+)_nu([\d.]+|Inf)_dt[\d.]+_T(\d+)_', os.path.basename(f))] if m})
if not allf: raise SystemExit(f'no F_ref_*.bin files in {LIN}: run crra_transition_reference_linear.jl first.')
TOF = {}
for ga, th, nu, Tn in allf: TOF[(ga, th, nu)] = max(Tn, TOF.get((ga, th, nu), 0))
grid = sorted(TOF)
both = [(ga, th, nu) for ga, th, nu in grid if sum(1 for a in allf if a[:3] == (ga, th, nu)) > 1]
LM = pd.read_csv(os.path.join(LND, 'lp_model.csv')) if os.path.exists(os.path.join(LND, 'lp_model.csv')) else None
rows, fits, checks = [], [], []
for ga, th in sorted({(g, t) for g, t, _ in grid}):
    nus = sorted({n for g, t, n in grid if (g, t) == (ga, th)}, reverse=True)
    for nu in nus:
        Tn = TOF[(ga, th, nu)]; Rr = load_ref(ga, th, nu, Tn); rj = responses(Rr, DT)
        P = Panels(*rj, R); q, fq = fit_q_panel(P); b = P.mean(q)
        D = dist_s(b['s'])
        for h in range(H + 1):
            rows.append(dict(gamma=ga, theta=th, nu=nu, halflife=halflife(nu), q=q, h=h,
                             b_saving=b['s'][h], b_growth=b['g'][h], mcse_saving=b['s_mcse'][h], mcse_growth=b['g_mcse'][h], T=Tn))
        fits.append(dict(gamma=ga, theta=th, nu=nu, halflife=halflife(nu), q=q, T=Tn,
                         objective_growth=fq, D=D, b0=b['s'][0], b1=b['s'][1], b10=b['s'][10]))
        note = f'  [T = {Tn}]'
        if (ga, th, nu) in both:
            To = min(a[3] for a in allf if a[:3] == (ga, th, nu)); bo = Panels(*responses(load_ref(ga, th, nu, To), DT), R).mean(q)
            note += f' [check T={To} vs T={Tn}: max |diff| in b_saving = {np.max(np.abs(bo["s"] - b["s"])):.2e}]'
            checks.append(dict(gamma=ga, theta=th, nu=nu, T_short=To, T_long=Tn, max_abs_diff_b_saving=float(np.max(np.abs(bo["s"] - b["s"])))))
        if np.isinf(nu) and LM is not None:    # the baseline: must reproduce lp_model.csv
            d = LM[(LM.gamma == ga) & (LM.theta == th) & (LM.process == 'jump_me') & (LM.estimator == 'panel')
                   & (LM.keepingup == 'on') & (LM.dt == DT)].sort_values('h')
            if len(d) == H + 1:
                note = f'  [check against lp_model.csv: max |diff| = {np.max(np.abs(d.b_saving.to_numpy() - b["s"])):.2e}, q {d.q.iloc[0]:.4f} vs {q:.4f}]'
        print(f'gamma={ga:g} theta={th:g} nu={nu:g}: q = {q:.4f}, D = {D:.1f}, b0 = {b["s"][0]:.3f}, b1 = {b["s"][1]:.3f}, b10 = {b["s"][10]:.3f}{note}', flush=True)
F = pd.DataFrame(fits); Lr = pd.DataFrame(rows)
# the minimizer on the grid, and the quadratic interpolation in log nu through the three lowest finite points
best = []
for (ga, th), d in F.groupby(['gamma', 'theta']):
    f = d[np.isfinite(d.nu)].sort_values('nu'); i = int(np.argmin(f.D.to_numpy()))
    rec = dict(gamma=ga, theta=th, nu_grid=f.nu.iloc[i], D_grid=f.D.iloc[i], D_inf=float(d[np.isinf(d.nu)].D.iloc[0]) if np.isinf(d.nu).any() else np.nan)
    if 0 < i < len(f) - 1:
        x = np.log(f.nu.to_numpy()[i - 1:i + 2]); y = f.D.to_numpy()[i - 1:i + 2]
        c = np.polyfit(x, y, 2); xs = -c[1] / (2 * c[0]) if c[0] > 0 else x[1]
        rec.update(nu_quad=float(np.exp(xs)), D_quad=float(np.polyval(c, xs)))
    else:
        rec.update(nu_quad=rec['nu_grid'], D_quad=rec['D_grid'])
    rec['halflife_quad'] = halflife(rec['nu_quad']); best.append(rec)
B = pd.DataFrame(best)
Lr.to_csv(os.path.join(LND, 'reference_lp.csv'), index=False)
F.merge(B, on=['gamma', 'theta']).to_csv(os.path.join(LND, 'reference_fits.csv'), index=False)
pd.DataFrame(checks).to_csv(os.path.join(LND, 'reference_checks.csv'), index=False)
pd.set_option('display.width', 250)
print(F.round(4).to_string()); print(B.round(4).to_string())
print(Lr.pivot_table(index=['gamma', 'theta', 'nu'], columns='h', values='b_saving').round(3).to_string())
print('max MC s.e. (saving):', Lr.mcse_saving.max())
