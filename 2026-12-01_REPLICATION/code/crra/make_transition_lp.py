"""Model and data impulse responses measured the same way: the local projections of the paper run on model annual data,
with the data's estimator (panels of the data's country lengths, country fixed effects). Feeds Figure 3 and the two
transition tables of the Online Appendix through make_transition_figures.py.

Input that is not in the repository. The fine-grid response files out/linear/F_*_{x,s}_*.bin are produced by
crra_transition_linear.jl and are not distributed (they are large binary intermediates). Without them load() returns
None, every economy is skipped and the script writes empty outputs, so crra_transition_linear.jl must be run first.

News process (baseline). Once a year, at a date drawn uniformly within the year, households learn of a permanent change
in the level of technology (a jump, of size eps ~ iid N(0,1) points). The economy responds to first order
(crra_transition_linear.jl: fine-grid paths of log GDP and of the national saving rate after news of a one-point level
impulse at each fine time step, announced at t = 0; news arriving at t_k gives the same response shifted by k steps).
Annual data are annual averages of the fine-grid paths. Annual log GDP is measured with an iid error of variance q (per
unit variance of the news), which enters measured growth as u_t - u_{t-1}; the saving rate is measured without error.
q is the only free parameter: it is chosen, for each economy, so that the model's local projection of growth on its own
shock (panel estimator, h = 1..10, weights 1/se^2 of the data) matches the data's. Checks: the unfitted level jump
(q = 0), and the two-parameter shape of the first revision (jump 1 - w, then w l exp(-l s)), fitted to the population
growth projection.

Estimators. 'panel': for each of R replications, one independent model series per country with the lengths of the data
sample (countries with national saving and growth from 1950: 193 countries, mean length 51 years), and the projection
    y_{i,t+h} - y_{i,t-1} = a_i + b_h g_{i,t} + c1 s_{i,t-1} + c2 s_{i,t-2} + d1 g_{i,t-1} + d2 g_{i,t-2} + e
estimated by within-country OLS on the same observations as in the data (year effects are irrelevant: the model
countries are independent); reported: the mean over replications and its Monte Carlo standard error. 'population': the
same projection on one infinitely long series (exact autocovariances).
Distance: D = sum_{h=0..10} (b_h^model - b_h^data)^2 / se_h^2 for the saving projection, a descriptive distance (the
horizons are correlated), not a test statistic.

Time step: dt = 1/16 (headline); population values also at dt = 1/8 and Richardson-extrapolated.
Also: the deterministic timing experiment (path of experiment (b) of crra_transition.jl announced tau years before
data-year 0). Writes out/data/linear/{lp_model,fits,tau_sensitivity}.csv. Usage: python3 make_transition_lp.py [R]"""
import numpy as np, pandas as pd, os, sys, glob, itertools
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import fftconvolve
HERE = os.path.dirname(os.path.abspath(__file__)); LIN = os.path.join(HERE, 'out', 'linear')   # .bin intermediates
LND = os.path.join(HERE, 'out', 'data', 'linear'); os.makedirs(LND, exist_ok=True)             # produced data
EMP = os.path.join(HERE, '..', 'empirics')
LPg = pd.read_csv(os.path.join(EMP, 'out', 'data', 'lp_growth_on_growth.csv')); LPs = pd.read_csv(os.path.join(EMP, 'out', 'data', 'lp_saving_on_growth.csv'))
H = 10; CASES = [(2.0, 0.0), (2.0, 0.5), (2.0, 1.0), (4.0, 0.0), (4.0, 0.5), (4.0, 1.0)]
R = int(sys.argv[1]) if len(sys.argv) > 1 else 50
PAN = pd.read_csv(os.path.join(EMP, 'out', 'data', 'panel.csv'))
LENGTHS = PAN[PAN.year >= 1950].dropna(subset=['g', 's_nat']).groupby('iso').size().to_numpy()
wg = 1 / LPg.se[1:H + 1].to_numpy() ** 2; tg = LPg.beta[1:H + 1].to_numpy()
ws = 1 / LPs.se.to_numpy() ** 2; ts = LPs.beta.to_numpy()
dist_s = lambda b: float(np.sum(ws * (b - ts) ** 2))
dist_g = lambda b: float(np.sum(wg * (b[1:] - tg) ** 2))

def load(ga, th, dt, T=100, ku=True):
    """Fine-grid responses (nt x M): log GDP and saving-rate deviations, points per one-point level impulse."""
    tag = f"F_{ga:g}-{th:g}_dt{dt:g}_T{T}_{'ku' if ku else 'noku'}"
    fx = glob.glob(os.path.join(LIN, f'{tag}_x_*.bin')); fs = glob.glob(os.path.join(LIN, f'{tag}_s_*.bin'))
    if not fx or not fs: return None
    nt, M = map(int, fx[0].rsplit('_', 1)[1][:-4].split('x'))
    rd = lambda f: np.fromfile(f, dtype=np.float64).reshape((M, nt)).T   # Julia writes column-major
    return rd(fx[0]), rd(fs[0])

def weights(par, dt, M):
    """News shape as level weights on the fine steps: jump 1 - w on the first step, then w l exp(-l s)."""
    l, w = par; edges = np.arange(M + 1) * dt
    a = w * np.diff(1 - np.exp(-l * edges)); a[0] += 1 - w; return a

def annual_from_path(x, s, k, dt, J):
    """Annual responses (years j = 0..J-1 from the start of the year of the news) to news at step k of year 0:
    growth = change in the annual average of log GDP (year -1: zero), saving = annual average."""
    spy = int(round(1 / dt)); n = J * spy
    xs = np.r_[np.zeros(k), x][:n].reshape(J, spy).mean(1); ss = np.r_[np.zeros(k), s][:n].reshape(J, spy).mean(1)
    return np.diff(np.r_[0.0, xs]), ss

def responses(Rr, par, dt, J=60):
    X, S = Rr; a = weights(par, dt, X.shape[1]); x = X @ a; s = S @ a; spy = int(round(1 / dt))
    out = [annual_from_path(x, s, k, dt, J) for k in range(spy)]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])     # (offsets, J)

# ---------------------------------------------------------------- population projection (exact autocovariances)
def autocov(rx, ry, lag):
    J = rx.shape[1]
    if lag >= 0: return np.mean(np.sum(rx[:, lag:] * ry[:, :J - lag], axis=1))
    return np.mean(np.sum(rx[:, :J + lag] * ry[:, -lag:], axis=1))

def lp_pop(rg, rs, q=0.0):
    X = [('g', 0), ('s', 1), ('s', 2), ('g', 1), ('g', 2)]; r = {'g': rg, 's': rs}
    def C(u, a, v, b):
        c = autocov(r[u], r[v], b - a)
        if u == 'g' and v == 'g': c += q * {0: 2.0, 1: -1.0, -1: -1.0}.get(b - a, 0.0)   # MA(1) from u_t - u_{t-1}
        return c
    Sxx = np.array([[C(u, a, v, b) for (v, b) in X] for (u, a) in X]); out = {}
    for y in ('g', 's'):
        out[y] = np.array([np.linalg.solve(Sxx, np.array([C(y, -h, u, a) - C(y, 1, u, a) for (u, a) in X]))[0] for h in range(H + 1)])
    return out

# ---------------------------------------------------------------- panels with the data's country lengths
class Panels:
    """R replications of a panel of independent model countries with the data's lengths; the shocks (news sizes, dates,
    measurement-error draws) are drawn once, so that the fit of q uses common random numbers."""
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
                    G = G0 + sq * D; T = len(G)
                    if T - h <= 3: continue
                    t = np.arange(2, T - h); X = np.column_stack([G[t], S[t - 1], S[t - 2], G[t - 1], G[t - 2]])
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

def fit_shape2_pop(Rr, dt):
    def obj(p):
        l, w = np.exp(p[0]), p[1]
        if not (0.1 <= l <= 8.0) or not (-1 <= w <= 1): return 1e6
        return dist_g(lp_pop(*responses(Rr, (l, w), dt))['g'])
    best = None
    for x0 in itertools.product(np.log([0.3, 1.0, 3.0]), [-0.5, 0.0, 0.5]):
        r = minimize(obj, x0, method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-9, maxiter=2000))
        if best is None or r.fun < best.fun: best = r
    return (float(np.exp(best.x[0])), float(best.x[1])), float(best.fun)

rows, fits, taus = [], [], []
def add(ga, th, dt, process, est, ku, b, q):
    for h in range(H + 1):
        rows.append(dict(gamma=ga, theta=th, kappa=th + (1 - th) * ga, dt=dt, process=process, estimator=est, keepingup=ku, h=h,
                         b_saving=b['s'][h], b_growth=b['g'][h], mcse_saving=b.get('s_mcse', np.zeros(H + 1))[h],
                         mcse_growth=b.get('g_mcse', np.zeros(H + 1))[h], q=q))

DT = 0.0625
for ga, th in CASES:
    Ron = load(ga, th, DT); Roff = load(ga, th, DT, ku=False) if th > 0 else Ron
    if Ron is None: continue
    rj = responses(Ron, (1.0, 0.0), DT); rjo = responses(Roff, (1.0, 0.0), DT)
    # baseline: level jump + measurement error, fitted on the panel estimator
    Pon = Panels(*rj, R); q, fq = fit_q_panel(Pon)
    Poff = Panels(*rjo, R) if th > 0 else Pon
    for ku, Pp, rr in (('on', Pon, rj), ('off', Poff, rjo)):
        add(ga, th, DT, 'jump_me', 'panel', ku, Pp.mean(q), q); add(ga, th, DT, 'jump_me', 'population', ku, lp_pop(*rr, q), q)
        add(ga, th, DT, 'jump', 'panel', ku, Pp.mean(0.0), 0.0); add(ga, th, DT, 'jump', 'population', ku, lp_pop(*rr, 0.0), 0.0)
    # check: the two-parameter shape of the first revision, fitted on the population projection
    par, f2 = fit_shape2_pop(Ron, DT); r2 = responses(Ron, par, DT)
    add(ga, th, DT, 'shape2', 'population', 'on', lp_pop(*r2), 0.0); add(ga, th, DT, 'shape2', 'panel', 'on', Panels(*r2, R).mean(0.0), 0.0)
    fits.append(dict(gamma=ga, theta=th, kappa=th + (1 - th) * ga, q=q, objective_panel=fq, shape2_l=par[0], shape2_w=par[1], shape2_obj_pop=f2))
    # time step: population values of the baseline at dt = 1/8 (same q) for the Richardson extrapolation
    R8 = load(ga, th, 0.125); R8o = load(ga, th, 0.125, ku=False) if th > 0 else R8
    if R8 is not None:
        for ku, rr in (('on', R8), ('off', R8o)):
            add(ga, th, 0.125, 'jump_me', 'population', ku, lp_pop(*responses(rr, (1.0, 0.0), 0.125), q), q)
    # deterministic timing experiment: path of experiment (b), news tau years before data-year 0 begins
    for dt in (0.125, DT):
        spy = int(round(1 / dt))
        for ku in ('on', 'off'):
            Rr = load(ga, th, dt, ku=(ku == 'on')) if (ku == 'on' or th > 0) else load(ga, th, dt)
            if Rr is None: continue
            X, S = Rr; a = np.zeros(X.shape[1])
            for h in range(H + 1): a[h * spy:(h + 1) * spy] = LPg.beta[h] * dt
            for tau in (0.0, 0.25, 0.5):
                gr, sv = annual_from_path(X @ a, S @ a, int(round((1 - tau) * spy)), dt, H + 3)
                for h in range(-1, 6):
                    taus.append(dict(gamma=ga, theta=th, dt=dt, keepingup=ku, tau=tau, h=h, growth=gr[h + 1], saving_minus_prev=sv[h + 1] - sv[0]))
    print(f'{ga:g},{th:g}: q = {q:.4f} (growth distance {fq:.1f}); shape2 l = {par[0]:.2f}, w = {par[1]:.2f}', flush=True)

if not rows:                                                            # the .bin intermediates are not distributed
    raise SystemExit(f'no F_*.bin files in {LIN}: run crra_transition_linear.jl first.')
D = pd.DataFrame(rows)
ext = []                                                         # Richardson (first-order scheme), population baseline
for (ga, th, ku, h), d in D[(D.process == 'jump_me') & (D.estimator == 'population')].groupby(['gamma', 'theta', 'keepingup', 'h']):
    d = d.set_index('dt')
    if 0.125 in d.index and DT in d.index:
        r0 = d.loc[DT].to_dict(); r0.update(dt=0.0, b_saving=2 * d.loc[DT, 'b_saving'] - d.loc[0.125, 'b_saving'],
                                           b_growth=2 * d.loc[DT, 'b_growth'] - d.loc[0.125, 'b_growth'])
        r0.update(gamma=ga, theta=th, keepingup=ku, h=h); ext.append(r0)
D = pd.concat([D, pd.DataFrame(ext)], ignore_index=True); D.to_csv(os.path.join(LND, 'lp_model.csv'), index=False)
F = pd.DataFrame(fits)
for (ga, th), _ in F.groupby(['gamma', 'theta']):
    for pr in ('jump_me', 'jump', 'shape2'):
        for est in ('panel', 'population'):
            for ku in ('on', 'off'):
                d = D[(D.gamma == ga) & (D.theta == th) & (D.process == pr) & (D.estimator == est) & (D.keepingup == ku) & (D.dt == DT)].sort_values('h')
                if len(d): F.loc[(F.gamma == ga) & (F.theta == th), f'D_{pr}_{est}_{ku}'] = dist_s(d.b_saving.to_numpy())
F.to_csv(os.path.join(LND, 'fits.csv'), index=False)
Tq = pd.DataFrame(taus); ext = []
for (ga, th, ku, tau, h), d in Tq.groupby(['gamma', 'theta', 'keepingup', 'tau', 'h']):
    d = d.set_index('dt')
    if 0.125 in d.index and DT in d.index:
        ext.append(dict(gamma=ga, theta=th, dt=0.0, keepingup=ku, tau=tau, h=h, growth=2 * d.loc[DT, 'growth'] - d.loc[0.125, 'growth'],
                        saving_minus_prev=2 * d.loc[DT, 'saving_minus_prev'] - d.loc[0.125, 'saving_minus_prev']))
Tq = pd.concat([Tq, pd.DataFrame(ext)], ignore_index=True); Tq.to_csv(os.path.join(LND, 'tau_sensitivity.csv'), index=False)

# check: the within estimator against the paper's estimator code (two-way fixed effects, econ.fe_regression), one replication
sys.path.insert(0, os.path.join(EMP)); from econ import fe_regression
ga, th = 2.0, 1.0; q = float(F[(F.gamma == ga) & (F.theta == th)].q.iloc[0]); P1 = Panels(*responses(load(ga, th, DT), (1.0, 0.0), DT), 1, seed=7)
mine = P1.estimate(q)[0]['s']; recs = []
for i, (G0, S, Dd) in enumerate(P1.reps[0]):
    G = G0 + np.sqrt(q) * Dd
    recs.append(pd.DataFrame(dict(iso=f'c{i}', year=np.arange(len(G)), g=G, s_nat=S)))
dd = pd.concat(recs).sort_values(['iso', 'year']); gb = dd.groupby('iso')
for l in (1, 2): dd[f's_l{l}'] = gb.s_nat.shift(l); dd[f'g_l{l}'] = gb.g.shift(l)
theirs = []
for h in range(H + 1):
    dd['lhs'] = gb.s_nat.shift(-h) - dd.s_l1
    theirs.append(fe_regression(dd, 'lhs', ['g', 's_l1', 's_l2', 'g_l1', 'g_l2'], fe=('iso',))['b'][0])
chk = float(np.max(np.abs(np.array(theirs) - mine)))
pd.DataFrame([dict(check='within_vs_fe_regression_country_fe', max_abs_diff=chk)]).to_csv(os.path.join(LND, 'estimator_check.csv'), index=False)
pd.set_option('display.width', 250)
print(F.round(3).to_string())
print(D[(D.dt == DT)].pivot_table(index=['process', 'estimator', 'keepingup', 'gamma', 'theta'], columns='h', values='b_saving').round(3).to_string())
print(D[(D.dt == DT) & (D.keepingup == 'on')].pivot_table(index=['process', 'estimator', 'gamma', 'theta'], columns='h', values='b_growth').round(3).to_string())
print('max MC s.e. (saving, panel):', D[D.estimator == 'panel'].mcse_saving.max(), ' estimator check:', chk)
