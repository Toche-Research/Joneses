"""Model panels with news about trend growth as well as news about the level of technology: the local projections of
Figures 3 and 4 and the five-year slope of Table I.2 of the working paper recomputed with the second shock, whose weight and persistence are
fitted to the data's projection of growth on its own shock. It changes no existing output.

Why. The model panels of make_transition_lp.py, make_reference_lp.py and make_fiveyear_slope.py contain one shock,
news of a permanent jump in the level of technology, with annual GDP measured with error. In the model, saving rises
after such news, so the projections and the five-year slope are positive in every economy; but after a rise in TREND
growth saving falls for years (Table H.1 of the working paper, panel B), and the model's measured growth is far less persistent than the
data's (0.02 against 0.10 two years after the shock). Whether any economy still matches the data once trend shocks
are in the panels is the question this script answers.

The news process. Each year, at a date drawn uniformly within the year, (a) news of a jump of eps_L ~ N(0, 1) points in
the level of technology (the baseline, unchanged), and (b) independently, at its own uniformly drawn date, news that
trend growth is higher by sigma * eps_T points, eps_T ~ N(0, 1), the deviation decaying at the rate lam (growth path
0.01 exp(-lam t) per point, level effect (1 - exp(-lam t))/lam). Annual log GDP is measured with an iid error of
variance q, as before. Three parameters (sigma, lam, q) are fitted, for each economy, to the data's projection of
growth on its own shock at h = 1..10 (weights 1/se^2, the panel estimator, as q alone is fitted in the baseline);
lam is chosen on the grid of crra_transition_trend_linear.jl and (sigma, q) continuously. sigma = 0 is the baseline,
and with sigma = 0 and the baseline q the script reproduces lp_model.csv / reference_lp.csv and fiveyear_slopes.csv
(checked; the trend shocks are drawn from a separate random stream so that the level shocks are the same draws).

Speed. The projection is linear in the three components of each series (level news, trend news, measurement error),
so for each replication and horizon the cross-products of the components are computed once, and a trial value of
(sigma, q) only recombines 7 x 7 matrices. The five-year slope is computed with the fixed linear maps of
make_fiveyear_slope.py (class Within), on the data's pattern of countries, years and missing observations.

Inputs that are not in the repository (large binaries, written on the author's machine):
  out/linear/F_<g>-<t>_dt0.0625_T100_<ku|noku>_{x,s}_*.bin        crra_transition_linear.jl (level news)
  out/linear/F_ref_<g>-1_nu<nu>_dt0.0625_T<T>_{x,s}_*.bin          crra_transition_reference_linear.jl
  out/linear/F_trend_<g>-<t>_nu<nu>_dt0.0625_T200_<ku|noku>_{x,s}_*.bin   crra_transition_trend_linear.jl (trend news)
and the stored baseline outputs out/data/linear/{fits,reference_fits,lp_model,reference_lp,fiveyear_slopes}.csv.

Writes out/data/linear/trend_fits.csv, trend_lp.csv, trend_fiveyear.csv, trend_checks.csv,
../out/macros/trend_numbers.tex, ../out/tables/tbl_trend_shocks.tex, ../out/figures/fig_crra_transition_trend.pdf and
../out/figures/fig_crra_reference_trend.pdf.

Sensitivity to the decay rate (--profile). For the economies with gamma = 2 of Table J.1 of the working paper (standard preferences, equal
weights, pure relative consumption, the slow reference), lam is fixed in turn at each grid value from 0.1 to 0.5,
(sigma, q) are refitted to the growth projection as above, and the growth distance, the distance D and the five-year
slope (R5 replications, default 300) are recomputed. Writes out/data/linear/trend_lambda_profile.csv, from which the
macros \trendProf... of trend_numbers.tex are written (with --profile and with --tables).
Usage: python3 make_trend_lp.py [R] [R5]   (R replications for the projections, default 50 as in the paper;
                                           R5 for the five-year slope, default 10000 as in the paper)
       python3 make_trend_lp.py --tables (no simulation: macros, table and figures from the stored csv files)
       python3 make_trend_lp.py --profile [R5]   (the sensitivity to lam, then the macros, table and figures as --tables)
       optional: --lin DIR (where the .bin files are), --out DIR (write everything under DIR instead), --quick
       (only the six economies with the reference at current average consumption and nu in {0.005, 0.001})."""
import numpy as np, pandas as pd, os, sys, glob, itertools
from scipy.optimize import minimize
from scipy.signal import fftconvolve

HERE = os.path.dirname(os.path.abspath(__file__))
args = [a for a in sys.argv[1:]]
def opt(name, default):
    if name in args:
        i = args.index(name); v = args[i + 1]; del args[i:i + 2]; return v
    return default
LIN = opt('--lin', os.path.join(HERE, 'out', 'linear'))
OUTROOT = opt('--out', None)
QUICK = '--quick' in args
TABLES = '--tables' in args             # no simulation: the macros, table and figures from the stored csv files
PROFILE = '--profile' in args           # the sensitivity to lam, then as --tables
LAMSEL = opt('--lams', None)
args = [a for a in args if a not in ('--quick', '--tables', '--profile')]
R = int(args[0]) if len(args) > 0 and not PROFILE else 50
R5 = int(args[1]) if len(args) > 1 else 10000
R5PROF = int(args[0]) if PROFILE and len(args) > 0 else 300
LND = os.path.join(OUTROOT, 'data') if OUTROOT else os.path.join(HERE, 'out', 'data', 'linear')
MAC = os.path.join(OUTROOT, 'macros') if OUTROOT else os.path.join(HERE, '..', 'out', 'macros')
TAB = os.path.join(OUTROOT, 'tables') if OUTROOT else os.path.join(HERE, '..', 'out', 'tables')
FIG = os.path.join(OUTROOT, 'figures') if OUTROOT else os.path.join(HERE, '..', 'out', 'figures')
for d_ in (LND, MAC, TAB, FIG):
    os.makedirs(d_, exist_ok=True)
BASE = os.path.join(HERE, 'out', 'data', 'linear')                        # stored baseline outputs (read only)
EMP = os.path.join(HERE, '..', 'empirics')
sys.path.insert(0, EMP); from econ import fe_regression                   # noqa: E402

LPg = pd.read_csv(os.path.join(EMP, 'out', 'data', 'lp_growth_on_growth.csv'))
LPs = pd.read_csv(os.path.join(EMP, 'out', 'data', 'lp_saving_on_growth.csv'))
H = 10; DT = 0.0625; G0 = 0.02; J = 60
PAN = pd.read_csv(os.path.join(EMP, 'out', 'data', 'panel.csv'))
LENGTHS = PAN[PAN.year >= 1950].dropna(subset=['g', 's_nat']).groupby('iso').size().to_numpy()
wg = 1 / LPg.se[1:H + 1].to_numpy() ** 2; tg = LPg.beta[1:H + 1].to_numpy()
ws = 1 / LPs.se.to_numpy() ** 2; ts = LPs.beta.to_numpy()
dist_s = lambda b: float(np.sum(ws * (b - ts) ** 2))
dist_g = lambda b: float(np.sum(wg * (b[1:] - tg) ** 2))
halflife = lambda nu: np.log(2) / (nu + G0) if np.isfinite(nu) else 0.0
FITS = pd.read_csv(os.path.join(BASE, 'fits.csv')); RFITS = pd.read_csv(os.path.join(BASE, 'reference_fits.csv'))
LPM = pd.read_csv(os.path.join(BASE, 'lp_model.csv')); RLP = pd.read_csv(os.path.join(BASE, 'reference_lp.csv'))
FY = pd.read_csv(os.path.join(BASE, 'fiveyear_slopes.csv'))
import json
DATA5 = json.load(open(os.path.join(EMP, 'out', 'data', 'results.json')))['pooled_s_nat']['b']

# ---------------------------------------------------------------- response files
def readbin(pattern):
    fx = glob.glob(os.path.join(LIN, pattern + '_x_*.bin')); fs = glob.glob(os.path.join(LIN, pattern + '_s_*.bin'))
    if not fx or not fs: return None
    nt, M = map(int, fx[0].rsplit('_', 1)[1][:-4].split('x'))
    rd = lambda f: np.fromfile(f, dtype=np.float64).reshape((M, nt)).T             # Julia writes column-major
    return rd(fx[0]), rd(fs[0])

def annual_from_path(x, s, k, dt, J):
    """As in make_transition_lp.py: annual responses to news at fine step k of year 0 (growth: change in the annual
    average of log GDP; saving: annual average)."""
    spy = int(round(1 / dt)); n = J * spy
    xs = np.r_[np.zeros(k), x][:n].reshape(J, spy).mean(1); ss = np.r_[np.zeros(k), s][:n].reshape(J, spy).mean(1)
    return np.diff(np.r_[0.0, xs]), ss

def annual(x, s, dt=DT, J=J):
    spy = int(round(1 / dt)); out = [annual_from_path(x, s, k, dt, J) for k in range(spy)]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])           # (offsets, J)

lamfile = os.path.join(BASE, 'trend_lambdas.csv')
if OUTROOT and os.path.exists(os.path.join(OUTROOT, 'trend_lambdas.csv')): lamfile = os.path.join(OUTROOT, 'trend_lambdas.csv')
LAMS = pd.read_csv(lamfile)['lambda'].to_numpy()
LAMIDX = list(range(len(LAMS))) if LAMSEL is None else [int(np.argmin(abs(LAMS - float(v)))) for v in LAMSEL.split(',')]

def economy_files(ga, th, nu, ku):
    """Level responses (column 0: a jump at the first fine step) and trend responses (one column per lam)."""
    if np.isinf(nu):
        lev = readbin(f"F_{ga:g}-{th:g}_dt{DT:g}_T100_{'ku' if ku else 'noku'}")
        tre = readbin(f"F_trend_{ga:g}-{th:g}_nuInf_dt{DT:g}_T200_{'ku' if ku else 'noku'}")
    else:
        lev = None
        for T in (200, 100):                                                     # the longest horizon, as make_reference_lp.py
            lev = readbin(f'F_ref_{ga:g}-{th:g}_nu{nu:g}_dt{DT:g}_T{T}')
            if lev is not None: break
        tre = readbin(f'F_trend_{ga:g}-{th:g}_nu{nu:g}_dt{DT:g}_T200_ku')
    if lev is None or tre is None: return None
    rgL, rsL = annual(lev[0][:, 0], lev[1][:, 0])
    assert tre[0].shape[1] == len(LAMS), 'trend files and trend_lambdas.csv disagree'
    RT = [annual(tre[0][:, j], tre[1][:, j]) for j in LAMIDX]
    return (rgL, rsL), RT

# ---------------------------------------------------------------- panels with the data's country lengths
def conv_series(rng_k_eps, rg, rs, m):
    eps, k = rng_k_eps; G = np.zeros(m); S = np.zeros(m)
    for kk in range(rg.shape[0]):
        e = eps * (k == kk)
        if e.any(): G += fftconvolve(e, rg[kk])[:m]; S += fftconvolve(e, rs[kk])[:m]
    return G, S

def batch_conv(eps, k, rg, rs, m):
    """Series for all countries at once: eps, k (N x m, padded); rg, rs (offsets x J). Returns G, S (N x m)."""
    spy = rg.shape[0]; N_ = eps.shape[0]
    E = np.zeros((spy, N_, m)); E[k, np.arange(N_)[:, None], np.arange(m)[None, :]] = eps
    G = fftconvolve(E, rg[:, None, :], axes=2)[:, :, :m].sum(0); S = fftconvolve(E, rs[:, None, :], axes=2)[:, :, :m].sum(0)
    return G, S

class Panels2:
    """R replications of the panel of make_transition_lp.py (class Panels: the same seed and the same order of draws
    for the level news and the measurement error, so that sigma = 0 reproduces it), plus trend news drawn from a
    second stream. For each replication r, horizon h and lam_j the cross-products of the components are stored:
    Z = [X | y_g | y_s] (X: g_t, s_{t-1}, s_{t-2}, g_{t-1}, g_{t-2}), within-country demeaned, is the sum of
    Z_L (level news), sigma Z_T (trend news) and sqrt(q) Z_D (measurement error), and Z'Z is assembled from them.
    Countries of different lengths are padded to the longest; only each country's own years enter."""
    def __init__(self, lev, RT, R, seed=12345, seed_trend=54321, burn=60):
        rgL, rsL = lev; spy = rgL.shape[0]; rng = np.random.default_rng(seed); rngT = np.random.default_rng(seed_trend)
        Nc = len(LENGTHS); mmax = LENGTHS.max() + burn
        # rows of the projection at each horizon: country i, years t = 2..T_i - h - 1 (after the burn-in)
        rows = []
        for h in range(H + 1):
            ci_, tt = [], []
            for i, L in enumerate(LENGTHS):
                if L - h <= 3: continue
                t = np.arange(2, L - h); ci_.append(np.full(len(t), i)); tt.append(t)
            ci_ = np.concatenate(ci_); tt = np.concatenate(tt) + burn
            rows.append((ci_, tt, np.bincount(ci_, minlength=Nc)))
        self.M = np.zeros((R, H + 1, len(RT), 3, 3, 7, 7))
        for r in range(R):
            eps = np.zeros((Nc, mmax)); k = np.zeros((Nc, mmax), dtype=int); D = np.zeros((Nc, mmax))
            epsT = np.zeros((Nc, mmax)); kT = np.zeros((Nc, mmax), dtype=int)
            for i, L in enumerate(LENGTHS):                                       # the draw order of class Panels
                m = L + burn; eps[i, :m] = rng.standard_normal(m); k[i, :m] = rng.integers(0, spy, m)
                D[i, :m] = np.diff(rng.standard_normal(m + 1))
                epsT[i, :m] = rngT.standard_normal(m); kT[i, :m] = rngT.integers(0, spy, m)
            GL, SL = batch_conv(eps, k, rgL, rsL, mmax)
            TT = [batch_conv(epsT, kT, rg, rs, mmax) for rg, rs in RT]
            for h in range(H + 1):
                ci_, tt, cnt = rows[h]
                def Z(G, S):
                    Zc = np.column_stack([G[ci_, tt], S[ci_, tt - 1], S[ci_, tt - 2], G[ci_, tt - 1], G[ci_, tt - 2],
                                          G[ci_, tt + h] - G[ci_, tt - 1], S[ci_, tt + h] - S[ci_, tt - 1]])
                    mu = np.stack([np.bincount(ci_, weights=Zc[:, c], minlength=Nc) for c in range(7)], 1) / np.maximum(cnt, 1)[:, None]
                    return Zc - mu[ci_]
                ZL = Z(GL, SL); ZD = Z(D, np.zeros_like(D))
                for j, (GT, ST) in enumerate(TT):
                    Zs = (ZL, Z(GT, ST), ZD)
                    for a_ in range(3):
                        for b_ in range(3):
                            self.M[r, h, j, a_, b_] = Zs[a_].T @ Zs[b_]
    def coefs(self, j, sigma, q):
        w = np.array([1.0, sigma, np.sqrt(q)])
        ZZ = np.einsum('a,b,rhabij->rhij', w, w, self.M[:, :, j])
        b = np.linalg.solve(ZZ[:, :, :5, :5], ZZ[:, :, :5, 5:7])                 # (R, H+1, 5, 2)
        return b[:, :, 0, 0], b[:, :, 0, 1]                                       # growth, saving: (R, H+1)
    def mean(self, j, sigma, q):
        bg, bs = self.coefs(j, sigma, q)
        return dict(g=bg.mean(0), s=bs.mean(0), g_mcse=bg.std(0, ddof=1) / np.sqrt(len(bg)), s_mcse=bs.std(0, ddof=1) / np.sqrt(len(bs)))

def fit_lam(P, j, q0):
    """(sigma, q) minimizing the distance of the growth projection at the j-th decay rate of P."""
    best = None
    f = lambda p: dist_g(P.mean(j, np.exp(p[0]), np.exp(p[1]))['g'])
    for s0 in (0.05, 0.2, 0.5):
        r = minimize(f, [np.log(s0), np.log(max(q0, 1e-4))], method='Nelder-Mead',
                     options=dict(xatol=1e-4, fatol=1e-6, maxiter=1000))
        if best is None or r.fun < best[0]: best = (float(r.fun), j, float(np.exp(r.x[0])), float(np.exp(r.x[1])))
    return best

def fit(P, q0):
    """(lam, sigma, q) minimizing the distance of the growth projection, lam on the grid."""
    best = None
    for j in range(len(LAMIDX)):
        b = fit_lam(P, j, q0)
        if best is None or b[0] < best[0]: best = b
    return best

# ---------------------------------------------------------------- the five-year slope (make_fiveyear_slope.py, Within)
Y0, Y1 = 1950, 2019; NY = Y1 - Y0 + 1
DD = PAN[(PAN.year >= Y0) & (PAN.year <= Y1)][['iso', 'year', 'g', 's_nat']]
DD = DD[DD.groupby('iso').g.transform('count').gt(0) | DD.groupby('iso').s_nat.transform('count').gt(0)]
ISO = np.sort(DD.iso.unique()); N = len(ISO); ci = {c: i for i, c in enumerate(ISO)}
row_i = DD.iso.map(ci).to_numpy(); row_t = (DD.year - Y0).to_numpy()
has_g = DD.g.notna().to_numpy(); has_s = DD.s_nat.notna().to_numpy()

class Within:
    """Copied from make_fiveyear_slope.py (same construction; checked there against econ.fe_regression)."""
    def __init__(self, width):
        min_years = 3 if width == 5 else 6
        cell = row_i * 1000 + (row_t // width)
        cg = np.bincount(cell, weights=has_g, minlength=cell.max() + 1); cs = np.bincount(cell, weights=has_s, minlength=cell.max() + 1)
        ok = (cg >= min_years) & (cs >= min_years)
        per_country = np.bincount(np.flatnonzero(ok) // 1000, minlength=N)
        ok &= per_country[np.arange(len(ok)) // 1000] > 1
        ids = np.flatnonzero(ok); pos = -np.ones(len(ok), dtype=int); pos[ids] = np.arange(len(ids)); n = len(ids)
        self.n = n
        self.rg = np.flatnonzero(has_g & ok[cell]); self.cg = pos[cell[self.rg]]; self.wg = 1 / cg[cell[self.rg]]
        self.rs = np.flatnonzero(has_s & ok[cell]); self.cs = pos[cell[self.rs]]; self.ws = 1 / cs[cell[self.rs]]
        ci_, pi_ = np.unique(ids // 1000, return_inverse=True)[1], np.unique(ids % 1000, return_inverse=True)[1]
        Dm = np.zeros((n, ci_.max() + 1 + pi_.max() + 1)); Dm[np.arange(n), ci_] = 1; Dm[np.arange(n), ci_.max() + 1 + pi_] = 1
        U, sv, _ = np.linalg.svd(Dm, full_matrices=False); U = U[:, sv > 1e-8 * sv.max()]
        self.P = np.eye(n) - U @ U.T
    def cells(self, G, S):
        g = np.bincount(self.cg, weights=G[row_i[self.rg], row_t[self.rg]] * self.wg, minlength=self.n)
        s = np.bincount(self.cs, weights=S[row_i[self.rs], row_t[self.rs]] * self.ws, minlength=self.n)
        return self.P @ g, s
W5, W10 = Within(5), Within(10)

def sim_components(rg, rs, rng_eps, rng_k, burn):
    spy = rg.shape[0]; m = NY + burn
    eps = rng_eps; k = rng_k
    E = np.zeros((spy, N, m)); E[k, np.arange(N)[:, None], np.arange(m)[None, :]] = eps
    G = fftconvolve(E, rg[:, None, :], axes=2)[:, :, :m].sum(0); S = fftconvolve(E, rs[:, None, :], axes=2)[:, :, :m].sum(0)
    return G[:, burn:], S[:, burn:]

def fiveyear(lev, tre, sigma, q, q0, R5, seed=20261110, seed_trend=97531, burn=60):
    """Mean and s.d. over R5 replications of the five- and ten-year slopes with trend news (sigma, q), and on the same
    draws the baseline (sigma = 0, q0). The level news and the measurement error are the draws of
    make_fiveyear_slope.py (same seed and order), so the baseline reproduces fiveyear_slopes.csv when R5 is the R
    used there (checked below)."""
    rgL, rsL = lev; rgT, rsT = tre; spy = rgL.shape[0]; m = NY + burn
    rng = np.random.default_rng(seed); rngT = np.random.default_rng(seed_trend); out = np.zeros((R5, 4))
    for r in range(R5):
        eps = rng.standard_normal((N, m)); k = rng.integers(0, spy, (N, m)); z = rng.standard_normal((N, m + 1))
        epsT = rngT.standard_normal((N, m)); kT = rngT.integers(0, spy, (N, m))
        GL, SL = sim_components(rgL, rsL, eps, k, burn); D = np.diff(z, axis=1)[:, burn:]
        GT, ST = sim_components(rgT, rsT, epsT, kT, burn)
        for c0, (G, S) in enumerate(((GL + np.sqrt(q) * D + sigma * GT, SL + sigma * ST), (GL + np.sqrt(q0) * D, SL))):
            for c, W in enumerate((W5, W10)):
                pg, s = W.cells(G, S); out[r, 2 * c0 + c] = float(pg @ s / (pg @ pg))
    return out.mean(0), out.std(0, ddof=1)

# ---------------------------------------------------------------- economies
NAME = {0.0: 'Std', 0.5: 'Half', 1.0: 'Rel'}; NUM = {2.0: 'Two', 4.0: 'Four'}
ECON = []                                     # (stem, gamma, theta, nu, ku)
for ga in (2.0, 4.0):
    for th in (0.0, 0.5, 1.0):
        ECON.append((NUM[ga] + NAME[th], ga, th, np.inf, True))
        if th > 0 and not QUICK: ECON.append((NUM[ga] + NAME[th] + 'Off', ga, th, np.inf, False))
    nus = sorted(RFITS[(RFITS.gamma == ga) & np.isfinite(RFITS.nu)].nu.unique(), reverse=True)
    for nu in nus:
        if QUICK and not any(np.isclose(nu, v) for v in (0.005, 0.001)): continue
        ECON.append((NUM[ga] + f'RelNu{nu:g}', ga, 1.0, float(nu), True))

# ---------------------------------------------------------------- sensitivity to the decay rate
PROF_ECON = ('TwoStd', 'TwoHalf', 'TwoRel', 'TwoRelNu0.005'); PROF_LAM = (0.1, 0.5)
if PROFILE:
    TF = pd.read_csv(os.path.join(LND, 'trend_fits.csv'))
    LAMIDX = [j for j in range(len(LAMS)) if PROF_LAM[0] - 1e-9 <= LAMS[j] <= PROF_LAM[1] + 1e-9]
    prof = []
    for stem in PROF_ECON:
        f = TF[TF.economy == stem].iloc[0]
        lev, RT = economy_files(f.gamma, f.theta, f.nu, bool(f.keepingup))
        P = Panels2(lev, RT, 50)
        for j, jl in enumerate(LAMIDX):
            obj, _, sigma, q = fit_lam(P, j, f.q0)
            m = P.mean(j, sigma, q)
            mm, sd = fiveyear(lev, RT[j], sigma, q, f.q0, R5PROF)
            prof.append(dict(economy=stem, gamma=f.gamma, theta=f.theta, nu=f.nu, lam=float(LAMS[jl]), sigma=sigma, q=q,
                             objective_growth=obj, D=dist_s(m['s']), R5=R5PROF, slope5=mm[0], sd5=sd[0], slope10=mm[1],
                             fitted=bool(np.isclose(LAMS[jl], f.lam))))
            print(f"{stem}: lam = {LAMS[jl]:g}, sigma = {sigma:.3f}, q = {q:.4f}; growth distance {obj:.2f}; saving D "
                  f"{prof[-1]['D']:.1f}; five-year slope {mm[0]:.3f}, ten-year {mm[1]:.3f}", flush=True)
    pd.DataFrame(prof).to_csv(os.path.join(LND, 'trend_lambda_profile.csv'), index=False)
    TABLES = True

fits, lps, fys, checks = [], [], [], []
if TABLES: ECON = []
for stem, ga, th, nu, ku in ECON:
    F = economy_files(ga, th, nu, ku)
    if F is None:
        print(f'{stem}: response files missing, skipped', flush=True); continue
    lev, RT = F
    if np.isinf(nu):
        q0 = float(FITS[(FITS.gamma == ga) & (FITS.theta == th)].q.iloc[0])
        stored = LPM[(LPM.gamma == ga) & (LPM.theta == th) & (LPM.process == 'jump_me') & (LPM.estimator == 'panel')
                     & (LPM.keepingup == ('on' if ku else 'off')) & (LPM.dt == DT)].sort_values('h').b_saving.to_numpy()
    else:
        f0 = RFITS[(RFITS.gamma == ga) & (RFITS.theta == 1.0) & np.isclose(RFITS.nu, nu)].iloc[0]; q0 = float(f0.q)
        stored = RLP[(RLP.gamma == ga) & (RLP.theta == 1.0) & np.isclose(RLP.nu, nu)].sort_values('h').b_saving.to_numpy()
    P = Panels2(lev, RT, R)
    # check: sigma = 0 with the baseline q reproduces the stored projection (R = 50, the paper's replications)
    b0 = P.mean(0, 0.0, q0)['s']
    if R == 50 and len(stored) == H + 1:
        checks.append(dict(check='sigma0_reproduces_stored_lp', economy=stem, value=float(np.max(np.abs(b0 - stored)))))
    obj, j, sigma, q = fit(P, q0)
    best = P.mean(j, sigma, q)
    # share of the variance of annual growth (before measurement error) due to trend news, at the fitted values
    rgL, rsL = lev; rgT, rsT = RT[j]
    vL = np.mean(np.sum(rgL ** 2, axis=1)); vT = sigma ** 2 * np.mean(np.sum(rgT ** 2, axis=1))
    fits.append(dict(economy=stem, gamma=ga, theta=th, nu=nu, halflife=halflife(nu), keepingup=ku, q0=q0,
                     lam=float(LAMS[LAMIDX[j]]), halflife_growth=float(np.log(2) / LAMS[LAMIDX[j]]), sigma=sigma, q=q, objective_growth=obj,
                     objective_growth_baseline=dist_g(P.mean(0, 0.0, q0)['g']), D=dist_s(best['s']),
                     D_baseline=dist_s(b0), trend_share_growth_var=float(vT / (vL + vT))))
    for h in range(H + 1):
        lps.append(dict(economy=stem, gamma=ga, theta=th, nu=nu, keepingup=ku, h=h, b_saving=best['s'][h], b_growth=best['g'][h],
                        mcse_saving=best['s_mcse'][h], b_saving_baseline=b0[h]))
    if ku and (np.isinf(nu) or np.isclose(nu, 0.005) or np.isclose(nu, 0.001)):    # the economies of Table I.2 of the working paper
        mm, sd = fiveyear(lev, RT[j], sigma, q, q0, R5)
        row = FY[(FY.gamma == ga) & (FY.theta == th) & (np.isclose(FY.nu, nu) if np.isfinite(nu) else ~np.isfinite(FY.nu))]
        if len(row) and int(row.R.iloc[0]) == R5:
            checks.append(dict(check='sigma0_reproduces_fiveyear', economy=stem, value=float(abs(mm[2] - row.slope5.iloc[0]))))
        fys.append(dict(economy=stem, gamma=ga, theta=th, nu=nu, R5=R5, slope5=mm[0], sd5=sd[0], slope10=mm[1], sd10=sd[1],
                        slope5_baseline=mm[2], slope10_baseline=mm[3]))
    print(f"{stem}: lam = {LAMS[LAMIDX[j]]:g}, sigma = {sigma:.3f}, q = {q:.4f}; growth distance {obj:.1f} (baseline "
          f"{fits[-1]['objective_growth_baseline']:.1f}); saving D {fits[-1]['D']:.0f} (baseline {fits[-1]['D_baseline']:.0f}); "
          f"b_s(0) {best['s'][0]:.3f}, b_s(10) {best['s'][10]:.3f}" + (f"; five-year slope {fys[-1]['slope5']:.3f}" if (fys and fys[-1]['economy'] == stem) else ''), flush=True)

if not fits and not TABLES:
    raise SystemExit(f'no response files in {LIN}: run crra_transition_linear.jl, crra_transition_reference_linear.jl '
                     f'and crra_transition_trend_linear.jl first.')
if TABLES:
    Fd, Ld, Yd, Cd = (pd.read_csv(os.path.join(LND, f'trend_{n}.csv')) for n in ('fits', 'lp', 'fiveyear', 'checks'))
else:
    Fd = pd.DataFrame(fits); Ld = pd.DataFrame(lps); Yd = pd.DataFrame(fys); Cd = pd.DataFrame(checks)
    Fd.to_csv(os.path.join(LND, 'trend_fits.csv'), index=False); Ld.to_csv(os.path.join(LND, 'trend_lp.csv'), index=False)
    Yd.to_csv(os.path.join(LND, 'trend_fiveyear.csv'), index=False); Cd.to_csv(os.path.join(LND, 'trend_checks.csv'), index=False)
R5 = int(Yd.R5.iloc[0])

# ---------------------------------------------------------------- macros, table, figures
M = ['% generated by crra/make_trend_lp.py; do not edit']
def mac(k, v, fmt='{:.2f}'): M.append(f'\\newcommand{{\\trend{k}}}{{{fmt.format(v)}}}')
for _, f in Fd.iterrows():
    k = f.economy.replace('.', 'p')
    if any(ch.isdigit() for ch in k): continue                                   # macros only for the named economies
    mac(k + 'Lam', f.lam, '{:g}'); mac(k + 'HalfG', f.halflife_growth, '{:.0f}'); mac(k + 'Sigma', f.sigma)
    mac(k + 'Share', 100 * f.trend_share_growth_var, '{:.0f}'); mac(k + 'D', f.D, '{:.0f}')
    mac(k + 'GD', f.objective_growth, '{:.0f}'); mac(k + 'GDbase', f.objective_growth_baseline, '{:.0f}')
    d = Ld[Ld.economy == f.economy].sort_values('h')
    mac(k + 'Bzero', d.b_saving.iloc[0]); mac(k + 'Bone', d.b_saving.iloc[1]); mac(k + 'Bten', d.b_saving.iloc[10])
    mac(k + 'Gtwo', d.b_growth.iloc[2])
for _, y in Yd.iterrows():
    k = y.economy.replace('.', 'p')
    if any(ch.isdigit() for ch in k):
        k = y.economy.replace('RelNu0.005', 'Gen').replace('RelNu0.001', 'Slow')
        if any(ch.isdigit() for ch in k): continue
    mac(k + 'Five', y.slope5); mac(k + 'Ten', y.slope10)
for _, f in Fd.iterrows():
    for nu, nm in ((0.005, 'Gen'), (0.001, 'Slow')):
        if np.isfinite(f.nu) and np.isclose(f.nu, nu):
            k = NUM[f.gamma] + nm; d = Ld[Ld.economy == f.economy].sort_values('h')
            mac(k + 'D', f.D, '{:.0f}'); mac(k + 'Bzero', d.b_saving.iloc[0]); mac(k + 'Bten', d.b_saving.iloc[10])
            mac(k + 'Sigma', f.sigma); mac(k + 'Lam', f.lam, '{:g}')
mac('NReps', R, '{:d}'); mac('NRepsFive', R5, '{:d}')
mac('DataGtwo', LPg.beta[2]); mac('DataGfive', LPg.beta[5])
if len(Cd):
    m_, e_ = f'{Cd.value.max():.0e}'.split('e'); M.append(f'\\newcommand{{\\trendCheckMax}}{{{m_}\\times10^{{{int(e_)}}}}}')
# ranges over every fitted economy, quoted in the working paper
mac('LamMin', Fd.lam.min(), '{:g}'); mac('LamMax', Fd.lam.max(), '{:g}')
mac('HalfGMin', Fd.halflife_growth.min(), '{:.1f}'); mac('HalfGMax', Fd.halflife_growth.max(), '{:.1f}')
mac('ShareMin', 100 * Fd.trend_share_growth_var.min(), '{:.0f}'); mac('ShareMax', 100 * Fd.trend_share_growth_var.max(), '{:.0f}')
mac('GridLamMin', LAMS.min(), '{:g}'); mac('GridLamMax', LAMS.max(), '{:g}')
mac('GridHalfMax', np.log(2) / LAMS.min(), '{:.0f}'); mac('GridHalfMinMonths', 12 * np.log(2) / LAMS.max(), '{:.0f}')
# ranges over the economies of the table (those with a five-year slope), quoted beside the ranges over every economy
Td = Fd[Fd.keepingup & Fd.economy.isin(Yd.economy)]
mac('TabLams', 0, ' or '.join(f'${v:g}$' for v in sorted(Td.lam.unique())).replace('{', '{{').replace('}', '}}'))
mac('TabHalfGMin', Td.halflife_growth.min(), '{:.1f}'); mac('TabHalfGMax', Td.halflife_growth.max(), '{:.1f}')
mac('TabShareMin', 100 * Td.trend_share_growth_var.min(), '{:.0f}'); mac('TabShareMax', 100 * Td.trend_share_growth_var.max(), '{:.0f}')
# sensitivity to the decay rate (written by --profile)
pfile = os.path.join(LND, 'trend_lambda_profile.csv')
if os.path.exists(pfile):
    Pd = pd.read_csv(pfile)
    mac('ProfLamMin', Pd.lam.min(), '{:g}'); mac('ProfLamMax', Pd.lam.max(), '{:g}'); mac('ProfNRepsFive', int(Pd.R5.iloc[0]), '{:d}')
    for stem, k in (('TwoStd', 'TwoStd'), ('TwoHalf', 'TwoHalf'), ('TwoRel', 'TwoRel'), ('TwoRelNu0.005', 'TwoGen')):
        d = Pd[Pd.economy == stem]
        mac('Prof' + k + 'FiveMin', d.slope5.min()); mac('Prof' + k + 'FiveMax', d.slope5.max())
        mac('Prof' + k + 'DMin', d.D.min(), '{:.0f}'); mac('Prof' + k + 'DMax', d.D.max(), '{:.0f}')
assert Ld[Ld.keepingup].b_saving.min() > 0           # the SA says the projection of saving stays positive everywhere
open(os.path.join(MAC, 'trend_numbers.tex'), 'w').write('\n'.join(M) + '\n')

HDR = '% generated by crra/make_trend_lp.py; do not edit'
L = [HDR, ' & & & \\multicolumn{3}{c}{Trend news} & \\multicolumn{2}{c}{Growth on growth} & \\multicolumn{4}{c}{Saving on growth} & '
     '\\multicolumn{2}{c}{Five-year slope} \\\\',
     '$\\gamma$ & $\\theta$ & half-life & $\\lambda$ & $\\sigma$ & share & $h=2$ & $h=5$ & $h=0$ & $h=1$ & $h=10$ & $D$ & with & without \\\\ \\midrule']
for _, f in Fd[Fd.keepingup & Fd.economy.isin(Yd.economy)].iterrows():     # the economies of Table I.2 of the working paper
    d = Ld[Ld.economy == f.economy].sort_values('h'); y = Yd[Yd.economy == f.economy]
    hl = '0' if not np.isfinite(f.nu) else f'{f.halflife:.1f}'
    b5 = f'{y.slope5_baseline.iloc[0]:.2f}'
    L.append(f"{f.gamma:g} & {f.theta:g} & {hl} & {f.lam:g} & {f.sigma:.2f} & {100 * f.trend_share_growth_var:.0f}\\% & "
             f"{d.b_growth.iloc[2]:.2f} & {d.b_growth.iloc[5]:.2f} & {d.b_saving.iloc[0]:.2f} & {d.b_saving.iloc[1]:.2f} & "
             f"{d.b_saving.iloc[10]:.2f} & {f.D:.0f} & {y.slope5.iloc[0]:.2f} & {b5} \\\\")
L += ['\\midrule', f"\\multicolumn{{6}}{{l}}{{Data}} & {LPg.beta[2]:.2f} & {LPg.beta[5]:.2f} & {LPs.beta[0]:.2f} & {LPs.beta[1]:.2f} & "
      f"{LPs.beta[10]:.2f} & & \\multicolumn{{2}}{{c}}{{{DATA5:.2f}}} \\\\"]
open(os.path.join(TAB, 'tbl_trend_shocks.tex'), 'w').write('\n'.join(L) + '\n\\bottomrule\n')

sys.path.insert(1, os.path.dirname(HERE))
import figstyle as style  # noqa: E402  (selects the pgf backend; must precede pyplot)
style.setup()
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for a, th in zip(ax, (0.0, 0.5, 1.0)):
    a.fill_between(LPs.h, LPs.beta - 1.96 * LPs.se, LPs.beta + 1.96 * LPs.se, color='0.85', lw=0)
    a.plot(LPs.h, LPs.beta, 'k-o', ms=3, label='data')
    for ga, mk in ((2.0, 's'), (4.0, '^')):
        d = Ld[(Ld.gamma == ga) & (Ld.theta == th) & ~np.isfinite(Ld.nu) & Ld.keepingup].sort_values('h')
        if not len(d): continue
        a.plot(d.h, d.b_saving_baseline, ls=style.DASH, marker=mk, ms=3, lw=0.8, color='0.4', label=f'$\\gamma={ga:g}$, level news only')
        a.plot(d.h, d.b_saving, ls='-', marker=mk, ms=3, lw=1.2, color='k', label=f'$\\gamma={ga:g}$, level and trend news')
    a.axhline(0, color='grey', lw=0.5); a.set_title(f'$\\theta={th:g}$'); a.set_xlabel('years after the shock')
ax[0].set_ylabel('saving, points per point of growth')
h_, l_ = ax[2].get_legend_handles_labels(); fig.legend(h_, l_, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.12))
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_crra_transition_trend.pdf'), bbox_inches='tight')
fig, a = plt.subplots(figsize=(5, 3.2))
for ga, mk in ((2.0, 's'), (4.0, '^')):
    d = Fd[(Fd.gamma == ga) & (Fd.theta == 1.0) & np.isfinite(Fd.nu)].sort_values('halflife')
    if not len(d): continue
    a.plot(d.halflife, d.D_baseline, ls=style.DASH, marker=mk, ms=3, color='0.4', label=f'$\\gamma={ga:g}$, level news only')
    a.plot(d.halflife, d.D, ls='-', marker=mk, ms=3, color='k', label=f'$\\gamma={ga:g}$, level and trend news')
a.set_yscale('log'); a.set_xlabel('half-life of the detrended reference gap (years)'); a.set_ylabel('distance $D$')
a.legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_crra_reference_trend.pdf'), bbox_inches='tight')
pd.set_option('display.width', 250)
print(Fd.round(3).to_string()); print(Yd.round(3).to_string()); print(Cd.to_string())
