"""The paper's headline regression run on model panels: the within-country slope of the saving rate on growth with
five-year (and ten-year) averages and country and period fixed effects, estimated on simulated panels of the isoelastic
economy with the estimator code and the sample pattern of the data. Feeds the last sentence of the paragraph "Reading
the development gradient" of the paper and the paragraph "The five-year regression on model panels" of the
working paper, through ../out/macros/fiveyear_numbers.tex and ../out/tables/tbl_fiveyear_slope.tex.

What is simulated. The model panels are those of make_transition_lp.py and make_reference_lp.py: once a year, at a date
drawn uniformly within the year, news of a permanent jump in the level of technology (size iid N(0,1) points); the
economy responds to first order (the fine-grid response files out/linear/F_*.bin of crra_transition_linear.jl and
F_ref_*.bin of crra_transition_reference_linear.jl); annual growth is the change in the annual average of log GDP,
measured with the error u_t - u_{t-1}, var(u) = q, with q the value fitted for that economy by those two scripts
(out/data/linear/fits.csv and reference_fits.csv; nothing is fitted here); the saving rate is the annual average,
measured without error. The annual responses are truncated at 60 years and each country has a burn-in of 60 years, as
in those scripts (a check with 150 years is written to the csv for the slow reference).

What is estimated. Each replication is a panel with the countries and years of the data: every country of
empirics/out/data/panel.csv, years 1950 to 2019, with the model's growth where the data have growth and the model's
saving rate where the data have national saving, and missing elsewhere. The panel is then treated exactly as the data
are: non-overlapping averages from 1950 (five years with at least three observations, as in analysis.py; ten years
with at least six, as in robustness.py), and saving on growth with country and period effects by
econ.fe_regression, the function that produces the paper's Table 1. Model countries are independent, so the period
effects absorb nothing systematic; they are kept because the data's regression has them.
Reported: the mean over R replications, the standard deviation across replications and the Monte Carlo standard error
of the mean.

Checks written to out/data/linear/fiveyear_checks.csv:
  (1) the same two functions applied to the data reproduce the stored slope of Table 1 (results.json, pooled_s_nat);
  (2) for every economy, the annual local projection of make_transition_lp.py / make_reference_lp.py (same panels,
      seed and number of replications as there) recomputed from the response files on disk reproduces the stored
      coefficients of out/data/linear/lp_model.csv / reference_lp.csv at every horizon;
  (3) for the slow reference, the slopes with responses of 150 instead of 60 years, on the same draws (burn-in of 150
      years in both);
  (4) the regression is computed in every replication by fixed linear maps (class Within), which is the same
      estimator written once for the data's pattern of missing observations; on the first five replications of every
      economy it is compared with econ.fe_regression applied to the averaged panel.

Economies: the six economies of the paper (gamma = 2, 4; theta = 0, 1/2, 1; reference = current average consumption),
and theta = 1 with a reference that adjusts at nu = 0.005 (the speed used in the text) and at nu = 0.001 (the slowest
computed).

Writes out/data/linear/fiveyear_slopes.csv, fiveyear_checks.csv, ../out/macros/fiveyear_numbers.tex and
../out/tables/tbl_fiveyear_slope.tex (Table I.2 of the working paper).
Usage: python3 make_fiveyear_slope.py [R]        (R replications; the paper uses 10000)
       python3 make_fiveyear_slope.py --tables   (no simulation: the macros and the table from the stored csv files)"""
import numpy as np, pandas as pd, os, sys, glob, json
from scipy.signal import fftconvolve
HERE = os.path.dirname(os.path.abspath(__file__)); LIN = os.path.join(HERE, 'out', 'linear')
LND = os.path.join(HERE, 'out', 'data', 'linear'); EMP = os.path.join(HERE, '..', 'empirics')
MAC = os.path.join(HERE, '..', 'out', 'macros'); os.makedirs(MAC, exist_ok=True)
sys.path.insert(0, EMP); from econ import fe_regression
TABLES_ONLY = len(sys.argv) > 1 and sys.argv[1] == '--tables'
R = int(sys.argv[1]) if len(sys.argv) > 1 and not TABLES_ONLY else 10000
DT = 0.0625; H = 10; GEN = 0.005; SLOW = 0.001; SEED = 20261110
PAN = pd.read_csv(os.path.join(EMP, 'out', 'data', 'panel.csv'))
RES = json.load(open(os.path.join(EMP, 'out', 'data', 'results.json')))
FITS = pd.read_csv(os.path.join(LND, 'fits.csv')); RFITS = pd.read_csv(os.path.join(LND, 'reference_fits.csv'))
LPM = pd.read_csv(os.path.join(LND, 'lp_model.csv')); RLP = pd.read_csv(os.path.join(LND, 'reference_lp.csv'))

# ---------------------------------------------------------------- the data's sample pattern and the data's regression
def averages(df, cols, width=5, start=1950, end=2019, min_years=3):
    """Non-overlapping averages, as in empirics/analysis.py (five years, at least three observations) and
    empirics/robustness.py (ten years, at least six)."""
    d = df[(df.year >= start) & (df.year <= end)].copy()
    d['period'] = start + ((d.year - start) // width) * width
    agg = d.groupby(['iso', 'period'])[cols].agg(['mean', 'count'])
    out = pd.DataFrame({c: agg[(c, 'mean')].where(agg[(c, 'count')] >= min_years) for c in cols}).reset_index()
    return out.rename(columns={'period': 'year'})

def slope(df, width):
    A = averages(df, ['s_nat', 'g'], width=width, min_years=3 if width == 5 else 6)
    r = fe_regression(A, 's_nat', ['g'])
    return float(r['b'][0]), float(r['se'][0]), int(r['n']), int(r['countries'])

Y0, Y1 = 1950, 2019; NY = Y1 - Y0 + 1
D = PAN[(PAN.year >= Y0) & (PAN.year <= Y1)][['iso', 'year', 'g', 's_nat']]
D = D[D.groupby('iso').g.transform('count').gt(0) | D.groupby('iso').s_nat.transform('count').gt(0)]
ISO = np.sort(D.iso.unique()); N = len(ISO); ci = {c: i for i, c in enumerate(ISO)}
row_i = D.iso.map(ci).to_numpy(); row_t = (D.year - Y0).to_numpy()
has_g = D.g.notna().to_numpy(); has_s = D.s_nat.notna().to_numpy()
FRAME = D[['iso', 'year']].reset_index(drop=True)

def model_panel(G, S):
    """A panel with the data's countries, years and missing values, and the model's growth and saving."""
    d = FRAME.copy()
    d['g'] = np.where(has_g, G[row_i, row_t], np.nan); d['s_nat'] = np.where(has_s, S[row_i, row_t], np.nan)
    return d

# ---------------------------------------------------------------- annual responses, as in make_transition_lp.py
def load(tag):
    fx = glob.glob(os.path.join(LIN, f'{tag}_x_*.bin')); fs = glob.glob(os.path.join(LIN, f'{tag}_s_*.bin'))
    if not fx or not fs: return None
    nt, M = map(int, fx[0].rsplit('_', 1)[1][:-4].split('x'))
    rd = lambda f: np.fromfile(f, dtype=np.float64).reshape((M, nt)).T                   # Julia writes column-major
    return rd(fx[0]), rd(fs[0])

def annual_from_path(x, s, k, dt, J):
    spy = int(round(1 / dt)); n = J * spy
    xs = np.r_[np.zeros(k), x][:n].reshape(J, spy).mean(1); ss = np.r_[np.zeros(k), s][:n].reshape(J, spy).mean(1)
    return np.diff(np.r_[0.0, xs]), ss

def responses(Rr, dt, J=60):
    """Level jump at the first fine step: annual growth and saving responses for each within-year date of the news."""
    X, S = Rr; x = X[:, 0]; s = S[:, 0]; spy = int(round(1 / dt))
    out = [annual_from_path(x, s, k, dt, J) for k in range(spy)]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])

def simulate(rg, rs, q, rng, burn=60):
    """One replication: N independent countries, NY years after a burn-in. Returns measured growth and saving (N x NY)."""
    spy = rg.shape[0]; m = NY + burn
    eps = rng.standard_normal((N, m)); k = rng.integers(0, spy, (N, m)); z = rng.standard_normal((N, m + 1))
    E = np.zeros((spy, N, m)); E[k, np.arange(N)[:, None], np.arange(m)[None, :]] = eps
    G = fftconvolve(E, rg[:, None, :], axes=2)[:, :, :m].sum(0); S = fftconvolve(E, rs[:, None, :], axes=2)[:, :, :m].sum(0)
    return (G + np.sqrt(q) * np.diff(z, axis=1))[:, burn:], S[:, burn:]

class Within:
    """The same regression as slope(), written as fixed linear maps. The cells that enter the regression depend only on
    which observations are missing, which is the data's pattern in every replication, so the averaging and the two-way
    within transformation are computed once: A_g and A_s average the annual observations into the valid cells, and
    P = I - D D^+ projects off the country and period dummies D. The slope is (P g)'(P s)/(P g)'(P g). Checked against
    slope(), that is against econ.fe_regression, on the first replications of every economy (check 4)."""
    def __init__(self, width):
        self.width = width; min_years = 3 if width == 5 else 6
        cell = row_i * 1000 + (row_t // width)                                   # country and period of each annual row
        cg = np.bincount(cell, weights=has_g, minlength=cell.max() + 1); cs = np.bincount(cell, weights=has_s, minlength=cell.max() + 1)
        ok = (cg >= min_years) & (cs >= min_years)
        per_country = np.bincount(np.flatnonzero(ok) // 1000, minlength=N)       # singletons are dropped, as in fe_regression
        ok &= per_country[np.arange(len(ok)) // 1000] > 1
        ids = np.flatnonzero(ok); pos = -np.ones(len(ok), dtype=int); pos[ids] = np.arange(len(ids)); n = len(ids)
        self.n = n; self.countries = len(np.unique(ids // 1000))
        self.rg = np.flatnonzero(has_g & ok[cell]); self.cg = pos[cell[self.rg]]; self.wg = 1 / cg[cell[self.rg]]
        self.rs = np.flatnonzero(has_s & ok[cell]); self.cs = pos[cell[self.rs]]; self.ws = 1 / cs[cell[self.rs]]
        ci_, pi_ = np.unique(ids // 1000, return_inverse=True)[1], np.unique(ids % 1000, return_inverse=True)[1]
        Dm = np.zeros((n, ci_.max() + 1 + pi_.max() + 1)); Dm[np.arange(n), ci_] = 1; Dm[np.arange(n), ci_.max() + 1 + pi_] = 1
        U, sv, _ = np.linalg.svd(Dm, full_matrices=False); U = U[:, sv > 1e-8 * sv.max()]      # the dummies have rank one less
        assert U.shape[1] == Dm.shape[1] - 1                                    # than their number: a connected panel
        self.P = np.eye(n) - U @ U.T
    def slope(self, G, S):
        g = np.bincount(self.cg, weights=G[row_i[self.rg], row_t[self.rg]] * self.wg, minlength=self.n)
        s = np.bincount(self.cs, weights=S[row_i[self.rs], row_t[self.rs]] * self.ws, minlength=self.n)
        pg = self.P @ g; return float(pg @ s / (pg @ g))
W5, W10 = Within(5), Within(10); FAST_CHECK = []

def slopes(rg, rs, q, R, burn=60, verify=5):
    rng = np.random.default_rng(SEED); out = np.zeros((R, 2))
    for r in range(R):
        G, S = simulate(rg, rs, q, rng, burn)
        out[r] = W5.slope(G, S), W10.slope(G, S)
        if r < verify:                                                           # check 4: the paper's estimation code
            d = model_panel(G, S); FAST_CHECK.append(max(abs(out[r, 0] - slope(d, 5)[0]), abs(out[r, 1] - slope(d, 10)[0])))
    return out

# ---------------------------------------------------------------- the annual projection of the two LP scripts (check 2)
LENGTHS = PAN[PAN.year >= 1950].dropna(subset=['g', 's_nat']).groupby('iso').size().to_numpy()
def lp_panel(rg, rs, q, R=50, seed=12345, burn=60):
    """Mean over R replications of the coefficients b_h (h = 0..10) of the saving projection, with the panels, the seed
    and the within estimator of make_transition_lp.py (class Panels there)."""
    rng = np.random.default_rng(seed); spy = rg.shape[0]; B = []
    for r in range(R):
        ser = []
        for L in LENGTHS:
            m = L + burn; eps = rng.standard_normal(m); k = rng.integers(0, spy, m); z = rng.standard_normal(m + 1)
            G = np.zeros(m); S = np.zeros(m)
            for kk in range(spy):
                e = eps * (k == kk)
                if e.any(): G += fftconvolve(e, rg[kk])[:m]; S += fftconvolve(e, rs[kk])[:m]
            ser.append((G[burn:] + np.sqrt(q) * np.diff(z)[burn:], S[burn:]))
        b = []
        for h in range(H + 1):
            Xa, Ys = [], []
            for G, S in ser:
                T = len(G)
                if T - h <= 3: continue
                t = np.arange(2, T - h); X = np.column_stack([G[t], S[t - 1], S[t - 2], G[t - 1], G[t - 2]])
                ys = S[t + h] - S[t - 1]; Xa.append(X - X.mean(0)); Ys.append(ys - ys.mean())
            b.append(np.linalg.lstsq(np.vstack(Xa), np.concatenate(Ys), rcond=None)[0][0])
        B.append(b)
    return np.array(B).mean(0)

# ---------------------------------------------------------------- economies
NAME = {0.0: 'Std', 0.5: 'Half', 1.0: 'Rel'}; NUM = {2.0: 'Two', 4.0: 'Four'}
ECON = []                                                   # (macro stem, gamma, theta, nu, file tag, q, stored b_h)
for ga in (2.0, 4.0):
    for th in (0.0, 0.5, 1.0):
        q = float(FITS[(FITS.gamma == ga) & (FITS.theta == th)].q.iloc[0])
        b = LPM[(LPM.gamma == ga) & (LPM.theta == th) & (LPM.process == 'jump_me') & (LPM.estimator == 'panel')
                & (LPM.keepingup == 'on') & (LPM.dt == DT)].sort_values('h').b_saving.to_numpy()
        ECON.append((NUM[ga] + NAME[th], ga, th, np.inf, f'F_{ga:g}-{th:g}_dt{DT:g}_T100_ku', q, b))
    for nm, nu in (('Gen', GEN), ('Slow', SLOW)):
        f = RFITS[(RFITS.gamma == ga) & (RFITS.theta == 1.0) & np.isclose(RFITS.nu, nu)].iloc[0]
        b = RLP[(RLP.gamma == ga) & (RLP.theta == 1.0) & np.isclose(RLP.nu, nu)].sort_values('h').b_saving.to_numpy()
        ECON.append((NUM[ga] + nm, ga, 1.0, nu, f'F_ref_{ga:g}-1_nu{nu:g}_dt{DT:g}_T{int(f["T"])}', float(f.q), b))

checks = []
b5, se5, n5, c5 = slope(D, 5); b10, se10, n10, c10 = slope(D, 10)
stored = RES['pooled_s_nat']
assert abs(b5 - stored['b']) < 1e-9 and n5 == stored['n'] and c5 == stored['countries'], (b5, n5, c5, stored)
checks.append(dict(check='data_five_year_slope_vs_results_json', economy='data', value=abs(b5 - stored['b'])))
assert (W5.n, W5.countries, W10.n, W10.countries) == (n5, c5, n10, c10), (W5.n, W5.countries, W10.n, W10.countries)
print(f'data: five-year slope {b5:.4f} ({se5:.4f}), n = {n5}, {c5} countries [stored {stored["b"]:.4f}]; '
      f'ten-year slope, all rows {b10:.4f} ({se10:.4f}), n = {n10}, {c10} countries', flush=True)

rows = []
for stem, ga, th, nu, tag, q, bst in ([] if TABLES_ONLY else ECON):
    Rr = load(tag)
    if Rr is None:
        print(f'{stem}: no response file {tag}_*.bin in {LIN}; skipped', flush=True); continue
    rg, rs = responses(Rr, DT)
    blp = lp_panel(rg, rs, q); dlp = float(np.max(np.abs(blp - bst))) if len(bst) == H + 1 else np.nan
    checks.append(dict(check='annual_projection_vs_stored_max_abs_diff', economy=stem, value=dlp))
    k0 = len(FAST_CHECK); A = slopes(rg, rs, q, R)
    checks.append(dict(check='fixed_linear_maps_vs_fe_regression_max_abs_diff', economy=stem, value=max(FAST_CHECK[k0:])))
    assert max(FAST_CHECK[k0:]) < 1e-8, max(FAST_CHECK[k0:])
    rec = dict(economy=stem, gamma=ga, theta=th, nu=nu, q=q, R=R, lp_b0=blp[0], lp_check=dlp)
    for j, w in enumerate((5, 10)):
        rec[f'slope{w}'] = A[:, j].mean(); rec[f'sd{w}'] = A[:, j].std(ddof=1); rec[f'mcse{w}'] = A[:, j].std(ddof=1) / np.sqrt(R)
    rows.append(rec)
    print(f'{stem}: five-year {rec["slope5"]:.4f} (sd {rec["sd5"]:.3f}, MC s.e. {rec["mcse5"]:.4f}); ten-year {rec["slope10"]:.4f} '
          f'(sd {rec["sd10"]:.3f}, MC s.e. {rec["mcse10"]:.4f}); year-0 projection {blp[0]:.4f}, max |diff| to stored {dlp:.1e}', flush=True)
    if np.isfinite(nu) and int(tag.rsplit('_T', 1)[1]) >= 200:          # check 3: longer responses and burn-in
        Rc = min(R, 2000); rgl, rsl = responses(Rr, DT, J=150)            # same draws for both: burn-in of 150 years
        Al = slopes(rgl, rsl, q, Rc, burn=150); As = slopes(rg, rs, q, Rc, burn=150)
        for j, w in enumerate((5, 10)):
            checks.append(dict(check=f'slope{w}_responses_150_years_minus_60_years_same_draws', economy=stem,
                               value=float(np.mean(Al[:, j] - As[:, j]))))
        print(f'   responses of 150 against 60 years ({Rc} replications, same draws, burn-in 150 years): five-year '
              f'{Al[:, 0].mean():.4f} against {As[:, 0].mean():.4f}, ten-year {Al[:, 1].mean():.4f} against {As[:, 1].mean():.4f}', flush=True)
if TABLES_ONLY:
    S = pd.read_csv(os.path.join(LND, 'fiveyear_slopes.csv')); CK = pd.read_csv(os.path.join(LND, 'fiveyear_checks.csv')); R = int(S.R.iloc[0])
else:
    S = pd.DataFrame(rows); S.to_csv(os.path.join(LND, 'fiveyear_slopes.csv'), index=False)
    CK = pd.DataFrame(checks); CK.to_csv(os.path.join(LND, 'fiveyear_checks.csv'), index=False)

# ---------------------------------------------------------------- macros
M = ['% generated by crra/make_fiveyear_slope.py; do not edit']
for _, r in S.iterrows():
    for w, nm in ((5, 'Five'), (10, 'Ten')):
        M.append(f'\\newcommand{{\\fy{r.economy}{nm}}}{{{r[f"slope{w}"]:.2f}}}')
        M.append(f'\\newcommand{{\\fy{r.economy}{nm}SD}}{{{r[f"sd{w}"]:.2f}}}')
up = lambda v: np.ceil(v * 1e3) / 1e3                                   # upper bounds, rounded up
M.append(f'\\newcommand{{\\fyNReps}}{{{R:,d}}}'.replace(',', '{,}'))
M.append(f'\\newcommand{{\\fyMCseMax}}{{{up(max(S.mcse5.max(), S.mcse10.max())):.3f}}}')
M.append(f'\\newcommand{{\\fyMCseFiveMax}}{{{up(S.mcse5.max()):.3f}}}')
trunc = CK[CK.check.str.contains('responses_150_years')].value.abs()            # check 3: the truncation of the responses
M.append(f'\\newcommand{{\\fySlowTruncMax}}{{{up(trunc.max()):.3f}}}')
lpck = CK[CK.check == 'annual_projection_vs_stored_max_abs_diff'].value.max()        # check 2, as a power of ten (upper bound)
M.append(f'\\newcommand{{\\fyLPCheck}}{{10^{{{int(np.ceil(np.log10(max(lpck, 1e-16))))}}}}}')
M.append(f'\\newcommand{{\\fyDataFive}}{{{b5:.2f}}}')
M.append(f'\\newcommand{{\\fyDataTenAllRows}}{{{b10:.2f}}}')
M.append(f'\\newcommand{{\\fyCountries}}{{{c5}}}')
M.append(f'\\newcommand{{\\fyDataTenAllRowsSE}}{{{se10:.2f}}}'); M.append(f'\\newcommand{{\\fyDataFiveSE}}{{{se5:.2f}}}')
open(os.path.join(MAC, 'fiveyear_numbers.tex'), 'w').write('\n'.join(M) + '\n')

# ---------------------------------------------------------------- Table I.2 of the working paper
TAB = os.path.join(HERE, '..', 'out', 'tables'); os.makedirs(TAB, exist_ok=True)
halflife = lambda nu: np.log(2) / (nu + 0.02)
T = ['% generated by crra/make_fiveyear_slope.py; do not edit',
     '$\\gamma$ & $\\theta$ & $\\kappa$ & reference & five-year & (s.d.) & ten-year & (s.d.) \\\\ \\midrule']
for _, r in S.iterrows():
    ref = 'current average' if np.isinf(r.nu) else f'half-life {halflife(r.nu):.0f} years'
    T.append(f'{r.gamma:.0f} & {r.theta:g} & {r.theta + (1 - r.theta) * r.gamma:g} & {ref} & {r.slope5:.2f} & ({r.sd5:.2f}) & {r.slope10:.2f} & ({r.sd10:.2f}) \\\\')
T.append('\\midrule')
T.append(f'\\multicolumn{{4}}{{l}}{{Data (clustered s.e.)}} & {b5:.2f} & ({se5:.2f}) & {b10:.2f} & ({se10:.2f}) \\\\')
th = lambda n: f'{n:,d}'.replace(',', '{,}')
T.append(f'\\multicolumn{{4}}{{l}}{{Observations, countries}} & {th(n5)} & {c5} & {th(n10)} & {c10} \\\\ \\bottomrule')
open(os.path.join(TAB, 'tbl_fiveyear_slope.tex'), 'w').write('\n'.join(T) + '\n')
pd.set_option('display.width', 250); print(S.round(4).to_string()); print(CK.to_string())
