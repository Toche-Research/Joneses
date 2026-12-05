"""Three checks of the evidence of Section 2: the persistence of saving in the local projections, the leave-one-out
regional-growth instrument, and the post-2008 slope of advanced economies on a window that ends in 2019.

Run:  python3 persistence_and_regional_iv.py      (after analysis.py, lp_growth_path.py and robustness.py; about ten seconds)

Reads out/data/panel.csv (analysis.py's annual panel), out/data/panel_ext.csv and out/data/panel5_ext.csv (the
extended annual panel and the five-year panel with the regional instrument, written by build_panel_ext.py and
robustness.py), out/data/results.json, out/data/robustness.json and out/data/lp_growth_on_growth.csv (for the
asserted reproductions below).
Writes out/data/persistence_iv.json, ../out/tables/tbl_rob_lp_order.tex, ../out/tables/tbl_rob_iv_regional.tex and
../out/macros/persistence_numbers.tex. Nothing in an existing output is overwritten.

1. Persistence. National saving is far more persistent than growth. If saving were a random walk whose
   innovation is merely correlated with growth in the same year, the projection of Figure 1,
       s_{t+h} - s_{t-1} = a_i + t_t + b_h g_t + c1 s_{t-1} + c2 s_{t-2} + d1 g_{t-1} + d2 g_{t-2} + e,
   would give b_h close to b_0 at every horizon: a "decade of higher saving" from persistence alone. The first
   check is the same projection with s_t added to the controls (the ordering in which saving comes first within the
   year). The coefficient on g_t then measures the change in saving after year t that growth in year t predicts,
   given the level saving has already reached; it is identically zero at h = 0. It is not zero at later horizons
   under the random-walk benchmark unless growth is serially uncorrelated given the controls: if the change in
   saving of year t+j is b_0 g_{t+j} plus noise, the coefficient is b_0 times the sum over j = 1..h of b^g_j, the
   projection of growth on its own shock (the projection of lp_growth_path.py, recomputed and asserted equal).
   That benchmark is computed. The second check adds the realized growth of years t+1 to t+h to the controls,
   which removes the co-movement of later saving with later growth; the coefficient on g_t is then the further
   saving that growth in year t predicts at given later growth. The symmetric check, growth on saving with g_t
   added, is reported for the other direction. Standard errors: Driscoll-Kraay as in Figure 1 (rule-of-thumb
   truncation), and clustered by country. The panel persistence of saving is the sum of the coefficients of a
   within AR(2) of saving with country and year effects.
2. Regional growth. Mean growth of the other countries of the same World Bank region and period (computed in
   robustness.py, which reports the five-year estimate without oil exporters and financial centers in Table E.4 of the working paper).
   Here the same estimator (econ_ext.iv_fe: 2SLS after the two-way within transformation, country-clustered
   standard errors, cluster-robust first-stage F, Anderson-Rubin set on the grid of robustness.py with its two ends
   located by bisection) is applied to all countries, to ten-year averages, and with the terms-of-trade controls of
   Table E.3 of the working paper. The instrument is nearly common within a region and period, so the standard error, the first-stage F
   and the Anderson-Rubin set are also computed with errors clustered two ways, by country and by region x period.
3. The post-2008 window. The last period of Table B.2 of the working paper, 2008-2023, contains the five-year cell 2018-2022, which includes
   2020-2021. The same regression on 2008-2019 (cells 2008-2012 and 2013-2017; the cell 2018-2019 has fewer than
   three years and is dropped, as every cell with fewer than three years is) is reported beside it; analysis.py
   writes it as a row of Table B.2 of the working paper.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from econ import demean, ols, fe_regression                      # noqa: E402
from econ_ext import averages, iv_fe, fe_ols, ar_end, ar_round_out   # noqa: E402
from oilfin import OIL_FIN                                       # noqa: E402

DAT = os.path.join(HERE, 'out', 'data')
TAB = os.path.join(HERE, '..', 'out', 'tables')
MAC = os.path.join(HERE, '..', 'out', 'macros')
for d_ in (TAB, MAC):
    os.makedirs(d_, exist_ok=True)
H = 10
RES = json.load(open(os.path.join(DAT, 'results.json')))
ROB = json.load(open(os.path.join(DAT, 'robustness.json')))
OUT = {}


def star(b, s):
    z = abs(b / s)
    return '***' if z > 2.576 else '**' if z > 1.96 else '*' if z > 1.645 else ''


# ====================================================================== 1. persistence of saving
P = pd.read_csv(os.path.join(DAT, 'panel.csv'))
LP = P[P.year >= 1950].sort_values(['iso', 'year']).copy()


def lp(df, y, x, extra_now=False, extra_future=False, H=H):
    """The projection of econ.local_projections (y_{t+h} - y_{t-1} on x_t, two lags of y and x, country and year
    effects, Driscoll-Kraay errors with the rule-of-thumb truncation), with y_t added to the controls if extra_now,
    and x_{t+1}, ..., x_{t+h} as well if extra_future.
    Returns b, the Driscoll-Kraay and the country-clustered s.e., n and the number of countries at each horizon."""
    d = df.copy()
    gb = d.groupby('iso')
    for l_ in (1, 2):
        d[f'{y}_l{l_}'] = gb[y].shift(l_)
        d[f'{x}_l{l_}'] = gb[x].shift(l_)
    ctrl = [f'{y}_l1', f'{y}_l2', f'{x}_l1', f'{x}_l2']
    if extra_now:
        d[f'{y}_now'] = d[y]
        ctrl = [f'{y}_now'] + ctrl
    rows = []
    for h in range(H + 1):
        d['lhs'] = gb[y].shift(-h) - d[f'{y}_l1']
        if extra_now and h == 0:
            rows.append((h, 0.0, np.nan, np.nan, np.nan, np.nan))       # identically zero: y_t is on both sides
            continue
        fut = []
        if extra_future:
            for j in range(1, h + 1):
                d[f'{x}_f{j}'] = gb[x].shift(-j)
                fut.append(f'{x}_f{j}')
        rdk = fe_regression(d, 'lhs', [x] + ctrl + fut, se='dk')
        rcl = fe_regression(d, 'lhs', [x] + ctrl + fut, se='cluster')
        assert abs(rdk['b'][0] - rcl['b'][0]) < 1e-12
        rows.append((h, rdk['b'][0], rdk['se'][0], rcl['se'][0], rdk['n'], rdk['countries']))
    return pd.DataFrame(rows, columns=['h', 'beta', 'se_dk', 'se_cl', 'n', 'countries'])


base_s = lp(LP, 's_nat', 'g')
base_g = lp(LP, 'g', 's_nat')
# reproduction of Figure 1 (econ.local_projections, stored in results.json)
assert np.allclose(base_s.beta, RES['lp_s']['beta'], atol=1e-10) and np.allclose(base_s.se_dk, RES['lp_s']['se'], atol=1e-10)
assert np.allclose(base_g.beta, RES['lp_g']['beta'], atol=1e-10) and np.allclose(base_g.se_dk, RES['lp_g']['se'], atol=1e-10)
alt_s = lp(LP, 's_nat', 'g', extra_now=True)
alt_g = lp(LP, 'g', 's_nat', extra_now=True)
fut_s = lp(LP, 's_nat', 'g', extra_now=True, extra_future=True)


def growth_on_growth(df):
    """b^g_h: the projection of growth on its own shock, g_{t+h} - g_{t-1} on g_t with the controls of Figure 1
    (lp_growth_path.py, whose stored output is asserted equal below)."""
    d = df.copy()
    gb = d.groupby('iso')
    for l_ in (1, 2):
        d[f's_l{l_}'] = gb['s_nat'].shift(l_)
        d[f'g_l{l_}'] = gb['g'].shift(l_)
    out = []
    for h in range(H + 1):
        d['lhs'] = gb['g'].shift(-h) - d['g_l1']
        out.append(fe_regression(d, 'lhs', ['g', 's_l1', 's_l2', 'g_l1', 'g_l2'], se='dk')['b'][0])
    return np.array(out)


bg = growth_on_growth(LP)
assert np.allclose(bg, pd.read_csv(os.path.join(DAT, 'lp_growth_on_growth.csv')).beta, atol=1e-10)
# the s_t-controlled coefficient if saving moved only with growth of the same year: b_0 sum_{j=1..h} b^g_j
null_s = np.r_[0.0, base_s.beta[0] * np.cumsum(bg[1:])]

# panel persistence: within AR(2) of saving and of growth with country and year effects, country-clustered s.e.
pers = {}
for v in ('s_nat', 'g'):
    d = LP.copy()
    gb = d.groupby('iso')
    d['l1'] = gb[v].shift(1)
    d['l2'] = gb[v].shift(2)
    r = fe_regression(d, v, ['l1', 'l2'])
    a = np.array([1.0, 1.0])
    pers[v] = dict(sum=float(r['b'].sum()), se=float(np.sqrt(a @ r['V'] @ a)), n=r['n'], countries=r['countries'],
                   b=[float(x) for x in r['b']])

OUT['lp'] = {k: v.to_dict('list') for k, v in
             (('saving_on_growth', base_s), ('growth_on_saving', base_g),
              ('saving_on_growth_saving_first', alt_s), ('growth_on_saving_growth_first', alt_g),
              ('saving_on_growth_saving_first_later_growth_controlled', fut_s))}
OUT['lp']['growth_on_growth'] = [float(v) for v in bg]
OUT['lp']['saving_first_benchmark_contemporaneous_only'] = [float(v) for v in null_s]
OUT['persistence'] = pers

# ====================================================================== 2. the regional-growth instrument
A5 = pd.read_csv(os.path.join(DAT, 'panel5_ext.csv'))
A5['ex'] = ~A5.iso.isin(OIL_FIN)
grid = np.round(np.arange(-3, 4.0001, 0.005), 3)                 # the grid of robustness.py


def ivrow(d, z, exog=()):
    r = iv_fe(d, 's_nat', 'g', [z], exog=list(exog), ar_grid=grid)
    dd = d.dropna(subset=['s_nat', 'g', z] + list(exog))
    o = fe_ols(dd, 's_nat', ['g'] + list(exog))
    ar = r['ar']
    return dict(b=float(r['b'][0]), se=float(r['se'][0]), se_dk=float(r['se_dk'][0]), F=float(r['fs_F']),
                fs_b=float(r['fs_b'][0]), fs_se=float(r['fs_se'][0]), n=int(r['n']), countries=int(r['countries']),
                ols=float(o['b'][0]), ols_se=float(o['se'][0]),
                ar=['empty'] if ar[0] == 'empty' else [float(ar[0]), float(ar[1]), bool(ar[2]), bool(ar[3])],
                ar_exact=None if ar[0] == 'empty' else [float(v) for v in r['ar_exact']])


def twoway_se(d, z, exog=()):
    """2SLS standard error of the slope clustered two ways, by country and by region x period (Cameron, Gelbach and
    Miller 2011: V_country + V_region-period - V_heteroskedastic, with the same small-sample factor as cluster_se for
    each), because the instrument is nearly common within a region and period. Same estimate as iv_fe (asserted)."""
    from econ import fe_dof
    cols = ['s_nat', 'g', z] + list(exog)
    dd = d.dropna(subset=cols + ['region']).copy()
    dd = dd[dd.groupby('iso').s_nat.transform('size') > 1]
    Z = demean(dd, cols)
    y, x, zz, w = Z[:, 0], Z[:, [1]], Z[:, [2]], Z[:, 3:]
    Zf = np.column_stack([zz, w]); X = np.column_stack([x, w])
    pi, _ = ols(x[:, 0], Zf); Xh = np.column_stack([Zf @ pi, w])
    b = np.linalg.solve(Xh.T @ X, Xh.T @ y); u = y - X @ b
    n, k = Xh.shape; dk = fe_dof(dd); B = np.linalg.pinv(Xh.T @ Xh)

    def V(groups):
        g = pd.factorize(groups)[0]; G = g.max() + 1
        S = np.zeros((G, k)); np.add.at(S, g, Xh * u[:, None])
        adj = (G / (G - 1) if G < n else 1.0) * (n - 1) / (n - k - dk)
        return adj * B @ (S.T @ S) @ B
    rp = dd.region.astype(str) + '_' + dd.year.astype(str)
    Vt = V(dd.iso.to_numpy()) + V(rp.to_numpy()) - V(np.arange(n))
    return float(b[0]), float(np.sqrt(max(Vt[0, 0], 0.0))), int(rp.nunique())


def twoway_fs_ar(d, z, exog=(), twoway=True):
    """First-stage F and Anderson-Rubin 95% set of the slope with errors clustered two ways, by country and by
    region x period (the variance of twoway_se, applied to the first stage and to the regression of y - b0 x on
    the instrument). With twoway=False the errors are clustered by country only, which reproduces iv_fe (asserted
    below). The set is found on the grid of robustness.py and its two ends by bisection."""
    from econ import fe_dof
    cols = ['s_nat', 'g', z] + list(exog)
    dd = d.dropna(subset=cols + ['region']).copy()
    dd = dd[dd.groupby('iso').s_nat.transform('size') > 1]
    Z = demean(dd, cols)
    y, x, Zf = Z[:, 0], Z[:, 1], Z[:, 2:]
    n, k = Zf.shape; dk = fe_dof(dd); B = np.linalg.pinv(Zf.T @ Zf)
    rp = pd.factorize((dd.region.astype(str) + '_' + dd.year.astype(str)).to_numpy())[0]
    iso = pd.factorize(dd.iso.to_numpy())[0]; b0row = B[0]

    def V(e, g):
        G = g.max() + 1
        S = np.column_stack([np.bincount(g, weights=Zf[:, c] * e, minlength=G) for c in range(k)])
        adj = (G / (G - 1) if G < n else 1.0) * (n - 1) / (n - k - dk)
        return adj * float(b0row @ (S.T @ S) @ b0row)

    def var(e):
        return V(e, iso) + V(e, rp) - V(e, np.arange(n)) if twoway else V(e, iso)

    pi, v = ols(x, Zf)
    F = float(pi[0] ** 2 / var(v))

    def accept(b0):
        c, e = ols(y - b0 * x, Zf)
        return c[0] ** 2 / var(e) <= 3.841
    acc = np.array([accept(b0) for b0 in grid])
    assert acc.any() and not (acc[0] or acc[-1])                     # a bounded, non-empty set
    i0 = int(np.argmax(acc)); i1 = len(acc) - 1 - int(np.argmax(acc[::-1]))
    assert acc[i0:i1 + 1].all()                                      # an interval
    return F, [ar_end(accept, grid[i0], grid[i0 - 1]), ar_end(accept, grid[i1], grid[i1 + 1])]


IVR = {}
IVR['reg5_ex'] = ivrow(A5[A5.ex], 'g_reg')
stored = ROB['iv']['reg5_ex']                                     # Table E.4 of the working paper, row "Regional growth"
assert abs(IVR['reg5_ex']['b'] - stored['b']) < 1e-10 and IVR['reg5_ex']['n'] == stored['n']
IVR['reg5_all'] = ivrow(A5, 'g_reg')
IVR['reg5_ex_tot'] = ivrow(A5[A5.ex], 'g_reg', exog=('tot', 'dtot'))
# ten-year averages (at least six years per cell), leave-one-out regional mean, as for five-year averages in robustness.py
X = pd.read_csv(os.path.join(DAT, 'panel_ext.csv'))
A10 = averages(X, ['s_nat', 'g'], width=10, min_years=6)
A10 = A10.merge(X[['iso', 'region']].drop_duplicates('iso'), on='iso', how='left')
grp = A10.dropna(subset=['g', 'region']).groupby(['region', 'year']).g
A10['_sum'] = grp.transform('sum')
A10['_cnt'] = grp.transform('count')
A10['g_reg'] = ((A10._sum - A10.g) / (A10._cnt - 1)).where(A10._cnt >= 3)
A10['ex'] = ~A10.iso.isin(OIL_FIN)
IVR['reg10_ex'] = ivrow(A10[A10.ex], 'g_reg')
for k, d, ex_ in (('reg5_ex', A5[A5.ex], ()), ('reg5_all', A5, ()), ('reg5_ex_tot', A5[A5.ex], ('tot', 'dtot')),
                  ('reg10_ex', A10[A10.ex], ())):
    b2, s2, nrp = twoway_se(d, 'g_reg', ex_)
    assert abs(b2 - IVR[k]['b']) < 1e-10, (k, b2, IVR[k]['b'])
    IVR[k]['se_2way'] = s2; IVR[k]['region_periods'] = nrp
    F1, ar1 = twoway_fs_ar(d, 'g_reg', ex_, twoway=False)             # country-clustered: iv_fe's own F and set
    assert abs(F1 - IVR[k]['F']) < 1e-8 * IVR[k]['F'] and np.allclose(ar1, IVR[k]['ar_exact'], atol=1e-8), (k, F1, ar1)
    IVR[k]['F_2way'], IVR[k]['ar_2way'] = twoway_fs_ar(d, 'g_reg', ex_)
assert IVR['reg10_ex']['ar_2way'][0] > 0 > IVR['reg5_ex']['ar_2way'][0]     # the prose: the ten-year set excludes zero
OUT['iv_regional'] = IVR

# ====================================================================== 3. the post-2008 window of Table B.2 of the working paper
ADV = ['AUS', 'AUT', 'BEL', 'CAN', 'CHE', 'DEU', 'DNK', 'ESP', 'FIN', 'FRA', 'GBR', 'IRL', 'ITA', 'JPN', 'NLD', 'NOR',
       'NZL', 'PRT', 'SWE', 'USA']
era = {}
for a, b_ in ((2008, 2023), (2008, 2019)):
    d = averages(P[P.iso.isin(ADV)], ['s_nat', 'g'], width=5, start=a, end=b_, min_years=3)
    r = fe_regression(d, 's_nat', ['g'])
    era[f'{a}_{b_}'] = dict(b=float(r['b'][0]), se=float(r['se'][0]), n=int(r['n']), countries=int(r['countries']),
                            periods=sorted(int(y) for y in r['data'].year.unique()))
assert abs(era['2008_2023']['b'] - RES['era_2008']['b']) < 1e-10
OUT['era'] = era

json.dump(OUT, open(os.path.join(DAT, 'persistence_iv.json'), 'w'), indent=1, default=float)

# ====================================================================== tables
HDR = ('% generated by code/empirics/persistence_and_regional_iv.py from out/data/panel.csv (Global Macro Database '
       '2025-01); do not edit')
L = [HDR, '$h$ & \\multicolumn{3}{c}{Saving on growth} & \\multicolumn{4}{c}{Saving on growth, $s_t$ controlled} & '
     '\\multicolumn{3}{c}{$s_t$ and later growth controlled} & \\multicolumn{3}{c}{Growth on saving, $g_t$ controlled} \\\\',
     ' & $b_h$ & [DK] & (cl.) & $b_h$ & [DK] & (cl.) & $b_0\\sum b^g_j$ & $b_h$ & [DK] & (cl.) & $b_h$ & [DK] & (cl.) \\\\ \\midrule']
for h in range(H + 1):
    c = []
    for t in (base_s, alt_s, fut_s, alt_g):
        b, sdk, scl = t.beta[h], t.se_dk[h], t.se_cl[h]
        if h == 0 and t is not base_s:
            c += ['0', '', '']
        else:
            c += [f'{b:.3f}{star(b, sdk)}', f'[{sdk:.3f}]', f'({scl:.3f})']
        if t is alt_s:
            c += ['0' if h == 0 else f'{null_s[h]:.3f}']
    L.append(f'{h} & ' + ' & '.join(c) + ' \\\\')
L.append('\\midrule')
L.append(f"\\multicolumn{{14}}{{l}}{{Persistence (sum of the coefficients of a within AR(2), country and year effects): "
         f"saving {pers['s_nat']['sum']:.3f} ({pers['s_nat']['se']:.3f}), growth {pers['g']['sum']:.3f} "
         f"({pers['g']['se']:.3f})}} \\\\")
open(os.path.join(TAB, 'tbl_rob_lp_order.tex'), 'w').write('\n'.join(L) + '\n\\bottomrule\n')


def arfmt(q, key='ar_exact'):
    """An Anderson-Rubin set: its two ends, located by bisection, rounded outward at two decimals."""
    if q['ar'][0] == 'empty':
        return 'empty'
    return (f"[{ar_round_out(q[key][0], -1)}, {ar_round_out(q[key][1], 1)}]"
            + ('' if (q['ar'][2] and q['ar'][3]) else '$^{\\dagger}$'))


HDR2 = ('% generated by code/empirics/persistence_and_regional_iv.py from out/data/panel5_ext.csv and panel_ext.csv '
        '(Global Macro Database 2025-01; Penn World Table 10.01; WDI regions as bundled in the GMD repository); do not edit')
L = [HDR2, 'Sample & 2SLS & (s.e.) & [DK s.e.] & \\{two-way s.e.\\} & AR 95\\% set & AR set, two-way & First stage & $F$ & $F$, two-way & OLS, same rows & Obs. & Countries \\\\ \\midrule']
for k, lab in (('reg5_ex', 'Five-year averages, without oil exporters and financial centers'),
               ('reg5_all', 'Five-year averages, all countries'),
               ('reg10_ex', 'Ten-year averages, without oil exporters and financial centers'),
               ('reg5_ex_tot', 'Five-year, without oil exporters and financial centers, terms-of-trade controls')):
    q = IVR[k]
    dk = '' if k.startswith('reg10') else f"[{q['se_dk']:.3f}]"
    L.append(f"{lab} & {q['b']:.3f}{star(q['b'], q['se'])} & ({q['se']:.3f}) & {dk} & \\{{{q['se_2way']:.3f}\\}} & {arfmt(q)} & {arfmt(q, 'ar_2way')} & "
             f"{q['fs_b']:.3f}{star(q['fs_b'], q['fs_se'])} & {q['F']:.1f} & {q['F_2way']:.1f} & {q['ols']:.3f} & {q['n']} & {q['countries']} \\\\")
open(os.path.join(TAB, 'tbl_rob_iv_regional.tex'), 'w').write('\n'.join(L) + '\n\\bottomrule\n')

# ====================================================================== macros (rounded as in text_numbers.py: first to the
# three decimals the tables print, then to the precision of the prose, so that the prose is the table entry rounded)
from decimal import Decimal, ROUND_HALF_UP, ROUND_FLOOR, ROUND_CEILING


def rnd(x, d, mode=ROUND_HALF_UP):
    if d < 3 and mode == ROUND_HALF_UP:
        x = Decimal(repr(float(x))).quantize(Decimal('0.001'), rounding=ROUND_HALF_UP)
    s = str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=mode))
    return s if float(s) != 0 else s.lstrip('-')


M = ['%% generated by empirics/persistence_and_regional_iv.py; do not edit']


def mac(n, v):
    M.append('\\newcommand{\\%s}{%s}' % (n, v))


mac('enPersS', rnd(pers['s_nat']['sum'], 2)); mac('enPersG', rnd(pers['g']['sum'], 2))
late = alt_s.beta[1:H + 1]
mac('enAltSOne', rnd(alt_s.beta[1], 2)); mac('enAltSOneSE', rnd(alt_s.se_dk[1], 2))
mac('enAltSMin', rnd(late.min(), 2)); mac('enAltSMax', rnd(late.max(), 2))
mac('enAltSTen', rnd(alt_s.beta[H], 2))
nsig_dk = int(sum(abs(b / s) > 1.96 for b, s in zip(alt_s.beta[1:], alt_s.se_dk[1:])))
nsig_cl = int(sum(abs(b / s) > 1.96 for b, s in zip(alt_s.beta[1:], alt_s.se_cl[1:])))
mac('enAltSNsigDK', str(nsig_dk)); mac('enAltSNsigCL', str(nsig_cl))
# the prose says: significant at every horizon with Driscoll-Kraay errors, and at every horizon but one with clustered
assert nsig_dk == H and nsig_cl == H - 1, (nsig_dk, nsig_cl)
fail = [h for h in range(1, H + 1) if abs(alt_s.beta[h] / alt_s.se_cl[h]) <= 1.96]
mac('enAltSClFailH', str(fail[0]))
assert all(abs(b / s) < 1.96 for b, s in zip(alt_g.beta[1:H], alt_g.se_dk[1:H]))     # no later growth, h = 1..9
mac('enAltGOne', rnd(alt_g.beta[1], 2)); mac('enAltGMin', rnd(alt_g.beta[1:].min(), 2)); mac('enAltGMax', rnd(alt_g.beta[1:].max(), 2))
mac('enLPsIncrOne', rnd(base_s.beta[1] - base_s.beta[0], 2))
# the benchmark b_0 sum b^g_j (saving moving only with growth of the same year) and the projection with later growth
# among the controls
mac('enNullSOne', rnd(null_s[1], 2)); mac('enNullSFive', rnd(null_s[5], 2)); mac('enNullSTen', rnd(null_s[H], 2))
mac('enNullSLateMin', rnd(null_s[5:].min(), 2)); mac('enNullSLateMax', rnd(null_s[5:].max(), 2))
mac('enGonGOne', rnd(bg[1], 2))
mac('enFutSEarlyMin', rnd(fut_s.beta[1:6].min(), 2)); mac('enFutSEarlyMax', rnd(fut_s.beta[1:6].max(), 2))
mac('enFutSTen', rnd(fut_s.beta[H], 2))
sig_cl = [h for h in range(1, H + 1) if abs(fut_s.beta[h] / fut_s.se_cl[h]) > 1.96]
sig_dk = [h for h in range(1, H + 1) if abs(fut_s.beta[h] / fut_s.se_dk[h]) > 1.96]
early = [h for h in sig_cl if h <= 5]
mac('enFutSSigClEarly', ', '.join(f'${h}$' for h in early[:-1]) + f' and ${early[-1]}$')
# the prose says: significant in year ten with either error; no significant coefficient in years six to nine with
# clustered errors; with Driscoll-Kraay errors, significant also at the horizons listed
assert H in sig_cl and H in sig_dk and not [h for h in sig_cl if 6 <= h <= 9] and set(sig_cl) <= set(sig_dk), (sig_cl, sig_dk)
more = [h for h in sig_dk if h not in sig_cl]
assert len(more) >= 2
mac('enFutSSigDKMore', ', '.join(f'$h={h}$' for h in more[:-1]) + f' and $h={more[-1]}$')
assert fut_s.beta[1:6].min() > 0
for k, stem in (('reg5_ex', 'Five'), ('reg5_all', 'FiveAll'), ('reg10_ex', 'Ten'), ('reg5_ex_tot', 'FiveTot')):
    q = IVR[k]
    mac(f'enReg{stem}', rnd(q['b'], 2)); mac(f'enReg{stem}SE', rnd(q['se'], 2)); mac(f'enReg{stem}F', rnd(q['F'], 0))
    mac(f'enReg{stem}OLS', rnd(q['ols'], 2)); mac(f'enReg{stem}SEtwo', rnd(q['se_2way'], 2))
    mac(f'enReg{stem}SEdk', rnd(q['se_dk'], 2))
    mac(f'enReg{stem}Ftwo', rnd(q['F_2way'], 0))
    if q['ar'][0] != 'empty':                       # the two ends, located by bisection, rounded outward
        mac(f'enReg{stem}ARlo', ar_round_out(q['ar_exact'][0], -1)); mac(f'enReg{stem}ARhi', ar_round_out(q['ar_exact'][1], 1))
    mac(f'enReg{stem}ARtwolo', ar_round_out(q['ar_2way'][0], -1)); mac(f'enReg{stem}ARtwohi', ar_round_out(q['ar_2way'][1], 1))
mac('enEraToNineteen', rnd(era['2008_2019']['b'], 2)); mac('enEraToNineteenSE', rnd(era['2008_2019']['se'], 2))
mac('enEraSinceCrisisSE', rnd(era['2008_2023']['se'], 2))
open(os.path.join(MAC, 'persistence_numbers.tex'), 'w').write('\n'.join(M) + '\n')

pd.set_option('display.width', 200)
print('\n'.join(M))
print('benchmark b_0 sum b^g_j, h = 1..10:', ' '.join(f'{v:.4f}' for v in null_s[1:]))
print('later growth controlled, significant at 5%: clustered h =', sig_cl, '; Driscoll-Kraay h =', sig_dk)
for nm, t in (('saving on growth', base_s), ('saving on growth, s_t controlled', alt_s), ('growth on saving', base_g),
              ('growth on saving, g_t controlled', alt_g), ('saving on growth, s_t and g_{t+1..t+h} controlled', fut_s)):
    print('\n' + nm); print(t.round(4).to_string(index=False))
print(json.dumps({k: v for k, v in OUT.items() if k != 'lp'}, indent=1, default=float))
