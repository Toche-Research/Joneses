"""Figure, table and numbers of the economy with a gradually adjusting reference (crra_transition_reference.jl and
crra_transition_reference_linear.jl, through make_reference_lp.py), for the section "A reference level that adjusts
gradually" of the paper and its Online Appendix section.
Run after make_reference_lp.py and crra_transition_reference.jl.
Reads out/data/linear/{reference_lp,reference_fits}.csv, out/data/transitions/reference_na4000*.csv,
out/data/linear/lp_model.csv (the baseline's term (iv) off rows) and the data's projections in ../empirics/out/data/.
Writes ../out/figures/fig_crra_reference.pdf, ../out/tables/tbl_crra_reference.tex and ../out/macros/reference_numbers.tex.
Usage: python3 make_reference_figures.py

Units as in make_transition_figures.py: projection coefficients in percentage points of the saving rate per point of
growth; nonlinear transitions in percentage points of the saving rate relative to the initial steady state."""
import numpy as np, pandas as pd, os, glob
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import figstyle as style
style.setup()
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
LND = os.path.join(HERE, 'out', 'data', 'linear'); TRD = os.path.join(HERE, 'out', 'data', 'transitions')
TEX = os.path.join(HERE, '..', 'out', 'tables'); FIG = os.path.join(HERE, '..', 'out', 'figures'); MAC = os.path.join(HERE, '..', 'out', 'macros')
for _d in (TEX, FIG, MAC): os.makedirs(_d, exist_ok=True)
LPs = pd.read_csv(os.path.join(HERE, '..', 'empirics', 'out', 'data', 'lp_saving_on_growth.csv'))
L = pd.read_csv(os.path.join(LND, 'reference_lp.csv')); F = pd.read_csv(os.path.join(LND, 'reference_fits.csv'))
LM = pd.read_csv(os.path.join(LND, 'lp_model.csv'))
H = 10; hh = np.arange(H + 1); DTH = 0.0625; G0 = 0.02; GEN = 0.005   # GEN: the 'generational' speed quoted in the text
halflife = lambda nu: np.log(2) / (nu + G0)      # of the detrended reference's gap to detrended consumption (see make_reference_lp.py)
fs = [f for f in glob.glob(os.path.join(TRD, 'reference_na4000*.csv')) if os.path.getsize(f) > 0]
NL = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(subset=['experiment', 'gamma', 'theta', 'nu', 'h'], keep='last') if fs else None

def lp(ga, nu): return L[(L.gamma == ga) & (L.theta == 1.0) & (L.nu == nu)].sort_values('h').b_saving.to_numpy()
def lpoff(ga): return LM[(LM.gamma == ga) & (LM.theta == 1.0) & (LM.keepingup == 'off') & (LM.dt == DTH) & (LM.process == 'jump_me') & (LM.estimator == 'panel')].sort_values('h').b_saving.to_numpy()
def fit(ga): return F[(F.gamma == ga) & (F.theta == 1.0)].sort_values('nu')
GAS = sorted(F.gamma.unique())
best = {ga: fit(ga).iloc[0][['nu_grid', 'nu_quad', 'halflife_quad', 'D_grid', 'D_quad', 'D_inf']].to_dict() for ga in GAS}
# the grid point closest (in log nu) to the minimizer of D, the slowest speed on the grid, and the speed at which
# the year-0 coefficient peaks; and the half-life at which D first falls below its nu -> infinity value (linear
# interpolation in log half-life), going from fast to slow references
def nu_hat(ga):
    f = fit(ga); fn = f[np.isfinite(f.nu)]
    return float(fn.nu.iloc[int(np.argmin(np.abs(np.log(fn.nu) - np.log(best[ga]['nu_quad']))))])
slow = {ga: float(fit(ga)[np.isfinite(fit(ga).nu)].nu.min()) for ga in GAS}
def nu_peak(ga):
    fn = fit(ga)[np.isfinite(fit(ga).nu)]; return float(fn.nu.iloc[int(np.argmax(fn.b0.to_numpy()))])
def cross_halflife(ga):
    f = fit(ga); fn = f[np.isfinite(f.nu)].sort_values('halflife'); Di = float(f[np.isinf(f.nu)].D.iloc[0])
    x = np.log(fn.halflife.to_numpy()); y = fn.D.to_numpy() - Di
    for i in range(1, len(y)):
        if y[i - 1] > 0 and y[i] <= 0:
            return float(np.exp(x[i - 1] + (x[i] - x[i - 1]) * y[i - 1] / (y[i - 1] - y[i])))
    return np.nan
CK = pd.read_csv(os.path.join(LND, 'reference_checks.csv')) if os.path.exists(os.path.join(LND, 'reference_checks.csv')) else None

# ------------------------------------------------------------------ figure
col = {2.0: style.BLUE, 4.0: style.ORANGE}
fig, ax = plt.subplots(1, 3, figsize=(9, 3.4))
ax[1].sharey(ax[0])   # panels (a) and (b) on one y-scale, so the same data line looks the same in both
for a, ga in zip(ax[:2], GAS):
    a.fill_between(LPs.h, LPs.beta - 1.96 * LPs.se, LPs.beta + 1.96 * LPs.se, color='0.82', lw=0)
    a.plot(LPs.h, LPs.beta, 'k-o', ms=3, lw=1, label='data (95\\% band)')
    npk = nu_peak(ga); hpk = halflife(npk); hsl = halflife(GEN)
    a.plot(hh, lp(ga, np.inf), '-', color=col[ga], lw=1.6, marker='s', ms=3, label='reference: current average ($\\nu\\to\\infty$)')
    a.plot(hh, lp(ga, npk), linestyle=style.DASH, color=col[ga], lw=1.6, marker='^', ms=3, label=f'half-life {hpk:.1f} years')
    a.plot(hh, lp(ga, GEN), linestyle=style.DASHDOT, color=col[ga], lw=1.2, label=f'half-life {hsl:.0f} years')
    a.axhline(0, color='grey', lw=0.5)
    a.text(0.97, 0.95, f'$\\gamma={ga:.0f}$, $\\theta=1$', transform=a.transAxes, ha='right', va='top')
    a.text(0.97, 0.03, f'half-lives {hpk:.1f} and {hsl:.0f} years', transform=a.transAxes, ha='right', va='bottom', fontsize=style.ANNOT)
    a.set_xticks(range(0, 11, 2)); a.set_xlabel('years after the shock')
    a.set_title(f'({"ab"[GAS.index(ga)]}) saving on growth, $\\gamma={ga:.0f}$')
# one y-range for (a) and (b), wide enough for every line of both panels
ytop = max(float(np.nanmax(l.get_ydata())) for a in ax[:2] for l in a.get_lines())
ax[0].set_ylim(-0.07, ytop + 0.03)
ax[0].set_ylabel('saving rate (percentage points)')
a = ax[2]
for ga in GAS:
    f = fit(ga); fn = f[np.isfinite(f.nu)].sort_values('halflife')
    a.plot(fn.halflife, fn.D, '-', color=col[ga], lw=1.6, marker='s' if ga == 2 else '^', ms=3, label=f'$\\gamma={ga:.0f}$')
    a.axhline(float(f[np.isinf(f.nu)].D.iloc[0]), color=col[ga], lw=0.8, ls=style.DASH)
a.set_xscale('log'); a.set_xlabel('half-life of the reference gap, $\\ln 2/(\\nu+g)$ (years)'); a.set_ylabel('distance to the data, $D$')
a.set_title('(c) fit against the adjustment speed'); a.legend(fontsize=style.TICK, frameon=False, loc='upper right', handlelength=2.0)   # solid lines: a short sample suffices
h_, l_ = ax[0].get_legend_handles_labels()
l_ = [l_[0], l_[1], 'half-life at the peak response (dashed)', f'half-life of {halflife(GEN):.0f} years (dash-dot)']
fig.legend(h_, l_, fontsize=style.TICK, frameon=False, loc='lower center', ncol=2)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(FIG, 'fig_crra_reference.pdf'), bbox_inches='tight')

# ------------------------------------------------------------------ table
HS = [0, 1, 3, 5, 10]
T = ['% generated by crra/make_reference_figures.py; do not edit',
     ' & & & \\multicolumn{6}{c}{Saving on growth (projection)} & \\multicolumn{4}{c}{Permanent rise in growth} \\\\',
     '\\cmidrule(lr){4-9}\\cmidrule(lr){10-13}',
     '$\\gamma$ & $\\nu$ & half-life & ' + ' & '.join(f'$h={h}$' for h in HS) + ' & $D$ & year 0 & year 10 & year 30 & above $s_0$ \\\\ \\midrule']
def nl(ga, nu):
    if NL is None: return ['', '', '', '']
    d = NL[(NL.experiment == 'permanent') & (NL.gamma == ga) & (NL.theta == 1.0) & (np.isclose(NL.nu, nu) | (np.isinf(NL.nu) & np.isinf(nu)))].sort_values('h')
    if not len(d): return ['', '', '', '']
    ds = d.ds_pp.to_numpy(); above = d.h[ds > 0]
    return [f'{ds[0]:.2f}', f'{ds[10]:.2f}', f'{ds[30]:.2f}', f'{int(above.iloc[0])}' if len(above) else '--']
TABLE_NUS = [np.inf, 3.0, 1.0, 0.3, 0.1, 0.05, 0.025, 0.015, 0.005, 0.001]     # the rows shown; every speed is in the csv
for ga in GAS:
    f = fit(ga); f = f[[any(np.isclose(n, v) or (np.isinf(n) and np.isinf(v)) for v in TABLE_NUS) for n in f.nu]]
    for _, r in f.sort_values('nu', ascending=False).iterrows():
        b = lp(ga, r.nu); nus = '$\\infty$' if np.isinf(r.nu) else f'{r.nu:g}'; hl = '0' if np.isinf(r.nu) else f'{r.halflife:.1f}'
        T.append(f'{ga:.0f} & {nus} & {hl} & ' + ' & '.join(f'{b[h]:.2f}' for h in HS) + f' & {r.D:.0f} & ' + ' & '.join(nl(ga, r.nu)) + ' \\\\')
    b = lpoff(ga)
    T.append(f'{ga:.0f} & \\multicolumn{{2}}{{l}}{{term (iv) off}} & ' + ' & '.join(f'{b[h]:.2f}' for h in HS) + ' & ' + f'{float(np.sum((b - LPs.beta.to_numpy()) ** 2 / LPs.se.to_numpy() ** 2)):.0f}' + ' & & & & \\\\')
    T.append('\\midrule')
T[-1] = '\\midrule'
T.append('\\multicolumn{3}{l}{data} & ' + ' & '.join(f'{LPs.beta[h]:.2f}' for h in HS) + ' & & & & & \\\\')
T.append('\\multicolumn{3}{l}{(s.e.)} & ' + ' & '.join(f'({LPs.se[h]:.2f})' for h in HS) + ' & & & & & \\\\ \\bottomrule')
open(os.path.join(TEX, 'tbl_crra_reference.tex'), 'w').write('\n'.join(T) + '\n')

# ------------------------------------------------------------------ macros
M = ['% generated by crra/make_reference_figures.py; do not edit']
def mac(k, v, fmt='{:.2f}'): M.append(f'\\newcommand{{\\ref{k}}}{{{fmt.format(v)}}}')
name = {2.0: 'Two', 4.0: 'Four'}
for ga in GAS:
    n = name[ga]; nh = nu_hat(ga); b = lp(ga, nh); bi = lp(ga, np.inf); f = fit(ga); r = f[f.nu == nh].iloc[0]
    mac(n + 'NuHat', nh, '{:g}'); mac(n + 'Halflife', halflife(nh), '{:.1f}'); mac(n + 'NuQuad', best[ga]['nu_quad'], '{:.3f}')
    mac(n + 'HalflifeQuad', best[ga]['halflife_quad'], '{:.1f}')
    mac(n + 'D', r.D, '{:.0f}'); mac(n + 'Dinf', best[ga]['D_inf'], '{:.0f}'); mac(n + 'q', r.q, '{:.3f}')
    for h, w in ((0, 'zero'), (1, 'one'), (5, 'five'), (10, 'ten')):
        mac(n + 'P' + w, b[h]); mac(n + 'PInf' + w, bi[h])
    # the hump: the largest year-0 coefficient on the grid and the nu at which it occurs
    fn = f[np.isfinite(f.nu)]; i = int(np.argmax(fn.b0.to_numpy()))
    mac(n + 'PeakBzero', fn.b0.iloc[i]); mac(n + 'PeakNu', fn.nu.iloc[i], '{:g}'); mac(n + 'PeakHalflife', fn.halflife.iloc[i], '{:.1f}')
    mac(n + 'SlowNu', slow[ga], '{:g}'); mac(n + 'SlowBzero', float(fn[fn.nu == slow[ga]].b0.iloc[0])); mac(n + 'SlowBten', float(fn[fn.nu == slow[ga]].b10.iloc[0]))
    bs = lp(ga, slow[ga]); mac(n + 'SlowMaxSE', float(np.max(np.abs(bs - LPs.beta.to_numpy()) / LPs.se.to_numpy())), '{:.1f}')
    mac(n + 'SlowD', float(fn[fn.nu == slow[ga]].D.iloc[0]), '{:.0f}')
    bg = lp(ga, GEN); rg = f[np.isclose(f.nu, GEN)].iloc[0]
    mac(n + 'GenBzero', bg[0]); mac(n + 'GenBone', bg[1]); mac(n + 'GenBten', bg[10]); mac(n + 'GenD', rg.D, '{:.0f}')
    mac(n + 'GenMaxSE', float(np.max(np.abs(bg - LPs.beta.to_numpy()) / LPs.se.to_numpy())), '{:.1f}')
    mac(n + 'OffBzero', lpoff(ga)[0]); mac(n + 'OffD', float(np.sum((lpoff(ga) - LPs.beta.to_numpy()) ** 2 / LPs.se.to_numpy() ** 2)), '{:.0f}')
    mac(n + 'CrossHalflife', cross_halflife(ga), '{:.0f}')
    if NL is not None:
        nls = NL[(NL.experiment == 'permanent') & (NL.gamma == ga) & np.isfinite(NL.nu)].nu.min()
        v = nl(ga, nls); mac(n + 'PermSlowZero', float(v[0])); mac(n + 'PermSlowThirty', float(v[2]))
        M.append(f'\\newcommand{{\\ref{n}PermSlowCross}}{{{v[3]}}}')
    # the nonlinear permanent rise, baseline and fitted
    for tag, nu in (('Inf', np.inf),):
        v = nl(ga, nu)
        if v[0]:
            mac(n + 'Perm' + tag + 'Zero', float(v[0])); mac(n + 'Perm' + tag + 'Ten', float(v[1])); mac(n + 'Perm' + tag + 'Thirty', float(v[2]))
            M.append(f'\\newcommand{{\\ref{n}Perm{tag}Cross}}{{{v[3]}}}')
mac('GenNu', GEN, '{:g}'); mac('GenHalflife', halflife(GEN), '{:.0f}')
if NL is not None:
    nls = NL[(NL.experiment == 'permanent') & np.isfinite(NL.nu)].nu.min(); mac('NLSlowHalflife', halflife(nls), '{:.0f}'); mac('NLSlowNu', nls, '{:g}')
mac('SlowHalflife', halflife(slow[GAS[0]]), '{:.0f}'); mac('SlowNu', slow[GAS[0]], '{:g}'); mac('LimitHalflife', halflife(0.0), '{:.0f}'); hc = CK.max_abs_diff_b_saving.max() if CK is not None and len(CK) else 1e-9
M.append(f'\\newcommand{{\\refHorizonCheck}}{{10^{{{int(np.ceil(np.log10(hc)))}}}}}')     # an upper bound, as a power of ten
mac('DataZero', LPs.beta[0]); mac('DataOne', LPs.beta[1]); mac('DataTen', LPs.beta[10])
mac('MCseMax', np.ceil(L.mcse_saving.max() * 1e3) / 1e3, '{:.3f}'); mac('NGrid', int(fit(GAS[0])[np.isfinite(fit(GAS[0]).nu)].shape[0]), '{:d}')
open(os.path.join(MAC, 'reference_numbers.tex'), 'w').write('\n'.join(M) + '\n')
print('\n'.join(M)); print('\n'.join(T))
