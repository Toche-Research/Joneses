"""Figure, table and numbers of the CRRA transitions (crra_transition.jl), against the local projections.
Produces Figure 3 of the main text (fig_crra_transition.pdf), the Online Appendix table "Transitions of the isoelastic
economy" (tbl_crra_transition.tex) and the Online Appendix table of the three news processes (tbl_crra_transition_oa.tex), and
transition_numbers.tex, the LaTeX macros for every transition number quoted in the main text and the Online Appendix.
Run after crra_transition.jl and its check scripts, and after make_transition_lp.py.
Reads out/data/transitions/{summary,paths}_<tag>.csv, ../empirics/out/data/lp_saving_on_growth.csv and lp_growth_on_growth.csv.
Writes out/figures/fig_crra_transition.pdf, out/tables/tbl_crra_transition.tex, out/macros/transition_numbers.tex
and out/data/transitions/annual_<tag>.csv. Usage: python3 make_transition_figures.py [tag] (default moll_na4000_T200_dt0.25).

Units. Model: annual averages over [h, h+1) of the gross national saving rate s = 1 - C/Y (= gross saving / output),
minus its initial steady-state value, in percentage points, after a growth path g_t = 2% + 0.01 beta_h (a one-point,
0.01, growth shock and its estimated propagation). Data: beta_h of the LP of the saving rate (a fraction) on growth (a
fraction), i.e. percentage points of saving per one point of growth; 95% bands = beta_h +/- 1.96 Driscoll-Kraay s.e.
Model GDP growth: log change of annual output A_t Y_t (A_t = exp of cumulated g), minus 2%, in points."""
import numpy as np, pandas as pd, os, sys
import os as _os, sys as _sys  # put code/ on the path, so figstyle imports from any subdirectory
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import figstyle as style  # selects the pgf backend; must precede pyplot
style.setup()
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); TR = os.path.join(HERE, 'out', 'transitions')   # logs
TRD = os.path.join(HERE, 'out', 'data', 'transitions')                                            # produced data
TEX = os.path.join(HERE, '..', 'out', 'tables'); FIG = os.path.join(HERE, '..', 'out', 'figures')
MAC = os.path.join(HERE, '..', 'out', 'macros')        # generated macro definitions
for _d in (TR, TRD, TEX, FIG, MAC):
    os.makedirs(_d, exist_ok=True)
tag = sys.argv[1] if len(sys.argv) > 1 else 'moll_na4000_T200_dt0.25'
import glob
# the main run and any runs of single cases with the same settings (files <kind>_<tag>_<γ>-<θ>.csv)
def load(kind):
    fs = [os.path.join(TRD, f'{kind}_{tag}.csv')] + sorted(glob.glob(os.path.join(TRD, f'{kind}_{tag}_*-*.csv')))
    d = pd.concat([pd.read_csv(f) for f in fs if os.path.exists(f)], ignore_index=True)
    keys = ['experiment', 'gamma', 'theta'] if kind == 'summary' else ['case', 'gamma', 'theta', 't']
    return d.drop_duplicates(subset=keys, keep='last')
S = load('summary'); P = load('paths')
LPs = pd.read_csv(os.path.join(HERE, '..', 'empirics', 'out', 'data', 'lp_saving_on_growth.csv'))
LPg = pd.read_csv(os.path.join(HERE, '..', 'empirics', 'out', 'data', 'lp_growth_on_growth.csv'))
H = 10; g0 = 0.02

def annual(d, col, h):
    x = d[(d.t >= h - 1e-9) & (d.t < h + 1 - 1e-9)]; dt = np.diff(np.r_[d.t.to_numpy(), d.t.iloc[-1] + (d.t.iloc[1] - d.t.iloc[0])])
    dt = pd.Series(dt, index=d.index)[x.index]
    return float((x[col] * dt).sum() / dt.sum())

def gdp_growth(d, Y0):
    """Annual GDP growth minus g0 (points): GDP_t = A_t Y_t with log A_t = int_0^t g (A integrated exactly within each
    time step, Y at the step's value); year -1 on the initial balanced path (Y = Y0)."""
    t = d.t.to_numpy(); dt = t[1] - t[0]; g = d.g.to_numpy(); logA = np.r_[0, np.cumsum(g * dt)][:-1]
    flow = np.exp(logA) * d.Y.to_numpy() * (np.exp(g * dt) - 1) / g
    Yann = [np.sum(flow[(t >= h - 1e-9) & (t < h + 1 - 1e-9)]) for h in range(H + 1)]
    Ym1 = Y0 * (1 - np.exp(-g0)) / g0
    lg = np.log(np.r_[Ym1, Yann]); return 100 * (np.diff(lg) - g0)

def gdp_growth_eoy(d):
    """GDP growth from the start to the end of each year, log(A Y)(h+1) - log(A Y)(h), minus g0 (points)."""
    t = d.t.to_numpy(); dt = t[1] - t[0]; logA = np.r_[0, np.cumsum(d.g.to_numpy() * dt)]; Y = d.Y.to_numpy()
    n = lambda h: int(round(h / dt))
    return [100 * (logA[n(h + 1)] - logA[n(h)] + np.log(Y[n(h + 1)] / Y[n(h)]) - g0) for h in range(H + 1)]

rows = []
for (ex, ga, th), d in P.groupby(['case', 'gamma', 'theta']):
    d = d.sort_values('t'); s = S[(S.experiment == ex) & (S.gamma == ga) & (S.theta == th)].iloc[0]
    Y0 = d.Y.iloc[0]  # K0 is predetermined, so Y at t = 0 is the initial steady-state output
    gg = gdp_growth(d, Y0) if ex == 'lp' else [np.nan] * (H + 1)
    ge = gdp_growth_eoy(d) if ex == 'lp' else [np.nan] * (H + 1)
    for h in range(H + 1):
        rows.append(dict(experiment=ex, gamma=ga, theta=th, h=h, ds=100 * (annual(d, 's', h) - s.s0_ss),
                         ds_inv=100 * (annual(d, 's_inv', h) - s.s0_ss), g_model=100 * (annual(d, 'g', h) - g0), gdp_growth=gg[h], gdp_growth_eoy=ge[h]))
A = pd.DataFrame(rows); A.to_csv(os.path.join(TRD, f'annual_{tag}.csv'), index=False)
# permanent shock: year at which the saving rate first exceeds its initial level, from the annual averages to 60 years
perm = {}
for (ga, th), d in P[P.case == 'permanent'].groupby(['gamma', 'theta']):
    d = d.sort_values('t'); s = S[(S.experiment == 'permanent') & (S.gamma == ga) & (S.theta == th)].iloc[0]
    yrs = [annual(d, 's', h) - s.s0_ss for h in range(60)]
    cross = next((h for h, x in enumerate(yrs) if x > 0), None)
    half = next((h for h, x in enumerate(yrs) if x - yrs[0] >= 0.5 * (s.sT_ss - s.s0_ss - yrs[0])), None)
    perm[(ga, th)] = dict(impact=100 * yrs[0], y5=100 * yrs[5], y10=100 * yrs[10], y25=100 * yrs[25], lr=100 * (s.sT_ss - s.s0_ss), cross=cross, half=half)

if tag != 'moll_na4000_T200_dt0.25':                                 # other runs: annual responses only
    pd.set_option('display.width', 220)
    print(A.pivot_table(index=['experiment', 'gamma', 'theta'], columns='h', values='ds').round(3).to_string())
    print(pd.DataFrame(perm).T.round(3).to_string()); sys.exit(0)

# ------------------------------------------------------------------ matched GDP growth (crra_transition_matched.jl)
Mf = os.path.join(TRD, 'matched_na4000.csv') if tag == 'moll_na4000_T200_dt0.25' else ''
MA = None
if Mf and os.path.exists(Mf):
    m = pd.read_csv(Mf); m = m[m.iteration == m.groupby(['gamma', 'theta']).iteration.transform('max')]
    if len(m.groupby(['gamma', 'theta'])) == 6:
        MA = m.rename(columns={'ds_pp': 'ds'})

# ------------------------------------------------------------------ LP on model annual data (make_transition_lp.py)
LND = os.path.join(HERE, 'out', 'data', 'linear')                                                 # produced data
LM = pd.read_csv(os.path.join(LND, 'lp_model.csv')); FT = pd.read_csv(os.path.join(LND, 'fits.csv'))
TQ = pd.read_csv(os.path.join(LND, 'tau_sensitivity.csv'))
DTH = 0.0625                                                         # time step of the headline results
kap = lambda ga, th: th + (1 - th) * ga
def lpm(ga, th, ku='on', col='b_saving', process='jump_me', est='panel', dt=DTH):
    d = LM[(LM.gamma == ga) & (LM.theta == th) & (LM.keepingup == ku) & (LM.dt == dt) & (LM.process == process) & (LM.estimator == est)].sort_values('h')
    return d[col].to_numpy()
dist = lambda v: float(np.sum((v - LPs.beta.to_numpy()) ** 2 / LPs.se.to_numpy() ** 2))

# ------------------------------------------------------------------ figure
col = {2.0: style.BLUE, 4.0: style.ORANGE}; ls = {2.0: '-', 4.0: style.DASH}   # the project's two
# categorical slots. These were the Okabe-Ito blue and vermillion, which is a colourblind-safe
# pair, but it was the only place in this paper using it; the project palette separates at least
# as well under simulated protanopia and has a wider lightness gap, so it survives greyscale.
fig, ax = plt.subplots(1, 3, figsize=(9, 3.4), sharey=True)
hh = np.arange(H + 1)
COINCIDE = 0.01   # where the two model lines of a panel differ by less than this (points), draw one line
coincide = {}
for a, th in zip(ax, [0.0, 0.5, 1.0]):
    a.fill_between(LPs.h, LPs.beta - 1.96 * LPs.se, LPs.beta + 1.96 * LPs.se, color='0.82', lw=0)
    a.plot(LPs.h, LPs.beta, 'k-o', ms=3, lw=1, label='data (95% band)')
    coincide[th] = float(np.abs(lpm(2.0, th) - lpm(4.0, th)).max()) < COINCIDE
    if coincide[th]:
        # with theta=1 the gamma=2 and gamma=4 responses agree to within 0.01 point at every horizon, so two
        # lines would sit on top of each other; one line in the third hue (diamonds) is drawn and the caption says so
        a.plot(hh, lpm(2.0, th), '-', color=style.AQUA, lw=1.6, marker='D', ms=3, label='model, $\\gamma=2$ and $4$ (coincide)')
    for ga in (2.0, 4.0):
        if not coincide[th]:
            a.plot(hh, lpm(ga, th), linestyle=ls[ga], color=col[ga], lw=1.6, marker='s' if ga == 2 else '^', ms=3, label=f'model, $\\gamma={ga:.0f}$')
        if th > 0:   # dash-dot, thinner, no markers: not dotted
            a.plot(hh, lpm(ga, th, 'off'), linestyle=style.DASHDOT, color=col[ga], lw=1.2, label=f'(iv) off, $\\gamma={ga:.0f}$')
    lab = {0.0: r'$\theta=0$: $\kappa=\gamma$', 0.5: r'$\theta=1/2$: $\kappa=(1+\gamma)/2$', 1.0: r'$\theta=1$: $\kappa=1$'}[th]
    a.axhline(0, color='grey', lw=0.5); a.text(0.97, 0.95, lab, transform=a.transAxes, ha='right', va='top')
    a.set_xticks(range(0, 11, 2)); a.set_xlabel('years after the shock')
ax[0].set_ylabel('saving rate (percentage points)')
# the key: every line of the middle panel (which has all five kinds), plus the single line of a panel whose model lines coincide
h_, l_ = ax[1].get_legend_handles_labels()
for a in ax:
    for h, l in zip(*a.get_legend_handles_labels()):
        if l not in l_: h_.append(h); l_.append(l)
print('model lines coincide (max |gamma=2 - gamma=4| < %.2f):' % COINCIDE, coincide)
fig.legend(h_, l_, fontsize=style.TICK, frameon=False, loc='lower center', ncol=3)
fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(os.path.join(FIG, 'fig_crra_transition.pdf'), bbox_inches="tight")

# ------------------------------------------------------------------ table
HS = [0, 1, 3, 5, 10]
L = ['% generated by crra/make_transition_figures.py; do not edit',
     ' & & & \\multicolumn{6}{c}{Saving on growth} & \\multicolumn{2}{c}{Growth on growth} \\\\',
     '\\cmidrule(lr){4-9}\\cmidrule(lr){10-11}',
     '$\\gamma$ & $\\theta$ & $\\kappa$ & ' + ' & '.join(f'$h={h}$' for h in HS) + ' & $D$ & $h=1$ & $h=2$ \\\\ \\midrule',
     '\\multicolumn{11}{l}{\\emph{A. Local projections on model panels: news of a level jump, measurement error in GDP}} \\\\']
def row(ga, th, lab, **kw):
    v = lpm(ga, th, **kw); g = lpm(ga, th, col='b_growth', **kw)
    return f"{ga:.0f} & {th:.1f}{lab} & {kap(ga, th):.1f} & " + ' & '.join(f"{v[h]:.2f}" for h in HS) + f" & {dist(v):.0f} & {g[1]:.2f} & {g[2]:.2f} \\\\"
for ga in (2.0, 4.0):
    for th in (0.0, 0.5, 1.0): L.append(row(ga, th, ''))
L.append('\\addlinespace')
for ga in (2.0, 4.0):
    for th in (0.5, 1.0): L.append(row(ga, th, ' (iv) off', ku='off'))
L.append('\\multicolumn{11}{l}{\\emph{A$^\\prime$. Same, without measurement error}} \\\\')
for ga in (2.0, 4.0):
    for th in (0.0, 0.5, 1.0): L.append(row(ga, th, '', process='jump'))
L.append('\\midrule')
L.append('\\multicolumn{3}{l}{Data} & ' + ' & '.join(f"{LPs.beta[h]:.2f}" for h in HS) + f" & -- & {LPg.beta[1]:.2f} & {LPg.beta[2]:.2f} \\\\")
L.append('\\multicolumn{3}{l}{\\quad (s.e.)} & ' + ' & '.join(f"({LPs.se[h]:.2f})" for h in HS) + f" & & ({LPg.se[1]:.2f}) & ({LPg.se[2]:.2f}) \\\\ \\midrule")
L.append('\\multicolumn{11}{l}{\\emph{B. Permanent rise in trend growth from 2\\% to 3\\%: change in the saving rate}} \\\\')
L.append('$\\gamma$ & $\\theta$ & $\\kappa$ & year 0 & year 5 & year 10 & year 25 & long run & above $s_0$ & \\multicolumn{2}{c}{(iv) off: year 0} \\\\')
kp = {}
for f in glob.glob(os.path.join(TRD, 'keepingup_na4000*.csv')):
    if os.path.getsize(f) == 0: continue
    k = pd.read_csv(f)
    for (ga, th), d in k[(k.experiment == 'permanent') & (~k.keepingup)].groupby(['gamma', 'theta']):
        kp[(ga, th)] = d.set_index('h').ds_pp
for ga in (2.0, 4.0):
    for th in (0.0, 0.5, 1.0):
        p = perm[(ga, th)]; cr = f"{p['cross']}" if p['cross'] is not None else '--'
        ko = f"{kp[(ga, th)][0]:.2f}" if (ga, th) in kp else ('$=$' if th == 0 else '')
        L.append(f"{ga:.0f} & {th:.1f} & {kap(ga, th):.1f} & {p['impact']:.2f} & {p['y5']:.2f} & {p['y10']:.2f} & {p['y25']:.2f} & {p['lr']:.2f} & {cr} & \\multicolumn{{2}}{{c}}{{{ko}}} \\\\")
open(os.path.join(TEX, 'tbl_crra_transition.tex'), 'w').write('\n'.join(L) + '\n\\bottomrule\n')
# online appendix table: other news processes and the population projection (distance D and years 0, 1)
L = ['% generated by crra/make_transition_figures.py; do not edit',
     ' & & & \\multicolumn{3}{c}{Panel estimator} & \\multicolumn{3}{c}{Population projection} & \\multicolumn{2}{c}{Growth, $h=1$} \\\\',
     '\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\\cmidrule(lr){10-11}',
     'News & $\\gamma$, $\\theta$ & $\\kappa$ & $h=0$ & $h=1$ & $D$ & $h=0$ & $h=1$ & $D$ & panel & pop. \\\\ \\midrule']
for pr, lab in (('jump_me', 'Jump + error'), ('jump', 'Jump'), ('shape2', 'Jump, reversal')):
    for ga in (2.0, 4.0):
        for th in (0.0, 0.5, 1.0):
            vp = lpm(ga, th, process=pr); vq = lpm(ga, th, process=pr, est='population')
            gp = lpm(ga, th, process=pr, col='b_growth'); gq = lpm(ga, th, process=pr, est='population', col='b_growth')
            L.append(f"{lab if (ga, th) == (2.0, 0.0) else ''} & {ga:.0f}, {th:.1f} & {kap(ga, th):.1f} & {vp[0]:.2f} & {vp[1]:.2f} & {dist(vp):.0f} & {vq[0]:.2f} & {vq[1]:.2f} & {dist(vq):.0f} & {gp[1]:.2f} & {gq[1]:.2f} \\\\")
    L.append('\\addlinespace')
L.append(f"Data & & & {LPs.beta[0]:.2f} & {LPs.beta[1]:.2f} & -- & & & & {LPg.beta[1]:.2f} & \\\\")
open(os.path.join(TEX, 'tbl_crra_transition_oa.tex'), 'w').write('\n'.join(L) + '\n\\bottomrule\n')
# The matched-GDP-growth experiment (crra_transition_matched.jl, loaded into MA above) is switched off here: the
# robustness check is reported in the Online Appendix in words, not in a table, so MA and rowsets are emptied and the
# blocks guarded by them below do not run. Note that the loop over rowsets calls inband(), which is not defined in this
# file: restoring the experiment needs that function as well.
MA = None; rowsets = []

# ------------------------------------------------------------------ numbers for the text (LaTeX macros)
def name(ga, th): return {2.0: 'Two', 4.0: 'Four'}[ga] + {0.0: 'Std', 0.5: 'Half', 1.0: 'Rel'}[th]
M = ['% generated by crra/make_transition_figures.py; do not edit']
def mac(k, v, fmt='{:.2f}'):
    txt = fmt.format(v)
    if 'e' in fmt:                                   # scientific notation in LaTeX form (math mode)
        m, ex = txt.split('e'); txt = (f'{m}\\times' if m not in ('1', '1.0') else '') + f'10^{{{int(ex)}}}'
    M.append(f"\\newcommand{{\\tr{k}}}{{{txt}}}")
for (ga, th), p in perm.items():
    n = name(ga, th); mac(n + 'PermImpact', p['impact']); mac(n + 'PermImpactAbs', abs(p['impact'])); mac(n + 'PermTen', p['y10']); mac(n + 'PermLR', p['lr'])
    mac(n + 'PermCross', p['cross'] if p['cross'] is not None else -1, '{:d}')
    for rk, D in rowsets:
        k = n + ('LP' if rk == 'lp' else 'GDP')
        d = D[(D.gamma == ga) & (D.theta == th)].sort_values('h')
        mac(k + 'zero', d.ds.iloc[0]); mac(k + 'one', d.ds.iloc[1]); mac(k + 'five', d.ds.iloc[5]); mac(k + 'ten', d.ds.iloc[10])
        mac(k + 'max', d.ds.max()); mac(k + 'maxh', int(d.h.iloc[int(np.argmax(d.ds.to_numpy()))]), '{:d}')
        mac(k + 'mean', d.ds.mean()); mac(k + 'inband', inband(d), '{:d}')
        mac(k + 'meanOneTen', d.ds.iloc[1:].mean())
    d = A[(A.experiment == 'lp') & (A.gamma == ga) & (A.theta == th)].sort_values('h')
    mac(n + 'LPgdpZero', d.gdp_growth.iloc[0]); mac(n + 'LPgdpOne', d.gdp_growth.iloc[1])
    mac(n + 'LPgdpEoyZero', d.gdp_growth_eoy.iloc[0]); mac(n + 'LPgdpEoyOne', d.gdp_growth_eoy.iloc[1])
    if MA is not None:
        d = MA[(MA.gamma == ga) & (MA.theta == th)].sort_values('h')
        mac(n + 'GDPgZero', 100 * (d.g_input.iloc[0] - g0)); mac(n + 'GDPgOne', 100 * (d.g_input.iloc[1] - g0))
for ga in (2.0, 4.0):
    for th in (0.0, 0.5, 1.0):
        n = name(ga, th)
        for ku, k, pr in (('on', 'P', 'jump_me'), ('off', 'POff', 'jump_me'), ('on', 'PJ', 'jump'), ('off', 'PJOff', 'jump')):
            if ku == 'off' and th == 0: continue
            v = lpm(ga, th, ku, process=pr)
            mac(n + k + 'zero', v[0]); mac(n + k + 'one', v[1]); mac(n + k + 'three', v[3]); mac(n + k + 'five', v[5]); mac(n + k + 'ten', v[10])
            mac(n + k + 'D', dist(v), '{:.0f}'); mac(n + k + 'meanSixTen', v[6:].mean())
        v = lpm(ga, th, est='population'); mac(n + 'Popzero', v[0]); mac(n + 'Popone', v[1]); mac(n + 'PopD', dist(v), '{:.0f}')
        g = lpm(ga, th, col='b_growth'); mac(n + 'Gone', g[1]); mac(n + 'Gtwo', g[2]); mac(n + 'Gthree', g[3])
        f = FT[(FT.gamma == ga) & (FT.theta == th)].iloc[0]; mac(n + 'q', f.q, '{:.3f}'); mac(n + 'qsd', np.sqrt(f.q), '{:.2f}')
        for tau, k in ((0.0, 'TauZero'), (0.5, 'TauHalf')):
            d = TQ[(TQ.gamma == ga) & (TQ.theta == th) & (TQ.keepingup == 'on') & (TQ.dt == DTH) & (TQ.tau == tau)].set_index('h')
            mac(n + k + 'SavZero', d.saving_minus_prev[0]); mac(n + k + 'SavOne', d.saving_minus_prev[1])
            mac(n + k + 'GrowthZero', d.growth[0]); mac(n + k + 'GrowthOne', d.growth[1])
mac('DataMeanZeroFive', LPs.beta[:6].mean()); mac('DataMeanSixTen', LPs.beta[6:].mean()); mac('DataGtwo', LPg.beta[2]); mac('DataGthree', LPg.beta[3])
mac('qmin', FT.q.min(), '{:.3f}'); mac('qmax', FT.q.max(), '{:.3f}'); mac('qsdmin', np.sqrt(FT.q.min()), '{:.2f}'); mac('qsdmax', np.sqrt(FT.q.max()), '{:.2f}')
pan = LM[(LM.estimator == 'panel') & (LM.dt == DTH)]
mac('MCseMax', pan.mcse_saving.max(), '{:.3f}'); mac('NReps', 50, '{:d}')
pz = LM[(LM.estimator == 'population') & (LM.process == 'jump_me')]
m16 = pz[pz.dt == DTH].set_index(['gamma', 'theta', 'keepingup', 'h']).b_saving; m0 = pz[pz.dt == 0].set_index(['gamma', 'theta', 'keepingup', 'h']).b_saving
dd = (m16 - m0).abs().reset_index()
mac('RichLPZero', dd[dd.h == 0].b_saving.max(), '{:.3f}'); mac('RichLPRest', dd[dd.h > 0].b_saving.max(), '{:.3f}')
t16 = TQ[(TQ.dt == DTH)].set_index(['gamma', 'theta', 'keepingup', 'tau', 'h']); t0 = TQ[TQ.dt == 0].set_index(['gamma', 'theta', 'keepingup', 'tau', 'h'])
de = (t16.saving_minus_prev - t0.saving_minus_prev).abs().reset_index()
mac('RichTauYrZero', de[de.h == 0].saving_minus_prev.max(), '{:.3f}')
EC = pd.read_csv(os.path.join(LND, 'estimator_check.csv')); mac('EstCheck', EC.max_abs_diff.max(), '{:.0e}')
CK = pd.read_csv(os.path.join(LND, 'check_linear_vs_nonlinear.csv'), header=None)
mac('LinCheckMax', CK[2].max(), '{:.3f}')
nf = os.path.join(LND, 'check_news_nonlinear.csv')
if os.path.exists(nf):
    NC = pd.read_csv(nf); NC['d'] = (NC.nonlinear - NC.linear).abs()
    mac('NewsCheckMax', NC.d.max(), '{:.3f}'); mac('NewsCheckMaxOne', NC[NC['size'] == 1].d.max(), '{:.3f}')
    mac('NewsCheckSizeMax', NC['size'].max(), '{:.0f}')
# steady-state slopes of saving on growth between g = 0 and 4% (crra_sweep.jl, baseline calibration)
SW = pd.read_csv(os.path.join(HERE, 'out', 'data', 'crra_moll.csv')); slopes = {}
for (ga, th), d in SW.groupby(['gamma', 'theta']):
    d = d.set_index('g'); slopes[(ga, th)] = (d.loc[0.04, 'saving_rate'] - d.loc[0.0, 'saving_rate']) / 0.04
    mac(name(ga, th) + 'Slope', slopes[(ga, th)])
mid = [slopes[k] for k in slopes if 1.5 <= kap(*k) <= 2.5]
mac('SlopeMidMin', min(mid)); mac('SlopeMidMax', max(mid))
# kappa: year-0 coefficient and distance ordered by kappa (baseline)
K = sorted([(kap(ga, th), ga, th, lpm(ga, th)[0], dist(lpm(ga, th))) for ga in (2.0, 4.0) for th in (0.0, 0.5, 1.0)])
print('kappa ordering (kappa, gamma, theta, year-0, D):'); [print('  %.1f %g %g %.3f %.0f' % k) for k in K]

mac('DataZero', LPs.beta[0]); mac('DataOne', LPs.beta[1]); mac('DataFive', LPs.beta[5]); mac('DataTen', LPs.beta[10]); mac('DataMean', LPs.beta.mean())
mac('DataMeanOneTen', LPs.beta[1:].mean())
mac('GrowthOne', LPg.beta[1]); mac('GrowthTwo', LPg.beta[2]); mac('GrowthFive', LPg.beta[5]); mac('GrowthSum', LPg.beta.sum())
# keeping-up decomposition (crra_transition_keepingup.jl)
kfs = [f for f in glob.glob(os.path.join(TRD, 'keepingup_na4000*.csv')) if os.path.getsize(f) > 0]
if tag == 'moll_na4000_T200_dt0.25' and kfs:
    K = pd.concat([pd.read_csv(f) for f in kfs]).drop_duplicates(subset=['experiment', 'gamma', 'theta', 'keepingup', 'h'], keep='last')
    for (ex, ga, th), d in K.groupby(['experiment', 'gamma', 'theta']):
        w = d[d.keepingup].set_index('h').ds_pp; o = d[~d.keepingup].set_index('h').ds_pp
        if len(w) == 0 or len(o) == 0: continue
        k = name(ga, th) + ('KU' if ex == 'lp' else 'KUPerm')
        mac(k + 'NoZero', o[0]); mac(k + 'NoOne', o[1]); mac(k + 'NoFive', o[5]); mac(k + 'NoMeanOneTen', o.loc[1:10].mean())
        # The year-0 difference is the difference of the two entries Table H.1 of the working paper prints (year 0 and "(iv) off: year 0",
        # each at two decimals), so that the prose agrees with the table a reader subtracts (the
        # unrounded difference gave 1.34 against the table's -1.43 - (-0.08) = -1.35).
        d0 = float(f'{w[0]:.2f}') - float(f'{o[0]:.2f}')
        mac(k + 'DiffZero', d0); mac(k + 'DiffZeroAbs', abs(d0)); mac(k + 'DiffMeanOneTen', (w - o).loc[1:10].mean())
# convergence (time step, horizon, grid): same cases γ:θ = 2:1 and 4:0, annual saving responses h = 0..10
def annual_table(tg):
    fs = sorted(glob.glob(os.path.join(TRD, f'paths_{tg}*.csv'))); Ss = sorted(glob.glob(os.path.join(TRD, f'summary_{tg}*.csv')))
    if not fs or not Ss: return None
    rd = lambda f: pd.read_csv(f) if os.path.getsize(f) > 0 else None
    Pl = [x for x in map(rd, fs) if x is not None and len(x)]; Sl = [x for x in map(rd, Ss) if x is not None and len(x)]
    if not Pl or not Sl: return None
    Pp = pd.concat(Pl); Sp = pd.concat(Sl); out = []
    Pp = Pp.drop_duplicates(subset=['case', 'gamma', 'theta', 't'], keep='last')
    for (ex, ga, th), d in Pp.groupby(['case', 'gamma', 'theta']):
        sr = Sp[(Sp.experiment == ex) & (Sp.gamma == ga) & (Sp.theta == th)]
        if len(sr) == 0: continue                                   # case still running
        d = d.sort_values('t'); s0 = sr.iloc[0].s0_ss
        for h in range(H + 1): out.append(dict(experiment=ex, gamma=ga, theta=th, h=h, ds=100 * (annual(d, 's', h) - s0)))
    return pd.DataFrame(out)
if tag == 'moll_na4000_T200_dt0.25':
    base = A[['experiment', 'gamma', 'theta', 'h', 'ds']]; conv = []
    for lab, tg in (('dt0.125', 'moll_na4000_T200_dt0.125_'), ('T300', 'moll_na4000_T300_dt0.25_'),
                    ('na2000', 'moll_na2000_T200_dt0.25_'), ('na8000', 'moll_na8000_T200_dt0.25_')):
        Tb = annual_table(tg)
        if Tb is None: continue
        mg = Tb.merge(base, on=['experiment', 'gamma', 'theta', 'h'], suffixes=('', '_base')); mg['diff'] = mg.ds - mg.ds_base
        for ex, d in mg.groupby('experiment'):
            conv.append(dict(check=lab, experiment=ex, max_abs_diff_h0=d[d.h == 0]['diff'].abs().max(), max_abs_diff_h1_10=d[d.h >= 1]['diff'].abs().max()))
    if conv:
        C = pd.DataFrame(conv); C.to_csv(os.path.join(TRD, 'convergence.csv'), index=False); print(C.round(4).to_string())
        g_ = C[C.check.isin(['na2000', 'na8000'])]
        if len(g_): mac('ConvNaMax', g_[['max_abs_diff_h0', 'max_abs_diff_h1_10']].to_numpy().max(), '{:.3f}')
        nm = {'dt0.125': 'Dt', 'T300': 'Hor', 'na2000': 'NaLow', 'na8000': 'NaHigh'}
        for _, r in C.iterrows():
            ex = 'LP' if r.experiment == 'lp' else 'Perm'
            f = '{:.4f}' if r.check == 'T300' else '{:.3f}'
            mac('Conv' + nm[r.check] + ex + 'Zero', r.max_abs_diff_h0, f); mac('Conv' + nm[r.check] + ex + 'Rest', r.max_abs_diff_h1_10, f)
    # steady states against crra_sweep.jl (out/data/crra_moll.csv) and the largest final gap of the iterations
    cs = pd.read_csv(os.path.join(HERE, 'out', 'data', 'crra_moll.csv')); dr = []; ds_ = []
    for _, r in S.iterrows():
        for gg, rc, sc in ((0.02, r.r0_ss, r.s0_ss), (0.03 if r.experiment == 'permanent' else 0.02, r.rT_ss, r.sT_ss)):
            c = cs[(cs.gamma == r.gamma) & (cs.theta == r.theta) & ((cs.g - gg).abs() < 1e-9)].iloc[0]
            dr.append(abs(rc - c.r)); ds_.append(abs(sc - c.saving_rate))
    mac('SSMaxRDiff', max(dr), '{:.1e}'); mac('SSMaxSDiff', max(ds_), '{:.1e}')
    mac('MaxGapLP', S[S.experiment == 'lp'].gap.max(), '{:.0e}'); mac('MaxGapPerm', S[S.experiment == 'permanent'].gap.max(), '{:.0e}')
    mac('MaxIdentityGap', 100 * S.max_saving_identity_gap.max(), '{:.2f}')
    cf = os.path.join(TRD, 'checks_na4000.csv')
    if os.path.exists(cf):
        Ck = pd.read_csv(cf); R = Ck[Ck.check == 'ramsey']
        mac('RamseyErr', 100 * R[R.variant == 'weight'].max_abs_diff_s_0_50.max(), '{:.2f}')
        mac('RamseyErrRel', 100 * R[(R.variant == 'weight') & (R.theta == 1.0)].max_abs_diff_s_0_50.max(), '{:.2f}')
        mac('RamseyNoKU', 100 * R[R.variant == 'no_keeping_up'].max_abs_diff_s_0_50.min(), '{:.1f}')
        mac('RamseyDisc', 100 * R[R.variant == 'discount'].max_abs_diff_s_0_50.max(), '{:.2f}')
    df = os.path.join(TRD, 'dtcheck_na4000.csv')
    if os.path.exists(df):
        Dt = pd.read_csv(df); Dt = Dt[Dt['T'] == 100]
        nmdt = {0.25: 'Quarter', 0.125: 'Eighth', 0.0625: 'Sixteenth'}
        for (ga, th, dtv, form), d in Dt.groupby(['gamma', 'theta', 'dt', 'form']):
            d = d.set_index('h').ds_pp
            mac(name(ga, th) + 'Dt' + nmdt[dtv] + form.capitalize() + 'Zero', d[0])
        fd = []
        for (ga, th), d in Dt[Dt.dt == 0.0625].groupby(['gamma', 'theta']):
            w = d[d.form == 'weight'].set_index('h').ds_pp; c = d[d.form == 'discount'].set_index('h').ds_pp
            if len(w) and len(c): mac(name(ga, th) + 'DtFormDiffRest', (w - c).loc[1:].abs().max(), '{:.3f}'); fd.append((w - c).loc[1:].abs().max())
        if fd: mac('DtFormDiffRestMax', max(fd), '{:.3f}')
open(os.path.join(MAC, 'transition_numbers.tex'), 'w').write('\n'.join(M) + '\n')
pd.set_option('display.width', 220)
print(A[A.experiment == 'lp'].pivot_table(index=['gamma', 'theta'], columns='h', values='ds').round(3).to_string())
if MA is not None: print(MA.pivot_table(index=['gamma', 'theta'], columns='h', values='ds').round(3).to_string())
print(A[A.experiment == 'lp'].pivot_table(index=['gamma', 'theta'], columns='h', values='gdp_growth').round(3).to_string())
print(A[A.experiment == 'lp'].pivot_table(index=['gamma', 'theta'], columns='h', values='gdp_growth_eoy').round(3).to_string())
print(pd.DataFrame(perm).T.round(3)); print(open(os.path.join(TEX, 'tbl_crra_transition.tex')).read())
