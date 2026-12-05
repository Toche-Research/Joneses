"""Euler-equation decomposition of the steady-state growth-saving slope (CRRA runs): writes
out/data/decomposition_<calibration>.csv, which make_crra_tables.py turns into Table 4 of the main text.
Usage: python3 decompose.py [calibration]  (moll | joneses; default moll). Run after crra_sweep.jl.

On a balanced growth path with Cobb-Douglas technology, s = alpha (delta + g)/(r + delta) and
r = rho + kappa g - Gamma(g), kappa = theta + (1 - theta) gamma (inverse long-run EIS), Gamma the precautionary gap.
ds/dg = alpha/(r+delta)                              [investment requirement: more growth needs more capital per year]
        - alpha (delta+g) kappa/(r+delta)^2          [interest-rate (EIS) effect: growth raises r, lowers K/Y]
        + alpha (delta+g) Gamma'(g)/(r+delta)^2       [precautionary effect: the gap widens with growth]
Evaluated at g = 2% with Gamma' from centred differences of the computed equilibria."""
import pandas as pd, numpy as np, sys, os
alpha, delta, rho = 1/3, 0.05, 0.05
cal = sys.argv[1] if len(sys.argv) > 1 else 'moll'
DAT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'data')      # produced data
d = pd.read_csv(os.path.join(DAT, f'crra_{cal}.csv'))
rows = []
for (th, ga), gi in d.groupby(['theta', 'gamma']):
    gi = gi.sort_values('g').set_index('g')
    g0 = 0.02; r = gi.loc[g0, 'r']; kappa = th + (1 - th) * ga
    dG = (gi.loc[0.025, 'gap'] - gi.loc[0.015, 'gap']) / 0.01
    inv = alpha / (r + delta); eis = -alpha * (delta + g0) * kappa / (r + delta) ** 2; prec = alpha * (delta + g0) * dG / (r + delta) ** 2
    num = (gi.loc[0.025, 'saving_rate'] - gi.loc[0.015, 'saving_rate']) / 0.01
    slope04 = (gi.loc[0.04, 'saving_rate'] - gi.loc[0.0, 'saving_rate']) / 0.04
    rows.append(dict(theta=th, gamma=ga, kappa=kappa, s=gi.loc[g0, 'saving_rate'], r=r, gap=gi.loc[g0, 'gap'], dgap=dG,
                     investment=inv, eis=eis, precaution=prec, total=inv + eis + prec, numerical=num, slope_0_4=slope04))
os.makedirs(DAT, exist_ok=True)
D = pd.DataFrame(rows); D.to_csv(os.path.join(DAT, f'decomposition_{cal}.csv'), index=False)
pd.set_option('display.width', 200); print(D.round(4).to_string())
