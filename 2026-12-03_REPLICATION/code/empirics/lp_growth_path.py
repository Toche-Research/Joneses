"""Response of growth itself to a one-point growth shock, with the local-projection setup of analysis.py. No table or
figure comes directly from here: its output is the growth path fed to the model transitions, and it appears in the
"Growth on growth" columns of the transition tables of the Online Appendix.
(annual data 1950-2023, country and year effects, two lags of national saving and of growth as controls,
Driscoll-Kraay standard errors):
    g_{i,t+h} - g_{i,t-1} = a_i + t_t + beta_h g_{i,t} + sum_{l=1,2} (c_l s_{i,t-l} + d_l g_{i,t-l}) + e.
Since g_{t-1} is a control, beta_h is the response of the level of growth at t+h to a unit growth shock at t
(beta_0 = 1 identically). The path g0 + 0.01 beta_h is fed to the model's transition solver (crra/crra_transition.jl).
Also re-estimates the saving LP on exactly the same observations, as a check.
Run: python3 lp_growth_path.py. Writes out/data/lp_growth_on_growth.csv."""
import numpy as np, pandas as pd, os
from econ import fe_regression
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out')
DAT = os.path.join(OUT, 'data'); os.makedirs(DAT, exist_ok=True)   # produced data; OUT keeps the run log
P = pd.read_csv(os.path.join(DAT, 'panel.csv'))
d = P[P.year >= 1950].sort_values(['iso', 'year']).copy()
gb = d.groupby('iso')
for l in (1, 2):
    d[f's_l{l}'] = gb['s_nat'].shift(l); d[f'g_l{l}'] = gb['g'].shift(l)
ctrl = ['s_l1', 's_l2', 'g_l1', 'g_l2']
rows = []
for h in range(11):
    d['lhs_g'] = gb['g'].shift(-h) - d['g_l1']
    d['lhs_s'] = gb['s_nat'].shift(-h) - d['s_l1']
    rg = fe_regression(d, 'lhs_g', ['g'] + ctrl, se='dk')
    rs_same = fe_regression(d.dropna(subset=['lhs_g']), 'lhs_s', ['g'] + ctrl, se='dk')   # saving LP on the growth-LP sample
    rows.append((h, rg['b'][0], rg['se'][0], rg['n'], rs_same['b'][0], rs_same['se'][0], rs_same['n']))
R = pd.DataFrame(rows, columns=['h', 'beta', 'se', 'n', 'beta_s_same_sample', 'se_s_same_sample', 'n_s_same_sample'])
R.to_csv(os.path.join(DAT, 'lp_growth_on_growth.csv'), index=False)
pd.set_option('display.width', 200); print(R.round(4).to_string(index=False))
