"""Build the country-year panel for the growth-saving analysis.

Sources (both public, version-pinned):
  * Global Macro Database, release 2025-01 (Mueller, Xu, Lehbib and Chen, 2025), file data/final/data_final.dta of
    github.com/KMueller-Lab/Global-Macro-Database. Years after 2023 are dropped (IMF projections).
  * Penn World Table 10.01 (Feenstra, Inklaar and Timmer, 2015), as distributed in the R package pwt10 (CRAN,
    github.com/cran/pwt10, data/pwt10.01.rda), read with rdata_reader.py.

Variables:
  s_nat  gross national saving / GDP = (gross capital formation + current account) / GDP     (GMD)
  s_dom  gross domestic saving / GDP = 1 - final consumption / GDP                            (GMD)
  g      growth of real GDP per capita (log difference)                                     (GMD)
  s_pwt  1 - csh_c - csh_g (domestic saving at current PPPs)                                  (PWT)
  g_pwt  growth of real GDP per capita, rgdpna/pop                                           (PWT)
  rel_y  real GDP per capita at PPP relative to the United States, rgdpe/pop                 (PWT)
  irr    real internal rate of return on capital                                            (PWT)
  r_lt   real long-term interest rate = ltrate - inflation (ex post)                        (GMD)
"""
import numpy as np, pandas as pd, os
from rdata_reader import read_rda
HERE = os.path.dirname(os.path.abspath(__file__))
# The two source datasets are read from code/data/. Neither is redistributed with this code: both are public and
# must be downloaded into that folder (see the README of code/data). The built panel, out/data/panel.csv, is distributed, so every analysis
# script downstream of this one runs without the raw sources.
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
GMD = os.path.join(DATA, 'Global-Macro-Database', 'data', 'final', 'data_final.dta')
PWT = os.path.join(DATA, 'pwt10', 'data', 'pwt10.01.rda')

def build():
    g = pd.read_stata(GMD)
    g = g[(g.year >= 1800) & (g.year <= 2023)].copy()
    g['year'] = g.year.astype(int)
    g = g.sort_values(['ISO3', 'year'])
    g['s_nat'] = (g.inv_GDP + g.CA_GDP) / 100
    g['s_dom'] = 1 - g.cons_GDP / 100
    g['g'] = g.groupby('ISO3').rGDP_pc.transform(lambda x: np.log(x).diff())
    # a gap in years makes the difference invalid
    g.loc[g.groupby('ISO3').year.diff() != 1, 'g'] = np.nan
    g['infl_dec'] = g.infl / 100
    g['r_lt'] = g.ltrate / 100 - g.infl_dec
    gmd = g[['ISO3', 'countryname', 'year', 's_nat', 's_dom', 'g', 'r_lt', 'rGDP_pc', 'pop']].rename(columns={'ISO3': 'iso'})

    d = read_rda(PWT)['pwt10.01']
    p = pd.DataFrame({k: d[k] for k in ['isocode', 'year', 'rgdpe', 'rgdpna', 'pop', 'csh_c', 'csh_g', 'irr', 'labsh']})
    p = p.rename(columns={'isocode': 'iso'}).sort_values(['iso', 'year'])
    p['s_pwt'] = 1 - p.csh_c - p.csh_g
    p['y_pc'] = p.rgdpna / p['pop']
    p['g_pwt'] = p.groupby('iso').y_pc.transform(lambda x: np.log(x).diff())
    us = p[p.iso == 'USA'].set_index('year').rgdpe / p[p.iso == 'USA'].set_index('year')['pop']
    p['rel_y'] = p.rgdpe / p['pop'] / p.year.map(us)
    pwt = p[['iso', 'year', 's_pwt', 'g_pwt', 'rel_y', 'irr', 'labsh']]
    panel = pd.merge(gmd, pwt, on=['iso', 'year'], how='outer')
    # winsorize growth and saving at the 1st and 99th percentiles (wars, hyperinflations, oil states)
    for c in ['g', 'g_pwt', 's_nat', 's_dom', 's_pwt', 'r_lt']:
        lo, hi = panel[c].quantile([0.01, 0.99])
        panel[c] = panel[c].clip(lo, hi)
    return panel

if __name__ == '__main__':
    P = build()
    os.makedirs(os.path.join(HERE, 'out', 'data'), exist_ok=True)      # produced data; out/ keeps the run log
    P.to_csv(os.path.join(HERE, 'out', 'data', 'panel.csv'), index=False)
    for c in ['s_nat', 's_dom', 'g', 's_pwt', 'g_pwt', 'rel_y', 'irr', 'r_lt']:
        s = P[c].notna()
        print(f"{c:6s}: {s.sum():6d} obs, {P.loc[s,'iso'].nunique():3d} countries, {int(P.loc[s,'year'].min())}-{int(P.loc[s,'year'].max())}, mean {P[c].mean():.3f}")
