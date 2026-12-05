"""Extended country-year panel for the identification and development robustness checks (robustness.py).

Starts from out/data/panel.csv (built by build_panel.py, left unchanged) and merges further variables. All sources are
public and version-pinned:

  * Global Macro Database, release 2025-01, data/final/data_final.dta (github.com/KMueller-Lab/Global-Macro-Database,
    commit 2930dade4a9afefee614eb79091b6de3d90933e3):
        inv   gross capital formation / GDP                         (inv_GDP / 100)
        finv  gross fixed capital formation / GDP                   (finv_GDP / 100)
        ca    current account / GDP                                 (CA_GDP / 100)
        bal   government budget balance / GDP (negative = deficit)  (govdef_GDP / 100; GMD's "deficit" is signed as a
              balance: USA 2009 = -13.2). Net lending: public saving less public investment.
        m2y   M2 / nominal GDP                                      (M2 / nGDP, both millions of local currency)
        crisis indicator: any of BankingCrisis, CurrencyCrisis, SovDebtCrisis equal to one in the year
  * The same repository bundles the raw World Development Indicators download used by GMD,
    data/raw/aggregators/WB/WDI.dta (WDI vintage 2025-01-12):
        region      World Bank region of the country
        pubsav_wdi  central-government net operating balance / GDP = revenue excl. grants (GC.REV.XGRT.GD.ZS)
                    - expense (GC.XPN.TOTL.CN / NY.GDP.MKTP.CN): public saving net of depreciation, from 1972
        s_wdi       gross national saving / GDP (NY.GNS.ICTR.CN / NY.GDP.MKTP.CN)
        bm_wdi      broad money / GDP (FM.LBL.BMNY.CN / NY.GDP.MKTP.CN), from 1960: the main financial-depth measure,
                    because GMD's M2 and nGDP are chainlinked separately and their ratio has currency-unit breaks
                    (e.g. Brazil before 1994: M2/nGDP below 0.001)
  * and the Jorda-Schularick-Taylor Macrohistory Database R6, data/raw/aggregators/JST/JSTdatasetR6.dta:
        credit_jst  total loans to the non-financial private sector / nominal GDP (tloans / gdp), 18 advanced economies
  * Penn World Table 10.01 (R package pwt10, data/pwt10.01.rda):
        tfp_g       growth of TFP at constant national prices (log difference of rtfpna)
        tot         log terms of trade, log(pl_x / pl_m)
        kc          capital contribution to growth, (1 - labsh) * dlog rkna (labsh averaged over t-1, t)
        tfp_us      TFP growth of the United States (frontier), log difference of its rtfpna
        csh_i, csh_x, csh_m, csh_r  expenditure shares at current PPPs (s_pwt = csh_i + csh_x + csh_m + csh_r)
  * UN World Population Prospects 2019 (R package wpp2019 version 1.1-1, github.com/cran/wpp2019, commit
    a1693cc46274ad5905bd93327e988f91692fb4da), files data/popM.txt and data/popF.txt (population by five-year age
    group, 1950, 1955, ..., 2020), matched to ISO3 through the ISO numeric codes of GMD's data/helpers/countrylist.dta:
        dep, dep_young, dep_old  age-dependency ratios (0-14 and 65+ over 15-64), in the census years 1950, 1955, ...

Identity flags: s_nat in panel.csv is winsorized; s_nat_raw = inv + ca is kept where the winsorization did not bind
(flag id_nat), so that the decomposition s_nat = inv + ca holds exactly on that sample; likewise for s_pwt (id_pwt)
and for national = domestic saving + net factor income and transfers from abroad (s_nat_nd = s_dom_nd + nfit_nd).
"""
import numpy as np, pandas as pd, os
from rdata_reader import read_rda
HERE = os.path.dirname(os.path.abspath(__file__))
# The source datasets are read from code/data/. None of them is redistributed with this code: all are public and
# must be downloaded into that folder (see the README of code/data). The built panel, out/data/panel_ext.csv, is distributed, so robustness.py runs
# without the raw sources.
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
GMDDIR = os.path.join(DATA, 'Global-Macro-Database', 'data')
GMD = GMDDIR + '/final/data_final.dta'
WDI = GMDDIR + '/raw/aggregators/WB/WDI.dta'
JST = GMDDIR + '/raw/aggregators/JST/JSTdatasetR6.dta'
CLIST = GMDDIR + '/helpers/countrylist.dta'
PWT = os.path.join(DATA, 'pwt10', 'data', 'pwt10.01.rda')
WPP = os.path.join(DATA, 'wpp2019', 'data')


def wpp_dependency():
    m = pd.read_csv(os.path.join(WPP, 'popM.txt'), sep='\t', comment='#')
    f = pd.read_csv(os.path.join(WPP, 'popF.txt'), sep='\t', comment='#')
    yrs = [c for c in m.columns if c.isdigit()]
    p = m.set_index(['country_code', 'name', 'age'])[yrs] + f.set_index(['country_code', 'name', 'age'])[yrs]
    p = p.reset_index()
    lo = p.age.str.extract(r'^(\d+)')[0].astype(int)
    p['grp'] = np.where(lo < 15, 'young', np.where(lo < 65, 'work', 'old'))
    s = p.groupby(['country_code', 'grp'])[yrs].sum().stack().unstack('grp').reset_index()
    s.columns = ['country_code', 'year', 'old', 'work', 'young']
    s['year'] = s.year.astype(int)
    s['dep_young'] = s.young / s.work; s['dep_old'] = s.old / s.work; s['dep'] = s.dep_young + s.dep_old
    cl = pd.read_stata(CLIST)[['ISO3', 'ISOnum']].dropna()
    cl['ISOnum'] = cl.ISOnum.astype(int)
    s = s.merge(cl, left_on='country_code', right_on='ISOnum', how='inner').rename(columns={'ISO3': 'iso'})
    return s[['iso', 'year', 'dep', 'dep_young', 'dep_old']]


def wdi():
    d = pd.read_stata(WDI)
    yrs = [c for c in d.columns if c.startswith('yr')]
    keep = ['GC.REV.XGRT.GD.ZS', 'GC.XPN.TOTL.CN', 'NY.GDP.MKTP.CN', 'NY.GNS.ICTR.CN', 'FM.LBL.BMNY.CN']
    w = d[d.indicatorcode.isin(keep)].melt(id_vars=['countrycode', 'indicatorcode'], value_vars=yrs, var_name='year')
    w['year'] = w.year.str[2:].astype(int)
    w = w.pivot_table(index=['countrycode', 'year'], columns='indicatorcode', values='value').reset_index()
    w['pubsav_wdi'] = w['GC.REV.XGRT.GD.ZS'] / 100 - w['GC.XPN.TOTL.CN'] / w['NY.GDP.MKTP.CN']
    w['s_wdi'] = w['NY.GNS.ICTR.CN'] / w['NY.GDP.MKTP.CN']
    w['bm_wdi'] = w['FM.LBL.BMNY.CN'] / w['NY.GDP.MKTP.CN']
    reg = d[['countrycode', 'region']].drop_duplicates()
    reg = reg[reg.region != '']
    w = w.merge(reg, on='countrycode', how='left').rename(columns={'countrycode': 'iso'})
    return w[['iso', 'year', 'pubsav_wdi', 's_wdi', 'bm_wdi']], reg.rename(columns={'countrycode': 'iso'})


def build():
    P = pd.read_csv(os.path.join(HERE, 'out', 'data', 'panel.csv'))
    g = pd.read_stata(GMD)
    g = g[(g.year >= 1800) & (g.year <= 2023)].copy(); g['year'] = g.year.astype(int)
    for v in ['inv_GDP', 'finv_GDP', 'CA_GDP', 'govdef_GDP', 'cons_GDP', 'M2', 'nGDP']: g[v] = g[v].astype('float64')   # Stata float32
    g['inv'] = g.inv_GDP / 100; g['finv'] = g.finv_GDP / 100; g['ca'] = g.CA_GDP / 100
    g['bal'] = g.govdef_GDP / 100; g['m2y'] = g.M2 / g.nGDP
    cr = g[['BankingCrisis', 'CurrencyCrisis', 'SovDebtCrisis']]
    g['crisis'] = np.where(cr.notna().any(axis=1), (cr.fillna(0) > 0).any(axis=1).astype(float), np.nan)
    g['s_nat_raw'] = g.inv + g.ca
    g['s_dom_raw'] = 1 - g.cons_GDP / 100
    g = g.rename(columns={'ISO3': 'iso'})[['iso', 'year', 'inv', 'finv', 'ca', 'bal', 'm2y', 'crisis', 's_nat_raw', 's_dom_raw']]

    d = read_rda(PWT)['pwt10.01']
    p = pd.DataFrame({k: d[k] for k in ['isocode', 'year', 'rtfpna', 'rkna', 'labsh', 'pl_x', 'pl_m', 'csh_c', 'csh_g', 'csh_i', 'csh_x', 'csh_m', 'csh_r']})
    p = p.rename(columns={'isocode': 'iso'}).sort_values(['iso', 'year'])
    p['tfp_g'] = p.groupby('iso').rtfpna.transform(lambda x: np.log(x).diff())
    p.loc[p.groupby('iso').year.diff() != 1, 'tfp_g'] = np.nan
    p['tot'] = np.log(p.pl_x / p.pl_m)
    # capital contribution to growth in PWT's accounting, (1 - average labour share) * dlog K (capital services)
    lsav = (p.labsh + p.groupby('iso').labsh.shift(1)) / 2
    p['kc'] = (1 - lsav) * p.groupby('iso').rkna.transform(lambda x: np.log(x).diff())
    p.loc[p.groupby('iso').year.diff() != 1, 'kc'] = np.nan
    # frontier TFP growth: United States, rtfpna (not built from the country's own capital stock)
    us = p[p.iso == 'USA'].set_index('year').tfp_g
    p['tfp_us'] = p.year.map(us)
    p['s_pwt_raw'] = 1 - p.csh_c - p.csh_g
    p = p[['iso', 'year', 'tfp_g', 'kc', 'tfp_us', 'tot', 'csh_i', 'csh_x', 'csh_m', 'csh_r', 's_pwt_raw']]

    j = pd.read_stata(JST)[['iso', 'year', 'tloans', 'gdp']]
    j['credit_jst'] = j.tloans / j.gdp; j['year'] = j.year.astype(int)
    w, reg = wdi()
    dep = wpp_dependency()

    X = P.merge(g, on=['iso', 'year'], how='left').merge(p, on=['iso', 'year'], how='left')
    X = X.merge(j[['iso', 'year', 'credit_jst']], on=['iso', 'year'], how='left').merge(w, on=['iso', 'year'], how='left')
    X = X.merge(dep, on=['iso', 'year'], how='left').merge(reg, on='iso', how='left')
    # money ratios: drop years with a jump of more than a factor 3 from the previous year (unit breaks)
    X = X.sort_values(['iso', 'year'])
    for c in ['m2y', 'bm_wdi']:
        jump = X.groupby('iso')[c].transform(lambda x: np.log(x).diff().abs()) > np.log(3)
        X[c + '_jumps'] = jump
        X.loc[jump, c] = np.nan
    # winsorize the new ratios that enter as controls (1st/99th percentiles, as in build_panel.py)
    for c in ['m2y', 'bm_wdi', 'tfp_g', 'tot', 'bal', 'pubsav_wdi', 's_wdi', 'credit_jst']:
        lo, hi = X[c].quantile([0.01, 0.99]); X[c] = X[c].clip(lo, hi)
    # identity samples: keep raw components only where the winsorization of the saving rate did not bind
    X['id_nat'] = np.isclose(X.s_nat_raw, X.s_nat, atol=1e-6) & X.s_nat_raw.notna()
    X['id_pwt'] = np.isclose(X.s_pwt_raw, X.s_pwt, atol=1e-6) & X.s_pwt_raw.notna()
    for c in ['inv', 'ca']: X[c + '_id'] = X[c].where(X.id_nat)
    X['s_nat_raw_id'] = X.inv_id + X.ca_id
    X['id_dom'] = np.isclose(X.s_dom_raw, X.s_dom, atol=1e-6) & X.s_dom_raw.notna()
    both = X.id_nat & X.id_dom
    X['s_nat_nd'] = X.s_nat_raw.where(both); X['s_dom_nd'] = X.s_dom_raw.where(both)
    X['nfit_nd'] = X.s_nat_nd - X.s_dom_nd             # net factor income and transfers from abroad / GDP
    X['nx_pwt'] = X.csh_x + X.csh_m                    # csh_m is negative in PWT
    for c in ['csh_i', 'nx_pwt', 'csh_r']: X[c + '_id'] = X[c].where(X.id_pwt).astype('float64')
    X['s_pwt_raw_id'] = X.csh_i_id + X.nx_pwt_id + X.csh_r_id
    X['priv_id'] = X.s_nat_raw_id - X.bal                # private saving + public investment (bal = net lending)
    X['priv_wdi_id'] = X.s_nat_raw_id - X.pubsav_wdi     # private saving (central-government net operating balance)
    return X


if __name__ == '__main__':
    X = build()
    os.makedirs(os.path.join(HERE, 'out', 'data'), exist_ok=True)
    X.to_csv(os.path.join(HERE, 'out', 'data', 'panel_ext.csv'), index=False)
    A = X[(X.year >= 1950) & (X.year <= 2019)]
    for c in ['inv', 'ca', 'bal', 'pubsav_wdi', 's_wdi', 'm2y', 'bm_wdi', 'credit_jst', 'crisis', 'tfp_g', 'tot', 'dep', 'inv_id', 'csh_i_id']:
        s = A[c].notna()
        print(f"{c:11s}: {s.sum():6d} obs, {A.loc[s,'iso'].nunique():3d} countries, mean {A[c].mean():.3f}")
    print('money-ratio jumps removed: m2y', int(X.m2y_jumps.sum()), ' bm_wdi', int(X.bm_wdi_jumps.sum()))
    print('identity sample share (GMD):', X.id_nat.sum(), '/', X.s_nat.notna().sum(), '; (PWT):', X.id_pwt.sum(), '/', X.s_pwt.notna().sum())
    print('max |s_nat - inv - ca| on identity sample:', float((X.s_nat - X.inv_id - X.ca_id).abs().max()))
    print('max |s_pwt - csh_i - nx - csh_r| on identity sample:', float((X.s_pwt - X.csh_i_id - X.nx_pwt_id - X.csh_r_id).abs().max()))
