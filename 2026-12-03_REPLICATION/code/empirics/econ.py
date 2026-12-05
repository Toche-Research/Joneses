"""Econometric tools written with numpy only (no statsmodels in the environment):
two-way fixed effects by alternating projections, OLS with country-clustered and Driscoll-Kraay standard errors,
mean-group and common-correlated-effects mean-group (Pesaran 2006) estimators, Hansen (1999) panel threshold
regression with a bootstrap test, sup-Wald tests for one structural break (Andrews 1993) with a fixed-regressor
bootstrap (Hansen 2000), and panel local projections (Jorda 2005)."""
import numpy as np, pandas as pd

def demean(df, cols, fe=('iso', 'year'), tol=1e-10, maxit=500):
    """Two-way within transformation of the columns (unbalanced panel): alternating projections."""
    X = df[list(cols)].to_numpy(float).copy()
    groups = [df[f].to_numpy() for f in fe]
    codes = [pd.factorize(gv)[0] for gv in groups]
    for _ in range(maxit):
        old = X.copy()
        for c in codes:
            n = np.bincount(c)
            for j in range(X.shape[1]):
                X[:, j] -= (np.bincount(c, X[:, j]) / n)[c]
        if np.max(np.abs(X - old)) < tol: break
    return X

def ols(y, X):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b, y - X @ b

def fe_dof(df, fe=('iso', 'year')):
    """Number of parameters absorbed by the within transformation of `demean`: one per level of each fixed
    effect, less the intercepts those levels share. For country and year effects this is
    n_countries + n_years - 1, the count Stata's xtreg charges to the residual degrees of freedom."""
    return sum(int(df[f].nunique()) for f in fe) - (len(fe) - 1)

def cluster_se(X, u, clusters, dof_k=0):
    """Country-clustered (CR1) covariance. `dof_k` is the number of parameters absorbed before the regression
    (the fixed effects of a within transformation, from `fe_dof`), charged to the residual degrees of freedom."""
    XtXi = np.linalg.pinv(X.T @ X)
    cl = pd.factorize(clusters)[0]; G = cl.max() + 1; n, k = X.shape
    meat = np.zeros((k, k))
    S = np.zeros((G, k))
    np.add.at(S, cl, X * u[:, None])
    meat = S.T @ S
    adj = G / (G - 1) * (n - 1) / (n - k - dof_k)
    V = adj * XtXi @ meat @ XtXi
    return np.sqrt(np.diag(V)), V

def driscoll_kraay_se(X, u, time, lags=None):
    """Driscoll-Kraay (1998): robust to cross-sectional and serial correlation (Bartlett kernel)."""
    XtXi = np.linalg.pinv(X.T @ X)
    t = pd.factorize(time, sort=True)[0]; T = t.max() + 1; k = X.shape[1]
    h = np.zeros((T, k)); np.add.at(h, t, X * u[:, None])
    L = lags if lags is not None else int(np.floor(4 * (T / 100) ** (2 / 9)))
    S = h.T @ h
    for l in range(1, L + 1):
        w = 1 - l / (L + 1); G = h[l:].T @ h[:-l]; S += w * (G + G.T)
    V = XtXi @ S @ XtXi
    return np.sqrt(np.diag(V)), V

def fe_regression(df, y, xs, fe=('iso', 'year'), se='cluster', dk_lags=None):
    d = df.dropna(subset=[y] + list(xs)).copy()
    # drop singletons (countries with one observation)
    d = d[d.groupby('iso')[y].transform('size') > 1]
    Z = demean(d, [y] + list(xs), fe=fe)
    yv, X = Z[:, 0], Z[:, 1:]
    b, u = ols(yv, X)
    if se == 'cluster': s, V = cluster_se(X, u, d.iso.to_numpy(), dof_k=fe_dof(d, fe))
    else: s, V = driscoll_kraay_se(X, u, d.year.to_numpy(), lags=dk_lags)
    r2 = 1 - (u @ u) / (yv @ yv)
    return dict(b=b, se=s, V=V, n=len(d), countries=d.iso.nunique(), r2_within=r2, data=d, resid=u)

def mean_group(df, y, x, min_obs=8, cce=False):
    """Mean-group estimator of the slope of y on x (country regressions with a constant); with cce=True the
    regressions are augmented with the cross-sectional averages of y and x in each year (CCE-MG)."""
    d = df.dropna(subset=[y, x]).copy()
    if cce:
        d['ybar'] = d.groupby('year')[y].transform('mean'); d['xbar'] = d.groupby('year')[x].transform('mean')
    slopes = []
    for iso, gi in d.groupby('iso'):
        if len(gi) < min_obs: continue
        cols = [x] + (['ybar', 'xbar'] if cce else [])
        X = np.column_stack([np.ones(len(gi))] + [gi[c].to_numpy() for c in cols])
        b, _ = ols(gi[y].to_numpy(), X)
        slopes.append((iso, b[1]))
    sl = np.array([s for _, s in slopes])
    # robust mean: trim the 2.5% tails of country slopes (a few tiny economies have extreme slopes)
    lo, hi = np.quantile(sl, [0.025, 0.975]); st = sl[(sl >= lo) & (sl <= hi)]
    # n is the number of countries the reported mean and standard error are computed on, which is the
    # trimmed count; n_all is the number of country regressions that ran.
    return dict(mean=st.mean(), se=st.std(ddof=1) / np.sqrt(len(st)), median=np.median(sl), n=len(st),
                n_all=len(sl), slopes=dict(slopes))

def threshold_regression(df, y, x, q, grid_q=(0.15, 0.85), ngrid=60, nboot=300, seed=1):
    """Hansen (1999) fixed-effects panel threshold: y = a_i + t_t + b1 x 1{q <= c} + b2 x 1{q > c} + e.
    Threshold by least squares over a grid of quantiles of q; linearity tested with the bootstrap of Hansen (1996,
    1999) under the null (residual resampling by country, regressors fixed)."""
    d = df.dropna(subset=[y, x, q]).copy(); d = d[d.groupby('iso')[y].transform('size') > 1]
    cands = np.quantile(d[q], np.linspace(*grid_q, ngrid))
    Z0 = demean(d, [y, x]); y0, X0 = Z0[:, 0], Z0[:, 1:]
    b0, u0 = ols(y0, X0); ssr0 = u0 @ u0
    def ssr_at(c, yv):
        dd = d.assign(x1=d[x] * (d[q] <= c), x2=d[x] * (d[q] > c), yy=yv)
        Z = demean(dd, ['yy', 'x1', 'x2']); b, u = ols(Z[:, 0], Z[:, 1:]); return u @ u, b
    prof = np.array([ssr_at(c, d[y].to_numpy())[0] for c in cands])
    j = np.argmin(prof); c_hat = cands[j]; ssr1, b1 = ssr_at(c_hat, d[y].to_numpy())
    n = len(d); F = n * (ssr0 - ssr1) / ssr1
    # bootstrap under the null of linearity: y* = fitted (one regime, with FE) + resampled country residual blocks
    rng = np.random.default_rng(seed)
    fitted = d[y].to_numpy() - u0                   # demeaned-scale residuals added to observed y
    iso = d.iso.to_numpy(); groups = {k: np.where(iso == k)[0] for k in np.unique(iso)}
    Fb = []
    keys = list(groups)
    for _ in range(nboot):
        ystar = fitted.copy()
        for k in keys:
            idx = groups[k]; ystar[idx] += rng.choice(u0[idx], size=len(idx), replace=True)
        Zs = demean(d.assign(yy=ystar), ['yy', x]); bs, us = ols(Zs[:, 0], Zs[:, 1:]); s0 = us @ us
        s1 = min(ssr_at(c, ystar)[0] for c in cands[::3])
        Fb.append(n * (s0 - s1) / s1)
    p = np.mean(np.array(Fb) >= F)
    # LR confidence set for the threshold (Hansen 2000): LR(c) <= 7.35 (95%)
    LR = n * (prof - ssr1) / ssr1; cs = cands[LR <= 7.35]
    # standard errors of the two slopes (country-clustered) at the estimated threshold
    dd = d.assign(x1=d[x] * (d[q] <= c_hat), x2=d[x] * (d[q] > c_hat))
    res = fe_regression(dd, y, ['x1', 'x2'])
    return dict(threshold=c_hat, F=F, p_boot=p, cs=(cs.min(), cs.max()), b=res['b'], se=res['se'], n=n,
                share_low=np.mean(d[q] <= c_hat), profile=(cands, LR))

def sup_wald_break(yv, X, trim=0.15, nboot=199, seed=0):
    """Sup-Wald test for one break in all coefficients of y = X b (Andrews 1993); p-value by a sieve bootstrap that
    keeps the serial correlation of the errors: residuals of the no-break model follow an AR(1) whose innovations are
    resampled (regressors fixed; Hansen 2000 with AR errors). Returns the statistic, the break index, the p-value and
    the coefficients before/after."""
    n, k = X.shape; lo, hi = int(np.floor(trim * n)), int(np.ceil((1 - trim) * n))
    def supF(y):
        b, u = ols(y, X); s0 = u @ u; best = (-np.inf, None)
        for t in range(max(lo, k + 1), min(hi, n - k - 1)):
            _, u1 = ols(y[:t], X[:t]); _, u2 = ols(y[t:], X[t:]); s1 = u1 @ u1 + u2 @ u2
            F = (s0 - s1) / k / (s1 / (n - 2 * k))
            if F > best[0]: best = (F, t)
        return best
    F, t = supF(yv)
    if t is None: return None
    rng = np.random.default_rng(seed); _, u = ols(yv, X)
    phi = np.clip((u[1:] @ u[:-1]) / (u[:-1] @ u[:-1]), -0.95, 0.95); e = u[1:] - phi * u[:-1]; e = e - e.mean()
    def draw():
        v = np.empty(n); v[0] = rng.choice(u)
        ee = rng.choice(e, size=n)
        for t in range(1, n): v[t] = phi * v[t - 1] + ee[t]
        return v
    Fb = [supF(draw())[0] for _ in range(nboot)]
    b1, _ = ols(yv[:t], X[:t]); b2, _ = ols(yv[t:], X[t:])
    return dict(F=F, t=t, p=np.mean(np.array(Fb) >= F), b_before=b1, b_after=b2)

def local_projections(df, y, x, H=10, controls_lags=2, cum=True, horizon_lags=False):
    """Panel local projections with country and year fixed effects:
    y_{i,t+h} - y_{i,t-1} = a_i + t_t + beta_h x_{i,t} + sum_l (gamma_l y_{i,t-l} + delta_l x_{i,t-l}) + e.
    The Driscoll-Kraay truncation is the rule of thumb floor(4 (T/100)^(2/9)) at every horizon; with
    horizon_lags=True it is the larger of that and h + 1, because the error of the projection at horizon h
    is a moving average of order h."""
    d = df.sort_values(['iso', 'year']).copy()
    gb = d.groupby('iso')
    for l in range(1, controls_lags + 1):
        d[f'{y}_l{l}'] = gb[y].shift(l); d[f'{x}_l{l}'] = gb[x].shift(l)
    out = []
    for h in range(H + 1):
        d['lhs'] = gb[y].shift(-h) - d[f'{y}_l1']
        ctrl = [f'{y}_l{l}' for l in range(1, controls_lags + 1)] + [f'{x}_l{l}' for l in range(1, controls_lags + 1)]
        lags = None
        if horizon_lags:
            T = d.dropna(subset=['lhs', x] + ctrl).year.nunique()
            lags = max(int(np.floor(4 * (T / 100) ** (2 / 9))), h + 1)
        r = fe_regression(d, 'lhs', [x] + ctrl, se='dk', dk_lags=lags)
        out.append((h, r['b'][0], r['se'][0], r['n'], r['countries']))
    return pd.DataFrame(out, columns=['h', 'beta', 'se', 'n', 'countries'])

def threshold2(df, y, x, q, c1, grid_q=(0.10, 0.90), ngrid=60):
    """Second threshold given the first (Hansen 1999, sequential): three regimes split at c1 and c2."""
    d = df.dropna(subset=[y, x, q]).copy(); d = d[d.groupby('iso')[y].transform('size') > 1]
    cands = [c for c in np.quantile(d[q], np.linspace(*grid_q, ngrid)) if abs(c - c1) > 1e-9]
    def fit(c2):
        lo, hi = sorted([c1, c2])
        dd = d.assign(x1=d[x] * (d[q] <= lo), x2=d[x] * ((d[q] > lo) & (d[q] <= hi)), x3=d[x] * (d[q] > hi))
        Z = demean(dd, [y, 'x1', 'x2', 'x3']); b, u = ols(Z[:, 0], Z[:, 1:]); return u @ u, dd
    best = min(((fit(c)[0], c) for c in cands), key=lambda t: t[0])
    lo, hi = sorted([c1, best[1]])
    dd = d.assign(x1=d[x] * (d[q] <= lo), x2=d[x] * ((d[q] > lo) & (d[q] <= hi)), x3=d[x] * (d[q] > hi))
    r = fe_regression(dd, y, ['x1', 'x2', 'x3'])
    Z = demean(d.assign(x1=d[x] * (d[q] <= c1), x2=d[x] * (d[q] > c1)), [y, 'x1', 'x2']); _, u = ols(Z[:, 0], Z[:, 1:])
    F2 = len(d) * (u @ u - best[0]) / best[0]
    return dict(c=(lo, hi), b=r['b'], se=r['se'], F2=F2, n=len(d))
