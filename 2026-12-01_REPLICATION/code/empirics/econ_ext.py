"""Additional estimators for robustness.py (numpy only; econ.py is left unchanged):
fixed-effects two-stage least squares with country-clustered standard errors, the cluster-robust first-stage F,
the Anderson-Rubin confidence set (robust to weak instruments), five-year averaging identical to analysis.py, and
panel local projections with a common control set across outcomes (so that responses of components add up)."""
import numpy as np, pandas as pd
from econ import demean, ols, cluster_se, driscoll_kraay_se, fe_dof


def averages(df, cols, width=5, start=1950, end=2019, min_years=3):
    """Identical to analysis.averages: non-overlapping five-year means, at least min_years years per cell."""
    d = df[(df.year >= start) & (df.year <= end)].copy()
    d['period'] = start + ((d.year - start) // width) * width
    agg = d.groupby(['iso', 'period'])[cols].agg(['mean', 'count'])
    out = pd.DataFrame({c: agg[(c, 'mean')].where(agg[(c, 'count')] >= min_years) for c in cols}).reset_index()
    return out.rename(columns={'period': 'year'})


def _prep(df, cols, fe=('iso', 'year')):
    d = df.dropna(subset=list(cols)).copy()
    d = d[d.groupby('iso')[cols[0]].transform('size') > 1]
    return d, demean(d, list(cols), fe=fe)


def ar_end(accept, inside, outside, iters=50):
    """The end of a confidence set between an accepted point (inside) and a rejected point (outside), by bisection."""
    a, b = float(inside), float(outside)
    for _ in range(iters):
        m = 0.5 * (a + b)
        if accept(m): a = m
        else: b = m
    return 0.5 * (a + b)


def ar_round_out(x, side, d=2):
    """An end of an Anderson-Rubin set at d decimals, rounded outward (side -1: the lower end, down; +1: the upper end,
    up), to be applied to the end located by bisection (ar_exact), so that the printed set contains the set."""
    from decimal import Decimal, ROUND_FLOOR, ROUND_CEILING
    s = str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_FLOOR if side < 0 else ROUND_CEILING))
    return s if float(s) != 0 else s.lstrip('-')


def iv_fe(df, y, endog, instr, exog=(), fe=('iso', 'year'), ar_grid=None):
    """2SLS of y on [endog, exog] with instruments [instr, exog], after the two-way within transformation.
    Returns the coefficients, clustered s.e., the first stage (coefficients, s.e., cluster-robust F on the excluded
    instruments) and, for one endogenous regressor, the Anderson-Rubin 95% confidence set over ar_grid
    ('ar': the smallest and largest accepted grid points; 'ar_exact': the two ends located by bisection)."""
    cols = [y, endog] + list(instr) + list(exog)
    d, Z = _prep(df, cols, fe)
    yv = Z[:, 0]; x = Z[:, [1]]; zi = Z[:, 2:2 + len(instr)]; w = Z[:, 2 + len(instr):]
    cl = d.iso.to_numpy()
    Zf = np.column_stack([zi, w]); X = np.column_stack([x, w])
    # first stage
    dk = fe_dof(d, fe)
    pi, v = ols(x[:, 0], Zf); spi, Vpi = cluster_se(Zf, v, cl, dof_k=dk)
    k = len(instr); Vk = Vpi[:k, :k]; F = float(pi[:k] @ np.linalg.solve(Vk, pi[:k]) / k)
    Xh = np.column_stack([Zf @ pi, w])
    b = np.linalg.solve(Xh.T @ X, Xh.T @ yv); u = yv - X @ b
    se, V = cluster_se(Xh, u, cl, dof_k=dk)
    # Driscoll-Kraay for 2SLS: the sandwich in the fitted regressors with the structural residual, as for the
    # clustered s.e. above (Xh'X = Xh'Xh, the fitted values being a projection of X)
    se_dk, _ = driscoll_kraay_se(Xh, u, d.year.to_numpy())
    out = dict(b=b, se=se, se_dk=se_dk, n=len(d), countries=d.iso.nunique(), fs_b=pi[:k], fs_se=spi[:k], fs_F=F)
    if ar_grid is not None:
        crit = {1: 3.841, 2: 5.991, 3: 7.815}[k]

        def accept(b0):
            r0 = yv - b0 * x[:, 0]
            c, e = ols(r0, Zf); s, Vc = cluster_se(Zf, e, cl, dof_k=dk)
            return float(c[:k] @ np.linalg.solve(Vc[:k, :k], c[:k])) <= crit
        acc = np.array([accept(b0) for b0 in ar_grid]); g = np.asarray(ar_grid)
        if not acc.any(): out['ar'] = ('empty',)
        else:
            inside = g[acc]
            bounded = not (acc[0] or acc[-1])
            contiguous = acc[np.argmax(acc):len(acc) - np.argmax(acc[::-1])].all()
            out['ar'] = (inside.min(), inside.max(), bounded, contiguous)
            # The ends of the set lie between the last accepted and the first rejected grid point. They are located
            # by bisection, so that a printed end can be rounded outward from the end itself: rounding the last
            # accepted grid point outward can leave an end inside the set (an end of -0.0118 would print as -0.01).
            i0 = int(np.argmax(acc)); i1 = len(acc) - 1 - int(np.argmax(acc[::-1]))
            out['ar_exact'] = (ar_end(accept, g[i0], g[i0 - 1]) if i0 > 0 else float(g[i0]),
                               ar_end(accept, g[i1], g[i1 + 1]) if i1 < len(g) - 1 else float(g[i1]))
    return out


def fe_ols(df, y, xs, fe=('iso', 'year')):
    """Same estimator as econ.fe_regression with clustered s.e. (kept here so that robustness.py can choose the sample
    rows explicitly)."""
    d, Z = _prep(df, [y] + list(xs), fe)
    b, u = ols(Z[:, 0], Z[:, 1:]); s, V = cluster_se(Z[:, 1:], u, d.iso.to_numpy(), dof_k=fe_dof(d, fe))
    sdk, _ = driscoll_kraay_se(Z[:, 1:], u, d.year.to_numpy())      # second set of s.e., reported beside the clustered
    return dict(b=b, se=s, se_dk=sdk, V=V, n=len(d), countries=d.iso.nunique(), data=d)


def local_projections_common(df, outcomes, x, H=10, lags=2):
    """Panel local projections with country and year effects and a common control set (lags of x and of every
    outcome), estimated on a common sample at each horizon, so that if outcome_0 = outcome_1 + outcome_2 the responses add up exactly:
    y_{i,t+h} - y_{i,t-1} = a_i + t_t + beta_h x_{i,t} + controls + e; Driscoll-Kraay s.e."""
    d = df.sort_values(['iso', 'year']).copy(); gb = d.groupby('iso')
    ctrl = []
    for v in list(outcomes) + [x]:
        for l in range(1, lags + 1):
            d[f'{v}_l{l}'] = gb[v].shift(l); ctrl.append(f'{v}_l{l}')
    for v in outcomes:
        for h in range(H + 1): d[f'{v}_h{h}'] = gb[v].shift(-h) - d[f'{v}_l1']
    rows = []
    for h in range(H + 1):
        dh = d.dropna(subset=[x] + ctrl + [f'{v}_h{h}' for v in outcomes])
        dh = dh[dh.groupby('iso')[x].transform('size') > 1]
        for v in outcomes:
            Z = demean(dh, [f'{v}_h{h}', x] + ctrl)
            b, u = ols(Z[:, 0], Z[:, 1:]); s, _ = driscoll_kraay_se(Z[:, 1:], u, dh.year.to_numpy())
            rows.append((v, h, b[0], s[0], len(dh)))
    return pd.DataFrame(rows, columns=['outcome', 'h', 'beta', 'se', 'n'])


WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def wild_cluster_p(df, y, xs, test, B=1999, seed=7, fe=('iso', 'year')):
    """Wild-cluster restricted bootstrap (WCR, Webb six-point weights; Cameron, Gelbach and Miller 2008; Webb 2023)
    p-value for H0: coefficient on `test` = 0 in the two-way FE regression of y on xs, clustered by country.
    The null is imposed, bootstrap outcomes are rebuilt in levels and re-demeaned at every draw (exact within
    transformation), and the statistic is the cluster-robust t. Returns (t, p, number of clusters)."""
    d, Z = _prep(df, [y] + list(xs), fe)
    yv, X = Z[:, 0], Z[:, 1:]; j = list(xs).index(test); cl = pd.factorize(d.iso)[0]; G = cl.max() + 1
    dk = fe_dof(d, fe)
    b, u = ols(yv, X); s, _ = cluster_se(X, u, d.iso.to_numpy(), dof_k=dk); t0 = b[j] / s[j]
    Xr = np.delete(X, j, axis=1); br, ur = ols(yv, Xr)
    fit_lvl = d[y].to_numpy() - ur                     # level outcome minus restricted residual (FE part kept)
    rng = np.random.default_rng(seed); ts = np.empty(B)
    for i in range(B):
        ys = fit_lvl + ur * rng.choice(WEBB, G)[cl]
        Zs = demean(d.assign(_ys=ys), ['_ys'], fe=fe)[:, 0]
        bb, uu = ols(Zs, X); ss, _ = cluster_se(X, uu, d.iso.to_numpy(), dof_k=dk); ts[i] = bb[j] / ss[j]
    return float(t0), float(np.mean(np.abs(ts) >= abs(t0))), int(G)


def iv_multi(df, y, endog, instr, exog=(), fe=('iso', 'year')):
    """FE-2SLS with several endogenous regressors; clustered s.e.; Sanderson-Windmeijer-type diagnostics are not
    computed -- reported first-stage F are the cluster-robust joint F of the excluded instruments in each first stage."""
    cols = [y] + list(endog) + list(instr) + list(exog)
    d, Z = _prep(df, cols, fe)
    ne, ni = len(endog), len(instr)
    yv = Z[:, 0]; Xe = Z[:, 1:1 + ne]; Zi = Z[:, 1 + ne:1 + ne + ni]; W = Z[:, 1 + ne + ni:]
    Zf = np.column_stack([Zi, W]); X = np.column_stack([Xe, W]); cl = d.iso.to_numpy()
    dk = fe_dof(d, fe)
    Xh = []; Fs = []
    for k in range(ne):
        pi, v = ols(Xe[:, k], Zf); _, Vp = cluster_se(Zf, v, cl, dof_k=dk)
        Fs.append(float(pi[:ni] @ np.linalg.solve(Vp[:ni, :ni], pi[:ni]) / ni)); Xh.append(Zf @ pi)
    Xh = np.column_stack(Xh + [W]) if W.shape[1] else np.column_stack(Xh)
    b = np.linalg.solve(Xh.T @ X, Xh.T @ yv); u = yv - X @ b
    se, V = cluster_se(Xh, u, cl, dof_k=dk)
    return dict(b=b, se=se, V=V, n=len(d), countries=d.iso.nunique(), fs_F=Fs)


def control_function(df, y, endog, instr, exog=(), fe=('iso', 'year')):
    """Durbin-Wu-Hausman test by control function: add the first-stage residual to the FE regression of y on
    [endog, exog]; returns (coefficient, clustered s.e., t) of the residual. Under exogeneity the t is valid."""
    cols = [y, endog] + list(instr) + list(exog)
    d, Z = _prep(df, cols, fe)
    yv = Z[:, 0]; x = Z[:, 1]; Zf = Z[:, 2:]; W = Z[:, 2 + len(instr):]
    pi, v = ols(x, Zf)
    X = np.column_stack([x, W, v]) if W.shape[1] else np.column_stack([x, v])
    b, u = ols(yv, X); s, _ = cluster_se(X, u, d.iso.to_numpy(), dof_k=fe_dof(d, fe))
    return float(b[-1]), float(s[-1]), float(b[-1] / s[-1])


def threshold_wild(df, y, x, q, grid_q=(0.15, 0.85), ngrid=60, grid2_q=(0.10, 0.90), B=999, seed=11, fe=('iso', 'year')):
    """Hansen (1999) fixed-effects panel threshold model with inference that keeps within-country dependence:
    y = a_i + t_t + b1 x 1{q<=c} + b2 x 1{q>c} + e. Threshold by least squares over ngrid quantiles of q (full grid
    for the sample and every bootstrap statistic). Linearity test: wild-cluster bootstrap by country (Rademacher
    weights) of the restricted (linear) residuals, F recomputed on the full grid. Second threshold (sequential, c1
    fixed): F2 bootstrapped under the one-threshold null with the same scheme. LR 95% confidence set for c1 (Hansen
    2000; LR <= 7.35). Returns slopes with country-clustered s.e. at the estimates."""
    d = df.dropna(subset=[y, x, q]).copy(); d = d[d.groupby('iso')[y].transform('size') > 1].reset_index(drop=True)
    n = len(d); xv = d[x].to_numpy(); qv = d[q].to_numpy()
    cands = np.quantile(qv, np.linspace(*grid_q, ngrid))
    def dm(cols): return demean(d.assign(**cols), list(cols), fe=fe)
    X0 = dm({'_x': xv})
    Xc = [dm({'_a': xv * (qv <= c), '_b': xv * (qv > c)}) for c in cands]
    def demy(v): return demean(d.assign(_y=v), ['_y'], fe=fe)[:, 0]
    def ssr(yd, X): b, u = ols(yd, X); return u @ u
    yd = demy(d[y].to_numpy())
    s0 = ssr(yd, X0); prof = np.array([ssr(yd, X) for X in Xc]); j = int(prof.argmin()); c1 = cands[j]; s1 = prof[j]
    F1 = n * (s0 - s1) / s1; LR = n * (prof - s1) / s1; cs = cands[LR <= 7.35]
    c2c = np.array([c for c in np.quantile(qv, np.linspace(*grid2_q, ngrid)) if abs(c - c1) > 1e-12])
    def X3(c2):
        lo, hi = sorted([c1, c2]); return dm({'_a': xv * (qv <= lo), '_b': xv * ((qv > lo) & (qv <= hi)), '_c': xv * (qv > hi)})
    X3c = [X3(c) for c in c2c]
    prof2 = np.array([ssr(yd, X) for X in X3c]); k = int(prof2.argmin()); c2 = c2c[k]; s2 = prof2[k]; F2 = n * (s1 - s2) / s2
    b0, u0 = ols(yd, X0); fit0 = yd - u0
    b1, u1 = ols(yd, Xc[j]); fit1 = yd - u1
    cl = pd.factorize(d.iso)[0]; G = cl.max() + 1; rng = np.random.default_rng(seed)
    F1b = np.empty(B); F2b = np.empty(B)
    for i in range(B):
        w = rng.choice([-1.0, 1.0], size=G)[cl]
        ys = demy(fit0 + u0 * w); a0 = ssr(ys, X0); m = min(ssr(ys, X) for X in Xc); F1b[i] = n * (a0 - m) / m
        ys = demy(fit1 + u1 * w); a1 = ssr(ys, Xc[j]); m2 = min(ssr(ys, X) for X in X3c); F2b[i] = n * (a1 - m2) / m2
    # slopes and clustered s.e. at the estimates
    cl_ = d.iso.to_numpy(); dk = fe_dof(d, fe)
    bb, uu = ols(yd, Xc[j]); sb, _ = cluster_se(Xc[j], uu, cl_, dof_k=dk)
    lo, hi = sorted([c1, c2]); X3h = X3(c2); bb3, uu3 = ols(yd, X3h); sb3, _ = cluster_se(X3h, uu3, cl_, dof_k=dk)
    return dict(n=n, countries=d.iso.nunique(), c1=float(c1), F1=float(F1), p1=float(np.mean(F1b >= F1)), q95_1=float(np.quantile(F1b, 0.95)),
                cs=(float(cs.min()), float(cs.max())), b=list(bb), se=list(sb), share_low=float(np.mean(qv <= c1)),
                c2=(float(lo), float(hi)), F2=float(F2), p2=float(np.mean(F2b >= F2)), q95_2=float(np.quantile(F2b, 0.95)), b3=list(bb3), se3=list(sb3),
                profile=(cands.tolist(), LR.tolist()))


def threshold_full(df, y, x, q, trim=0.15, trim2=0.10, B=999, seed=11, fe=('iso', 'year')):
    """Hansen (1999) fixed-effects panel threshold model on the FULL grid of distinct threshold values (third internal
    round). Exact two-way projection M; candidate thresholds = every distinct q leaving at least `trim` of observations
    in each regime (second threshold: `trim2`). sigma^2 = S1 / (n - rank(FE) - k) (Hansen's degrees of freedom).
    F1 tested by a wild-cluster bootstrap by country (Webb weights) under linearity; F2 (second threshold, c1 fixed) under
    the one-threshold model; F recomputed on the full grid at every draw. LR set {c: LR(c) <= 7.35} (Hansen 2000): it is
    homoskedastic and not robust to within-country correlation, so it is indicative only; returned as the accepted
    points, their range, a contiguity flag and the lowest LR away from the main dip (below 0.15 of US income)."""
    d = df.dropna(subset=[y, x, q]).copy(); d = d[d.groupby('iso')[y].transform('size') > 1].reset_index(drop=True)
    n = len(d)
    D = np.column_stack([pd.get_dummies(d[f]).to_numpy(float) for f in fe])
    M = np.eye(n) - D @ np.linalg.pinv(D, rcond=1e-10); rk = int(np.linalg.matrix_rank(D))
    yv = M @ d[y].to_numpy(float); xv = d[x].to_numpy(float); qv = d[q].to_numpy(float)
    qs = np.sort(qv)
    def grid_of(t): return np.unique(qs[int(np.ceil(t * n)) - 1:int(np.floor((1 - t) * n))])
    grid = grid_of(trim)
    def stack(cols_fn, cands):
        XX = np.stack([M @ cols_fn(c) for c in cands])                    # (K, n, k)
        A = np.linalg.pinv(np.einsum('kni,knj->kij', XX, XX))           # (K, k, k)
        return XX, A
    def Svec(yy, XX, A):
        v = np.einsum('kni,n->ki', XX, yy); return yy @ yy - np.einsum('ki,kij,kj->k', v, A, v)
    X0 = (M @ xv)[:, None]; A0 = 1.0 / (X0[:, 0] @ X0[:, 0])
    def S0(yy): v = X0[:, 0] @ yy; return yy @ yy - v * v * A0
    X1, A1 = stack(lambda c: np.column_stack([xv * (qv <= c), xv * (qv > c)]), grid)
    prof = Svec(yv, X1, A1); j = int(prof.argmin()); c1 = grid[j]; s1 = prof[j]
    dof1 = n - rk - 2; F1 = (S0(yv) - s1) / (s1 / dof1)
    LR = (prof - s1) / (s1 / dof1); acc = grid[LR <= 7.35]
    inside = (grid >= acc.min()) & (grid <= acc.max()); contiguous = bool(np.all(LR[inside] <= 7.35))
    away = grid < 0.15
    sec = (float(grid[away][LR[away].argmin()]), float(LR[away].min())) if away.any() else None
    grid2 = grid_of(trim2); grid2 = grid2[grid2 != c1]
    def three(c):
        a, b = sorted([c1, c]); return np.column_stack([xv * (qv <= a), xv * ((qv > a) & (qv <= b)), xv * (qv > b)])
    X3, A3 = stack(three, grid2)
    prof2 = Svec(yv, X3, A3); k = int(prof2.argmin()); c2 = grid2[k]; s2 = prof2[k]
    dof2 = n - rk - 3; F2 = (s1 - s2) / (s2 / dof2)
    # fits under the nulls
    b0 = (X0[:, 0] @ yv) * A0; fit0 = X0[:, 0] * b0; u0 = yv - fit0
    b1 = A1[j] @ (X1[j].T @ yv); fit1 = X1[j] @ b1; u1 = yv - fit1
    cl = pd.factorize(d.iso)[0]; G = cl.max() + 1; rng = np.random.default_rng(seed)
    F1b = np.empty(B); F2b = np.empty(B)
    for i in range(B):
        w = rng.choice(WEBB, G)[cl]
        ys = M @ (fit0 + u0 * w); m = Svec(ys, X1, A1).min(); F1b[i] = (S0(ys) - m) / (m / dof1)
        ys = M @ (fit1 + u1 * w); a1 = Svec(ys, X1[j:j + 1], A1[j:j + 1])[0]; m2 = Svec(ys, X3, A3).min(); F2b[i] = (a1 - m2) / (m2 / dof2)
    cl_ = d.iso.to_numpy()
    assert rk == fe_dof(d, fe), (rk, fe_dof(d, fe))     # the same count the F statistics above charge
    u = yv - fit1; sb, _ = cluster_se(X1[j], u, cl_, dof_k=rk)
    b3 = A3[k] @ (X3[k].T @ yv); u3 = yv - X3[k] @ b3; sb3, _ = cluster_se(X3[k], u3, cl_, dof_k=rk)
    lo, hi = sorted([c1, c2])
    return dict(n=n, countries=d.iso.nunique(), grid_points=len(grid), c1=float(c1), F1=float(F1), p1=float(np.mean(F1b >= F1)),
                lr_set=(float(acc.min()), float(acc.max())), lr_contiguous=contiguous, lr_points=len(acc), lr_secondary=sec,
                b=list(b1), se=list(sb), share_low=float(np.mean(qv <= c1)),
                c2=(float(lo), float(hi)), F2=float(F2), p2=float(np.mean(F2b >= F2)), b3=list(b3), se3=list(sb3),
                share_mid=float(np.mean((qv > lo) & (qv <= hi))))
