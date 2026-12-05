# Shape of a distribution given by values x and probability masses m: interpolated quantiles, quantile
# ratios, top and bottom shares, the upper tail, the mass at the borrowing limit, and the speed at which
# a statistic returns to its steady state. Everything is computed from the grid masses.

"""
    quantile_interpolated(x, m, q)

Quantile q ∈ [0, 1] of x with masses m, interpolated linearly between the support points placed at the
midpoints of their probability masses (Hazen plotting positions: the k-th smallest distinct value sits
at cumulative probability C_{k-1} + m_k/2, where m_k is the total mass of the states with that value,
so that, e.g., a wealth level counts once whatever the income states). Unlike `weighted_quantile` it moves continuously when masses
move between grid points, which makes quantile paths smooth. Inside an atom (e.g. the mass at the
borrowing limit) it returns values slightly above the atom: report the atom itself with
`constrained_share`. Support points with mass below 10⁻¹² of the total are ignored: when a quantile
falls exactly between two clusters of mass (e.g. the median of income with two equally likely income
states), states with negligible mass at the edges of the clusters would otherwise make it flip with
rounding errors.
"""
function quantile_interpolated(x::AbstractVector, m::AbstractVector, q::Real)
    keep = m .> 1e-12 * sum(m)        # support points with negligible mass would make the result depend on rounding
    xs, ms = merge_ties(x[keep], m[keep])
    ms = ms ./ sum(ms)
    F = cumsum(ms) .- ms ./ 2
    q <= F[1] && return xs[1]
    q >= F[end] && return xs[end]
    k = searchsortedfirst(F, q)
    θ = (q - F[k-1]) / (F[k] - F[k-1])
    return xs[k-1] + θ * (xs[k] - xs[k-1])
end

"""
    merge_ties(x, m) -> (values, masses)

The distinct values of x in increasing order, each with the total mass of the states that have it
(e.g. one point per wealth level, whatever the income state).
"""
function merge_ties(x::AbstractVector, m::AbstractVector)
    o = sortperm(x); xs = Float64[]; ms = Float64[]
    for k in o
        if !isempty(xs) && x[k] == xs[end]
            ms[end] += m[k]
        else
            push!(xs, x[k]); push!(ms, m[k])
        end
    end
    return xs, ms
end

"""Share of the total held by the bottom fraction `bottom` of the population (NaN if shares are undefined)."""
bottom_share(x::AbstractVector, m::AbstractVector, bottom::Real) = 1 - top_share(x, m, 1 - bottom)

"""
    pareto_tail(x, m; top=0.10) -> (α, r2, npoints)

Pareto exponent of the upper tail: minus the slope of log P(X ≥ x) on log x over the support points
in the top fraction `top` of the population with x > 0 (least squares, one point per support point).
A Pareto tail gives a straight line with slope -α; the fit r² says how straight it is. A tail that is
bounded or thinner than Pareto (as in models with bounded income and r < ρ) gives a large α that grows
as the cut-off rises. NaN if fewer than 5 points.
"""
function pareto_tail(x::AbstractVector, m::AbstractVector; top=0.10)
    o = sortperm(x); xs = x[o]; ms = m[o] ./ sum(m)
    surv = reverse(cumsum(reverse(ms)))          # P(X ≥ x_k)
    sel = (surv .<= top) .& (xs .> 0) .& (ms .> 0)
    n = count(sel); n < 5 && return (α=NaN, r2=NaN, npoints=n)
    lx = log.(xs[sel]); ls = log.(surv[sel])
    X = [ones(n) lx]; β = X \ ls
    res = ls .- X * β; tot = ls .- sum(ls) / n
    return (α=-β[2], r2=1 - sum(abs2, res) / sum(abs2, tot), npoints=n)
end

"""
    constrained_share(S, m) -> (total, by_state)

Mass at the borrowing limit (the first grid point): in total, and conditional on each income state
(mass at a_min in state j divided by the mass of state j). The mass of high-income states at a_min is
a discretization artifact that vanishes with the grid step (Appendix B).
"""
function constrained_share(S::StateSpace, m::AbstractVector)
    M = reshape(m, S.na, S.nz)
    by = [M[1, j] / max(sum(M[:, j]), eps()) for j in 1:S.nz]
    return (total=sum(M[1, :]) / sum(m), by_state=by)
end

"""
    half_life(t, x, x_end) -> Float64

First time at which the distance of x(t) to its end value x_end has fallen to half of its distance at
t[1] (linear interpolation between periods); 0 if x starts at x_end, NaN if it never does.
"""
function half_life(t::AbstractVector, x::AbstractVector, x_end::Real)
    d0 = abs(x[1] - x_end)
    (d0 < 1e-12 * max(1.0, abs(x_end)) || !isfinite(d0)) && return 0.0
    for n in 2:length(x)
        d = abs(x[n] - x_end)
        if d <= d0 / 2
            dp = abs(x[n-1] - x_end)
            return t[n-1] + (dp - d0 / 2) / (dp - d) * (t[n] - t[n-1])
        end
    end
    return NaN
end

const SHAPE_QUANTILES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)

"""
    distribution_shape(x, m) -> Vector{Pair{String,Float64}}

Mean, interpolated quantiles p1 … p99, ratios p90/p10, p90/p50, p50/p10, mean/median, Gini, shares
of the top 10%, 1%, 0.1% and of the bottom 50%, and the Pareto exponent of the top 10% (with its fit).
Ratios and shares are NaN where they are undefined (non-positive denominators or totals).
"""
function distribution_shape(x::AbstractVector, m::AbstractVector)
    out = Pair{String,Float64}[]
    μ = sum(x .* m) / sum(m); push!(out, "mean" => μ)
    q = Dict(p => quantile_interpolated(x, m, p) for p in SHAPE_QUANTILES)
    for p in SHAPE_QUANTILES; push!(out, "p$(round(Int, 100p))" => q[p]); end
    ratio(a, b) = b > 0 && a >= 0 ? a / b : NaN
    push!(out, "p90_p10" => ratio(q[0.9], q[0.1]), "p90_p50" => ratio(q[0.9], q[0.5]),
          "p50_p10" => ratio(q[0.5], q[0.1]), "mean_median" => ratio(μ, q[0.5]))
    push!(out, "gini" => gini(x, m), "top10_share" => top_share(x, m, 0.10), "top1_share" => top_share(x, m, 0.01),
          "top01_share" => top_share(x, m, 0.001), "bottom50_share" => bottom_share(x, m, 0.50))
    pt = pareto_tail(x, m; top=0.10)
    push!(out, "pareto_alpha_top10" => pt.α, "pareto_r2_top10" => pt.r2)
    return out
end
