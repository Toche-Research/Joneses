# Tools to compare the upper tail of a distribution on a grid (support points x, masses m) with a Pareto
# tail P(X > x) = (x/x_min)^(-α) (article, Section 7.2). Every statistic is constant, and a known
# function of α, when the tail is exactly Pareto, so plotting it against the threshold both tests the
# Pareto shape and reads α. The model gives a distribution, not a sample: these are population values,
# with no sampling error; for comparisons with data, sample from (x, m) and use sample estimators.

"""Support points in increasing order, merged where equal, with masses normalized to 1."""
function _sorted_support(x::AbstractVector, m::AbstractVector)
    xs, ms = merge_ties(x, m)
    o = sortperm(xs); xs = xs[o]; ms = ms[o] ./ sum(ms)
    keep = ms .> 0
    return xs[keep], ms[keep]
end

"""
    survival(x, m) -> (xs, S)

P(X ≥ x_k) at the sorted support points x_k (the mass at x_k included).
"""
function survival(x::AbstractVector, m::AbstractVector)
    xs, ms = _sorted_support(x, m)
    return xs, reverse(cumsum(reverse(ms)))
end

"""
    local_exponent(x, m) -> (x_mid, ζ)

The local Pareto exponent ζ(x) = -d ln P(X ≥ x)/d ln x, by finite differences between consecutive
support points with x > 0 (evaluated at their geometric mean). Constant (= α) for a Pareto tail; rises
without bound toward the top of a bounded support; rises linearly in x for an exponential tail.
"""
function local_exponent(x::AbstractVector, m::AbstractVector)
    xs, S = survival(x, m)
    sel = xs .> 0; xs = xs[sel]; S = S[sel]
    n = length(xs); n < 2 && return (Float64[], Float64[])
    xm = sqrt.(xs[1:n-1] .* xs[2:n])
    ζ = -(log.(S[2:n]) .- log.(S[1:n-1])) ./ (log.(xs[2:n]) .- log.(xs[1:n-1]))
    return xm, ζ
end

"""
    hill(x, m, xmin) -> α_H

Population Hill estimator (Hill 1975): 1 / E[ln(X/x_min) | X ≥ x_min]. Equal to α at every threshold
for a Pareto tail. NaN if x_min ≤ 0 or there is no mass above it.
"""
function hill(x::AbstractVector, m::AbstractVector, xmin::Real)
    xmin > 0 || return NaN
    xs, ms = _sorted_support(x, m)
    sel = xs .>= xmin; w = sum(ms[sel]); w > 0 || return NaN
    e = sum(ms[sel] .* log.(xs[sel] ./ xmin)) / w
    return e > 0 ? 1 / e : Inf
end

"""
    inverted_pareto(x, m, xmin) -> b

Inverted Pareto coefficient E[X | X ≥ x_min] / x_min, equal to α/(α-1) for a Pareto tail with α > 1
(the statistic of the empirical literature on top shares).
"""
function inverted_pareto(x::AbstractVector, m::AbstractVector, xmin::Real)
    xmin > 0 || return NaN
    xs, ms = _sorted_support(x, m)
    sel = xs .>= xmin; w = sum(ms[sel]); w > 0 || return NaN
    return sum(ms[sel] .* xs[sel]) / w / xmin
end

"""
    pareto_distance(x, m, xmin) -> (D, α)

Kolmogorov distance between the conditional tail P(X ≥ x | X ≥ x_min) and the Pareto tail
(x/x_min)^(-α) with α = hill(x, m, x_min), over the support points x ≥ x_min.
"""
function pareto_distance(x::AbstractVector, m::AbstractVector, xmin::Real)
    α = hill(x, m, xmin); isfinite(α) || return (D=NaN, α=α)
    xs, S = survival(x, m)
    sel = xs .>= xmin; any(sel) || return (D=NaN, α=α)
    Sc = S[sel] ./ S[sel][1]
    return (D=maximum(abs.(Sc .- (xs[sel] ./ xs[sel][1]) .^ (-α))), α=α)
end

"""
    best_pareto_tail(x, m; quantiles=0.5:0.01:0.99) -> (xmin, α, D, quantile)

The threshold that makes the tail closest to Pareto, in the spirit of Clauset, Shalizi and Newman
(2009): x_min is chosen among the given quantiles of the distribution to minimize `pareto_distance`.
"""
function best_pareto_tail(x::AbstractVector, m::AbstractVector; quantiles=0.5:0.01:0.99)
    best = (xmin=NaN, α=NaN, D=Inf, quantile=NaN)
    for q in quantiles
        xq = quantile_interpolated(x, m, q); xq > 0 || continue
        r = pareto_distance(x, m, xq)
        isfinite(r.D) && r.D < best.D && (best = (xmin=xq, α=r.α, D=r.D, quantile=q))
    end
    return best
end

"""
    tail_statistics(x, m; quantiles=(0.9, 0.99, 0.999)) -> Vector{Pair}

Hill estimator and inverted Pareto coefficient at the given quantiles, the best Pareto fit
(`best_pareto_tail`), and the top-share ratio: share of the top 0.1% over share of the top 1%, which
equals 10^(1/α - 1) for a Pareto tail.
"""
function tail_statistics(x::AbstractVector, m::AbstractVector; quantiles=(0.9, 0.99, 0.999))
    out = Pair{String,Float64}[]
    for q in quantiles
        xq = quantile_interpolated(x, m, q); tag = replace(string(round(100q, digits=1)), "." => "_")
        push!(out, "hill_p$tag" => hill(x, m, xq), "inverted_pareto_p$tag" => inverted_pareto(x, m, xq))
    end
    b = best_pareto_tail(x, m)
    push!(out, "pareto_best_alpha" => b.α, "pareto_best_distance" => b.D, "pareto_best_quantile" => b.quantile)
    t1 = top_share(x, m, 0.01)
    push!(out, "top01_over_top1" => t1 > 0 ? top_share(x, m, 0.001) / t1 : NaN)
    return out
end
