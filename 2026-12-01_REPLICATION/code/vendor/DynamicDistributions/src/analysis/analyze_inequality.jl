# Inequality measures of a distribution given by values and probability masses.

"""
    lorenz(x, m) -> (population_share, value_share)

Lorenz curve of variable x with masses m (both vectors), sorted ascending.
"""
function lorenz(x::AbstractVector, m::AbstractVector)
    o = sortperm(x)
    xs, ms = x[o], m[o] ./ sum(m)
    pop = [0.0; cumsum(ms)]
    val = [0.0; cumsum(xs .* ms)] ./ sum(xs .* ms)
    return pop, val
end

"""
    shares_defined(x, m)

Shares of a total (Lorenz curve, Gini, top shares) are meaningful only when the total is clearly
positive (here: at least 1% of the total of absolute values). They are not, for example, for bonds in
zero net supply, whose total is 0 up to the solver tolerance.
"""
shares_defined(x::AbstractVector, m::AbstractVector) = sum(x .* m) > 1e-2 * sum(abs.(x) .* m)

"""Gini coefficient (trapezoid rule on the Lorenz curve; > 1 possible with negative values;
NaN when the total is not clearly positive, see `shares_defined`)."""
function gini(x::AbstractVector, m::AbstractVector)
    shares_defined(x, m) || return NaN
    pop, val = lorenz(x, m)
    1 - sum((pop[2:end] .- pop[1:end-1]) .* (val[2:end] .+ val[1:end-1]))
end

"""Weighted quantile q ∈ [0,1] of x with masses m (lower quantile, no interpolation)."""
function weighted_quantile(x::AbstractVector, m::AbstractVector, q::Real)
    o = sortperm(x); cm = cumsum(m[o]) ./ sum(m)
    x[o][min(searchsortedfirst(cm, q), length(x))]
end

"""Share of the total held by the top fraction `top` of the population. A state whose mass straddles
the cut-off contributes the fraction of its mass above it (linear interpolation on the Lorenz curve,
exact for a discrete distribution)."""
function top_share(x::AbstractVector, m::AbstractVector, top::Real)
    shares_defined(x, m) || return NaN
    pop, val = lorenz(x, m)
    p = 1 - top
    k = clamp(searchsortedfirst(pop, p), 2, length(pop))
    θ = pop[k] == pop[k-1] ? 1.0 : (p - pop[k-1]) / (pop[k] - pop[k-1])
    1 - (val[k-1] + θ * (val[k] - val[k-1]))
end

# ── Further measures (Cowell 2000, Measuring Inequality; Atkinson 1970; Kolm 1976) ──────────────────────
# All take values x and masses m (normalized internally). Measures built on logs or ratios to the mean
# need x > 0 (or x ≥ 0 where stated) and a positive mean; they return NaN otherwise, e.g. for wealth with
# debt at the borrowing limit. The Kolm index is translation invariant and accepts any sign.

_mean(x, m) = sum(x .* m) / sum(m)
_positive(x, m) = all(x[m .> 0] .> 0)
_nonnegative(x, m) = all(x[m .> 0] .>= 0)

"""Coefficient of variation: standard deviation over mean (NaN if the mean is not positive)."""
function coefficient_of_variation(x::AbstractVector, m::AbstractVector)
    μ = _mean(x, m); μ > 0 || return NaN
    sqrt(_mean((x .- μ) .^ 2, m)) / μ
end

"""Variance of log x (NaN unless x > 0 wherever there is mass)."""
function variance_of_logs(x::AbstractVector, m::AbstractVector)
    _positive(x, m) || return NaN
    k = m .> 0; lx = log.(x[k]); w = m[k]
    _mean((lx .- _mean(lx, w)) .^ 2, w)
end

"""
    generalized_entropy(x, m, α)

GE(α) = Σ p [(x/μ)^α - 1] / (α(α-1)); GE(0) is the mean log deviation, GE(1) the Theil index and GE(2) half the
squared coefficient of variation. Needs x > 0 for α ≤ 0 (x ≥ 0 for α > 0) and μ > 0.
"""
function generalized_entropy(x::AbstractVector, m::AbstractVector, α::Real)
    μ = _mean(x, m); μ > 0 || return NaN
    (α > 0 ? _nonnegative(x, m) : _positive(x, m)) || return NaN
    k = m .> 0; s = x[k] ./ μ; p = m[k] ./ sum(m)
    α == 0 && return -sum(p .* log.(s))
    α == 1 && return sum(p .* [si > 0 ? si * log(si) : 0.0 for si in s])
    return sum(p .* (s .^ α .- 1)) / (α * (α - 1))
end

"""Theil index T = GE(1) = Σ p (x/μ) log(x/μ)."""
theil(x::AbstractVector, m::AbstractVector) = generalized_entropy(x, m, 1)

"""Mean log deviation GE(0) = Σ p log(μ/x)."""
mean_log_deviation(x::AbstractVector, m::AbstractVector) = generalized_entropy(x, m, 0)

"""
    atkinson(x, m, ε)

Atkinson index 1 - x_ede/μ, with x_ede the equally distributed equivalent (Σ p x^(1-ε))^(1/(1-ε)), or exp(Σ p log x)
when ε = 1. ε is the aversion to inequality; ε ≥ 1 needs x > 0, ε < 1 needs x ≥ 0.
"""
function atkinson(x::AbstractVector, m::AbstractVector, ε::Real)
    μ = _mean(x, m); μ > 0 || return NaN
    (ε >= 1 ? _positive(x, m) : _nonnegative(x, m)) || return NaN
    k = m .> 0; p = m[k] ./ sum(m)
    ede = ε == 1 ? exp(sum(p .* log.(x[k]))) : sum(p .* x[k] .^ (1 - ε))^(1 / (1 - ε))
    return 1 - ede / μ
end

"""
    kolm(x, m, κ)

Kolm (1976) absolute index (1/κ) log Σ p exp(κ(μ - x)), κ > 0: the amount per head that could be removed from an
equal distribution without lowering welfare. Invariant to adding a constant to all x, measured in the units of x,
and defined for any sign of x (computed with a shift for numerical stability).
"""
function kolm(x::AbstractVector, m::AbstractVector, κ::Real)
    κ > 0 || throw(ArgumentError("κ must be > 0"))
    μ = _mean(x, m); k = m .> 0; p = m[k] ./ sum(m); z = κ .* (μ .- x[k]); zmax = maximum(z)
    return (zmax + log(sum(p .* exp.(z .- zmax)))) / κ
end

"""Palma ratio: share of the top 10% over the share of the bottom 40% (NaN when shares are undefined)."""
palma(x::AbstractVector, m::AbstractVector) = top_share(x, m, 0.10) / bottom_share(x, m, 0.40)

"""Ratio of the quantiles hi and lo (e.g. 0.9 and 0.1), interpolated; NaN unless the lower quantile is positive."""
function quantile_ratio(x::AbstractVector, m::AbstractVector, hi::Real, lo::Real)
    ql = quantile_interpolated(x, m, lo)
    ql > 0 ? quantile_interpolated(x, m, hi) / ql : NaN
end

"""
    inequality_measures(x, m) -> Vector of Pair

Every measure above, with the parameter values used in the papers' tables: Gini; top 10%, 1% and 0.1% shares;
bottom 50% and 40% shares; Palma; p90/p10, p90/p50, p50/p10; coefficient of variation; variance of logs; GE(-1),
mean log deviation, Theil, GE(2); Atkinson with ε = 0.5, 1, 2; Kolm with κ = 1.
"""
function inequality_measures(x::AbstractVector, m::AbstractVector)
    Pair{String,Float64}[
        "gini" => gini(x, m),
        "top10_share" => top_share(x, m, 0.10), "top1_share" => top_share(x, m, 0.01),
        "top01_share" => top_share(x, m, 0.001),
        "bottom50_share" => bottom_share(x, m, 0.50), "bottom40_share" => bottom_share(x, m, 0.40),
        "palma" => palma(x, m),
        "p90_p10" => quantile_ratio(x, m, 0.9, 0.1), "p90_p50" => quantile_ratio(x, m, 0.9, 0.5),
        "p50_p10" => quantile_ratio(x, m, 0.5, 0.1),
        "coefficient_of_variation" => coefficient_of_variation(x, m), "variance_of_logs" => variance_of_logs(x, m),
        "ge_minus1" => generalized_entropy(x, m, -1), "mean_log_deviation" => mean_log_deviation(x, m),
        "theil" => theil(x, m), "ge_2" => generalized_entropy(x, m, 2),
        "atkinson_0.5" => atkinson(x, m, 0.5), "atkinson_1" => atkinson(x, m, 1), "atkinson_2" => atkinson(x, m, 2),
        "kolm_1" => kolm(x, m, 1.0)]
end
