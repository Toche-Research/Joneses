# Consumption CDF on a fixed grid, computed from the (consumption, mass) pairs of a solved model.

"""
    ConsumptionCDF(x, F)

CDF of consumption stored at the nodes x₁ < … < xₙ and interpolated linearly in between (so it is a
CDF: non-decreasing, F = 0 below x₁ in the limit, 1 above xₙ). Its density is piecewise constant:
fₖ = (Fₖ₊₁ - Fₖ)/(xₖ₊₁ - xₖ) on cell k.
"""
struct ConsumptionCDF
    x::Vector{Float64}
    F::Vector{Float64}
end

"""Logistic kernel with scale h: a smooth step from 0 to 1 centred at 0 (standard deviation πh/√3)."""
logistic_step(t, h) = h == 0 ? (t >= 0 ? 1.0 : 0.0) : 1 / (1 + exp(-t / h))

"""
    consumption_cdf(c, m, x; h) -> ConsumptionCDF

Smoothed CDF F_h(x) = Σ m·Λ((x - c)/h) of consumption values `c` with masses `m` (vectors), evaluated
at the nodes `x`, with a logistic kernel of scale h (h = 0: the exact, right-continuous CDF). The values
are rescaled so that F(x₁) = 0 and F(xₙ) = 1 on the grid, which must cover the support.
"""
function consumption_cdf(c::AbstractVector, m::AbstractVector, x::AbstractVector; h::Real)
    F = [sum(m[i] * logistic_step(xk - c[i], h) for i in eachindex(c)) for xk in x]
    F .= (F .- F[1]) ./ (F[end] - F[1])
    for k in 2:length(F); F[k] = max(F[k], F[k-1]); end        # rounding: keep it monotone
    ConsumptionCDF(collect(Float64, x), F)
end

"""F at consumption level c (linear interpolation, constant outside the grid)."""
function (Fc::ConsumptionCDF)(c::Real)
    x = Fc.x
    c <= x[1] && return Fc.F[1]
    c >= x[end] && return Fc.F[end]
    k = searchsortedlast(x, c)
    θ = (c - x[k]) / (x[k+1] - x[k])
    (1 - θ) * Fc.F[k] + θ * Fc.F[k+1]
end

"""Density on each cell (length n - 1)."""
cell_density(Fc::ConsumptionCDF) = diff(Fc.F) ./ diff(Fc.x)

"""Kolmogorov distance between two CDFs on the same grid."""
kolmogorov_distance(A::ConsumptionCDF, B::ConsumptionCDF) = maximum(abs, A.F .- B.F)

"""Weighted median of c with masses m."""
weighted_median(c, m) = weighted_quantile(collect(c), collect(m), 0.5)
