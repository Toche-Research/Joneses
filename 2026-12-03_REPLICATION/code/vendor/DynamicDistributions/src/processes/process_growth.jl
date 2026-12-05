# Income processes indexed by the growth rate g (article, Section 5): growth reallocates workers, so the
# dispersion of labor income, or the rate at which workers switch income states, rises with g. The
# link is postulated (reduced form); its parameters θ are model assumptions, not estimates.

"""
    GrowthDispersion(; θ_spread=0.0, θ_churn=0.0, g0=0.0)

How a Markov income process changes with trend growth g, relative to the process at g0:
- spread: every state moves away from the stationary mean z̄ by the factor s(g) = 1 + θ_spread·(g - g0),
  z_j(g) = z̄ + s(g)(z_j - z̄), a mean-preserving spread (the stationary distribution is unchanged);
- churn: every switching rate is multiplied by 1 + θ_churn·(g - g0), which leaves the stationary
  distribution, hence the mean, unchanged and makes income states less persistent.
"""
Base.@kwdef struct GrowthDispersion
    θ_spread::Float64 = 0.0
    θ_churn::Float64 = 0.0
    g0::Float64 = 0.0
end

"""Spread factor s(g) and churn factor of a `GrowthDispersion` at growth rate g."""
spread_factor(d::GrowthDispersion, g) = 1 + d.θ_spread * (g - d.g0)
churn_factor(d::GrowthDispersion, g) = 1 + d.θ_churn * (g - d.g0)

"""
    process_at_growth(P::MarkovChain, d::GrowthDispersion, g) -> MarkovChain

The income process at growth rate g (P is the process at d.g0). Errors if a productivity or a rate
would become non-positive.
"""
function process_at_growth(P::MarkovChain, d::GrowthDispersion, g::Real)
    s, k = spread_factor(d, g), churn_factor(d, g)
    s > 0 || throw(DomainError(s, "GrowthDispersion: spread factor s(g) = 1 + θ_spread(g - g0) must be > 0 at g = $g"))
    k > 0 || throw(DomainError(k, "GrowthDispersion: churn factor 1 + θ_churn(g - g0) must be > 0 at g = $g"))
    D = discretize(P); π = stationary_distribution(D) .* D.ωz; z̄ = sum(P.z .* π)
    z = z̄ .+ s .* (P.z .- z̄)
    all(z .> 0) || throw(DomainError(minimum(z), "GrowthDispersion: productivity z must stay > 0 at g = $g (spread factor $s)"))
    return MarkovChain(z, k .* P.Λ)
end
