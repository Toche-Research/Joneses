# One-time wealth levy ("revolution"): at t = 0, unannounced, every household pays a fraction τ of its
# wealth above a threshold a₀, and the proceeds are returned as an equal lump sum R to every household:
#     a ↦ a - τ max(a - a₀, 0) + R,       R = τ ∫ max(a - a₀, 0) dG.
# Aggregate wealth is unchanged. With a₀ = 0 and no debt it is the mean-preserving compression
# a ↦ (1 - τ)a + τā; τ = 1 with a₀ at the 90th percentile takes all wealth above a₀ and shares it
# equally (wealth after the levy is at most a₀ + R).
# The threshold is given as a quantile of the pre-policy wealth distribution (0 = levy on all positive
# wealth). Debt is not levied.

"""
    OneTimeWealthLevy(; τ=0.5, threshold_quantile=0.0)

Levy τ on wealth above the `threshold_quantile` quantile of the pre-policy wealth distribution (and
above 0), proceeds returned as an equal lump sum.
"""
struct OneTimeWealthLevy <: AbstractOneTimePolicy
    τ::Float64
    threshold_quantile::Float64
end
OneTimeWealthLevy(; τ=0.5, threshold_quantile=0.0) = OneTimeWealthLevy(τ, threshold_quantile)

"""Threshold a₀ of a levy for the distribution m."""
function levy_threshold(p::OneTimeWealthLevy, S::StateSpace, m::AbstractVector)
    p.threshold_quantile == 0 && return 0.0
    max(0.0, quantile_interpolated(vec(repeat(S.a, 1, S.nz)), m, p.threshold_quantile))
end

function wealth_map(p::OneTimeWealthLevy, S::StateSpace, m::AbstractVector)
    a0 = levy_threshold(p, S, m)
    av = vec(repeat(S.a, 1, S.nz))
    R = p.τ * sum(max.(av .- a0, 0.0) .* m) / sum(m)
    return (a, j) -> a - p.τ * max(a - a0, 0.0) + R
end

describe(p::OneTimeWealthLevy) = "one-time levy $(p.τ) on wealth above the $(p.threshold_quantile) quantile, equal lump-sum rebate"
function validate_policy!(problems, p::OneTimeWealthLevy, sim)
    check!(problems, 0 <= p.τ <= 1, "OneTimeWealthLevy.τ must be in [0, 1], got $(p.τ)")
    check!(problems, 0 <= p.threshold_quantile < 1, "OneTimeWealthLevy.threshold_quantile must be in [0, 1), got $(p.threshold_quantile)")
end
