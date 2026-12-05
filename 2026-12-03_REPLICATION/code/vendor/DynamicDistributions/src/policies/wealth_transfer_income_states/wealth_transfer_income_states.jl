# One-time transfer of wealth between income states: at t = 0, unannounced, households in the donor
# states (by default the income states above the median of z) give a fraction φ of their positive
# wealth; the proceeds are shared equally among households in the recipient states (the others).
# Aggregate wealth is unchanged. In the two-state model: from the high to the low income state.

"""
    OneTimeIncomeStateTransfer(; φ=0.5)

Households in income states with z above its median give a fraction φ of their positive wealth, shared
equally among households in the other states.
"""
struct OneTimeIncomeStateTransfer <: AbstractOneTimePolicy
    φ::Float64
end
OneTimeIncomeStateTransfer(; φ=0.5) = OneTimeIncomeStateTransfer(φ)

"""Donor states: income states with z above the (stationary) median of z."""
function donor_states(S::StateSpace)
    π = income_probabilities(S); zmed = quantile_interpolated(S.z, π, 0.5)
    d = S.z .> zmed
    any(d) && !all(d) || error("OneTimeIncomeStateTransfer: cannot split the income states at the median")
    return d
end

function wealth_map(p::OneTimeIncomeStateTransfer, S::StateSpace, m::AbstractVector)
    d = donor_states(S); M = reshape(m, S.na, S.nz)
    paid = p.φ * sum(max.(S.a, 0.0) .* M[:, d])
    mass_r = sum(M[:, .!d])
    R = paid / mass_r
    return (a, j) -> d[j] ? a - p.φ * max(a, 0.0) : a + R
end

describe(p::OneTimeIncomeStateTransfer) = "one-time transfer of a fraction $(p.φ) of positive wealth from high to low income states"
validate_policy!(problems, p::OneTimeIncomeStateTransfer, sim) =
    check!(problems, 0 <= p.φ <= 1, "OneTimeIncomeStateTransfer.φ must be in [0, 1], got $(p.φ)")
