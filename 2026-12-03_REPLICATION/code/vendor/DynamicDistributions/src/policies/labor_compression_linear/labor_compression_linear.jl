# Permanent labor-income redistribution, linear: a proportional tax τ on labor income whose revenue is
# returned as an equal lump sum to every household. With the income process at its stationary
# distribution this compresses post-tax productivity toward its mean,
#     z̃ = z̄ + (1 - τ)(z - z̄),      z̄ = E z,
# and leaves aggregate labor income unchanged. In the two-state model it is a transfer from the high to
# the low income state; with a continuum of states it compresses the whole distribution of labor income
# (for an OU process in levels it is the same as scaling its volatility by 1 - τ).

"""
    LinearLaborCompression(; τ=0.2)

Labor income w·z is replaced by w·(z̄ + (1 - τ)(z - z̄)): a flat labor-income tax τ with an equal lump-sum
rebate. τ = 0: no policy; τ = 1: equal labor incomes.
"""
struct LinearLaborCompression <: AbstractBudgetPolicy
    τ::Float64
end
LinearLaborCompression(; τ=0.2) = LinearLaborCompression(τ)

"""Budget of a labor-income compression: post-tax productivity of each income state."""
struct LaborCompressionBudget <: AbstractBudget
    z_post::Vector{Float64}
end

function budget(p::LinearLaborCompression, S::StateSpace, transfer)
    zbar = sum(S.z .* income_probabilities(S))
    LaborCompressionBudget(zbar .+ (1 - p.τ) .* (S.z .- zbar))
end
disposable_income(b::LaborCompressionBudget, S::StateSpace, p::Prices) = p.w .* b.z_post' .+ p.r .* S.a

describe(p::LinearLaborCompression) = "labor income compressed linearly toward its mean: z̃ = z̄ + (1 - $(p.τ))(z - z̄) (labor tax $(p.τ), equal lump-sum rebate)"
validate_policy!(problems, p::LinearLaborCompression, sim) =
    check!(problems, 0 <= p.τ <= 1, "LinearLaborCompression.τ must be in [0, 1], got $(p.τ)")
