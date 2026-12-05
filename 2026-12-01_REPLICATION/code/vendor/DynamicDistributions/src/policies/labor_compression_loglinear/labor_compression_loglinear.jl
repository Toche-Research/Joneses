# Permanent labor-income redistribution, log-linear (progressive): post-tax productivity
#     z̃ = λ z^(1 - τ),     λ = E z / E z^(1 - τ),
# the tax function of Heathcote, Storesletten and Violante, with λ set so that aggregate labor income is
# unchanged (the budget balances without a transfer). τ is the progressivity: τ = 0 no policy, τ = 1
# equal labor incomes; the elasticity of post-tax to pre-tax labor income is 1 - τ at every z.

"""
    LogLinearLaborCompression(; τ=0.2)

Labor income w·z is replaced by w·λ·z^(1 - τ), with λ keeping aggregate labor income unchanged.
"""
struct LogLinearLaborCompression <: AbstractBudgetPolicy
    τ::Float64
end
LogLinearLaborCompression(; τ=0.2) = LogLinearLaborCompression(τ)

function budget(p::LogLinearLaborCompression, S::StateSpace, transfer)
    π = income_probabilities(S)
    λ = sum(S.z .* π) / sum(S.z .^ (1 - p.τ) .* π)
    LaborCompressionBudget(λ .* S.z .^ (1 - p.τ))
end

describe(p::LogLinearLaborCompression) = "labor income compressed log-linearly: z̃ = λ z^(1 - $(p.τ)) (progressivity $(p.τ), aggregate labor income unchanged)"
function validate_policy!(problems, p::LogLinearLaborCompression, sim)
    check!(problems, 0 <= p.τ <= 1, "LogLinearLaborCompression.τ must be in [0, 1], got $(p.τ)")
    check!(problems, minimum(StateSpace(sim.model).z) > 0, "LogLinearLaborCompression needs z > 0 in every income state")
end
