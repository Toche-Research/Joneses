# Permanent wealth tax: a tax τ on wealth above an exemption a₀ ≥ 0, paid continuously, with the
# revenue returned as an equal lump sum T to every household (the government budget balances at every
# date):
#     y(a, z) = w z + r a - τ max(a - a₀, 0) + T,       T = τ ∫ max(a - a₀, 0) dG.
# a₀ = 0 is a flat tax on positive wealth (debt is not taxed, so in a bond economy borrowers are not
# subsidized); a₀ > 0 exempts small fortunes. Above a₀ the return on wealth is r - τ.

"""
    PermanentWealthTax(; τ=0.01, exemption=0.0)

Tax τ (per year) on individual wealth above `exemption` (a₀, in units of wealth), revenue returned as
an equal lump-sum transfer.
"""
struct PermanentWealthTax <: AbstractBudgetPolicy
    τ::Float64
    exemption::Float64
end
PermanentWealthTax(; τ=0.01, exemption=0.0) = PermanentWealthTax(τ, exemption)

struct WealthTaxBudget <: AbstractBudget
    τ::Float64
    exemption::Float64
    transfer::Float64
end

budget(p::PermanentWealthTax, S::StateSpace, transfer) = WealthTaxBudget(p.τ, p.exemption, transfer)
return_wedge(p::PermanentWealthTax) = p.τ
raises_revenue(::PermanentWealthTax) = true
transfer(b::WealthTaxBudget) = b.transfer
wealth_tax(b::WealthTaxBudget, a) = b.τ * max(a - b.exemption, 0.0)
disposable_income(b::WealthTaxBudget, S::StateSpace, p::Prices) =
    p.w .* S.z' .+ p.r .* S.a .- wealth_tax.(Ref(b), S.a) .+ b.transfer
revenue(b::WealthTaxBudget, S::StateSpace, p::Prices, m::AbstractVector) =
    sum(vec(repeat(wealth_tax.(Ref(b), S.a), 1, S.nz)) .* m)

describe(p::PermanentWealthTax) = "permanent wealth tax $(p.τ) per year on wealth above $(p.exemption), equal lump-sum rebate"
function validate_policy!(problems, p::PermanentWealthTax, sim)
    check!(problems, 0 <= p.τ < 1, "PermanentWealthTax.τ must be in [0, 1) (per year), got $(p.τ)")
    check!(problems, p.exemption >= 0, "PermanentWealthTax.exemption must be ≥ 0 (debt is not taxed), got $(p.exemption)")
end
