# Model = household + income process + asset grid + economy closure (see equations/ for closures).

"""
    Household(utility, ρ[, mortality])

`ρ` = discount rate. The borrowing limit is the lower bound of the asset grid (`amin`). `mortality`
(mortality.jl): `NoMortality()` (infinitely lived households) or `PerpetualYouth(hazard, annuity,
a_newborn)`, a constant death hazard with replacement by newborns.
"""
struct Household{U<:AbstractUtility,M<:AbstractMortality}
    utility::U
    ρ::Float64
    mortality::M
end
Household(utility::AbstractUtility, ρ::Real) = Household(utility, Float64(ρ), NoMortality())
Household(; utility=CRRA(2.0), ρ=0.05, mortality=NoMortality()) = Household(utility, Float64(ρ), mortality)

struct Model{H<:Household,P<:AbstractIncomeProcess,G<:AbstractAssetGrid,C<:AbstractClosure}
    household::H
    process::P
    grid::G
    closure::C
end
Model(; household, process, grid, closure) = Model(household, process, grid, closure)

StateSpace(m::Model) = StateSpace(m.grid, discretize(m.process))

"""No redistribution policy: the budget is y = w z + r a."""
struct NoPolicy <: AbstractPolicy end
"""
    return_wedge(policy) -> Float64

How much a policy lowers the return on wealth of the wealthiest households (a wealth tax τ: r - τ).
The bound r < ρ that guarantees a stationary distribution applies to that net return.
"""
return_wedge(::AbstractPolicy) = 0.0

"""The budget of an economy without taxes or transfers."""
struct NoBudget <: AbstractBudget end

"""
    Prices(r, w[, budget[, g]])

Prices (r, w), the household budget they apply to, and the trend growth rate g of the economy.
`budget` is `NoBudget()` unless a redistribution policy is in force (policies/): disposable income is
then `income(S, p)` as defined by that policy. With growth (g ≠ 0) every household quantity is relative
to trend (â = a/A, ĉ = c/A, ŵ = w/A): wealth drifts at `drift_income(S, p) - c = income - g·a`, and the
HJB equation discounts at `discount_rate(H, p) = ρ + (γ - 1)g` (CRRA; article, Section 5).
"""
struct Prices
    r::Float64
    w::Float64
    budget::AbstractBudget
    g::Float64
end
Prices(r::Real, w::Real) = Prices(Float64(r), Float64(w), NoBudget(), 0.0)
Prices(r::Real, w::Real, b::AbstractBudget) = Prices(Float64(r), Float64(w), b, 0.0)
"""The same prices with another household budget."""
with_budget(p::Prices, b::AbstractBudget) = Prices(p.r, p.w, b, p.g)
"""The same prices with trend growth g."""
with_growth(p::Prices, g::Real) = Prices(p.r, p.w, p.budget, Float64(g))

"""Effective labor supply L (mean of z under its stationary distribution unless fixed by the closure)."""
labor_supply(m::Model, S::StateSpace) = labor_supply(m.closure, S)
labor_supply(::AbstractClosure, S::StateSpace) = _mean_z(S)
_mean_z(S::StateSpace) = mean_productivity(DiscretizedProcess(S.z, S.Λ, S.ωz))
