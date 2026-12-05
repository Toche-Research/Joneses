# Closed economy with production (Aiyagari): the interest rate clears the capital market.
# Equations:  r = F_K(K, L) - δ,   w = F_L(K, L),   K_supply(r) = K_demand(r) = F_K⁻¹(r + δ).

"""
    ClosedEconomy(technology, labor[, growth])

General equilibrium with production: asset supply = capital demand. `growth` = trend growth rate g of
labor-augmenting productivity (default 0); with g ≠ 0 the economy is solved relative to trend (capital
per effective worker, detrended wealth and consumption) and r stays the marginal product of capital net
of depreciation (article, Section 5).
`labor` = effective labor supply L: a number, or `:stationary_mean` to use the mean of z
under the stationary distribution of the income process.
(Moll's aiyagari_diffusion code sets L = 1; the Poisson code uses the mean of z.)
"""
struct ClosedEconomy{T<:AbstractTechnology} <: AbstractClosure
    technology::T
    labor::Union{Float64,Symbol}
    growth::Float64
end
ClosedEconomy(technology, labor) = ClosedEconomy(technology, labor, 0.0)
ClosedEconomy(; technology=CobbDouglas(), labor=:stationary_mean, growth=0.0) = ClosedEconomy(technology, labor, Float64(growth))

labor_supply(c::ClosedEconomy, S::StateSpace) = c.labor isa Symbol ? _mean_z(S) : Float64(c.labor)

"""Asset demand at interest rate r: the firm's capital demand."""
asset_demand(c::ClosedEconomy, r, L) = capital_demand(c.technology, r, L)

"""Prices when the interest rate is r (wage from the firm's capital demand at r)."""
prices_at_interest_rate(c::ClosedEconomy, r, L) =
    Prices(r, wage(c.technology, capital_demand(c.technology, r, L), L), NoBudget(), c.growth)

"""Prices when aggregate capital is K."""
prices_at_capital(c::ClosedEconomy, K, L) =
    Prices(interest_rate(c.technology, K, L), wage(c.technology, K, L), NoBudget(), c.growth)
