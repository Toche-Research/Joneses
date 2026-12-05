# Bond economy (Huggett 1993): households trade a risk-free bond in fixed net supply.
# Equations:  w fixed,   ∫ a g(a, z) = bond_supply  (0 = zero net supply) determines r.

"""
    BondEconomy(w, bond_supply[, growth])

Huggett (1993) exchange economy: the interest rate clears the bond market, ∫ a g = bond_supply.
The wage is fixed (relative to trend when the endowment grows at rate `growth`, default 0; bond supply
is then relative to trend too).
"""
struct BondEconomy <: AbstractClosure
    w::Float64
    bond_supply::Float64
    growth::Float64
end
BondEconomy(w, bond_supply) = BondEconomy(w, bond_supply, 0.0)
BondEconomy(; w=1.0, bond_supply=0.0, growth=0.0) = BondEconomy(w, bond_supply, Float64(growth))

"""Asset demand: the fixed net supply of bonds (households must hold it in equilibrium)."""
asset_demand(c::BondEconomy, r, L) = c.bond_supply

"""Prices when the interest rate is r."""
prices_at_interest_rate(c::BondEconomy, r, L) = Prices(r, c.w, NoBudget(), c.growth)
