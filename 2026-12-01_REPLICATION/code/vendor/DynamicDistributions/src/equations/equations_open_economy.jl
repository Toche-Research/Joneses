# Open economy (partial equilibrium): prices are exogenous.
# Equations: r and w given; no market-clearing condition.

"""
    OpenEconomy(r, w[, growth])

Small open economy / partial equilibrium: households take r and w as given (w relative to trend when
the economy grows at rate `growth`, default 0).
"""
struct OpenEconomy <: AbstractClosure
    r::Float64
    w::Float64
    growth::Float64
end
OpenEconomy(r, w) = OpenEconomy(r, w, 0.0)
OpenEconomy(; r=0.03, w=1.0, growth=0.0) = OpenEconomy(r, w, Float64(growth))

"""Prices of an open economy."""
prices(c::OpenEconomy) = Prices(c.r, c.w, NoBudget(), c.growth)
