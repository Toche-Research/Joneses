# Equations of each economy type (closure): how prices are determined and which market clears.
# Interface used by the equilibrium solvers: prices(c) [open], asset_demand(c, r, L) and
# prices_at_interest_rate(c, r, L) [market-clearing closures], prices_at_capital(c, K, L) [closed].
# Add an economy type: create equations_<name>.jl and add one include line here.

include("equations_open_economy.jl")
include("equations_closed_economy.jl")
include("equations_bond_economy.jl")

"""True when the economy has an aggregate production function F(K, L); aggregate wealth is then
called capital (figure names and labels follow this)."""
has_production(::AbstractClosure) = false
has_production(::ClosedEconomy) = true
