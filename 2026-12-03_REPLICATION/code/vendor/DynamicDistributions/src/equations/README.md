# src/equations/

The equations of each economy type, that is, the closure: how prices are determined and which market
clears. `equations.jl` is the master file and also defines `has_production`, which decides whether
aggregate wealth is called capital in figures and labels. `equations_open_economy.jl`,
`equations_closed_economy.jl` and `equations_bond_economy.jl` define the three closures.

The interface used by the equilibrium solvers is `prices` for an open economy, `asset_demand` and
`prices_at_interest_rate` for market-clearing closures, and `prices_at_capital` for the closed
economy.
