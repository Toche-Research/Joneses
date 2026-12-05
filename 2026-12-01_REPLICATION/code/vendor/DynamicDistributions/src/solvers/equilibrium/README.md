# src/solvers/equilibrium/

The stationary equilibrium. `equilibrium_common.jl` holds the `SteadyState` type and the household
block, which solves the HJB and then the KFE at given prices; each variant adds
`solve_equilibrium` methods for the closures it supports.

`equilibrium_partial.jl` is `PartialEquilibrium`, for an open economy, where prices are exogenous and
the household block is solved once. `equilibrium_bisection_r.jl` is `BisectionR`, bisection on the
interest rate until excess asset supply is within tolerance, used for the closed economy's capital
market and the bond economy's bond market. `equilibrium_relaxation_k.jl` is `RelaxationK`, a damped
fixed point on aggregate capital in the closed economy. The two closed-economy algorithms must give
the same answer, which the test suite checks.
