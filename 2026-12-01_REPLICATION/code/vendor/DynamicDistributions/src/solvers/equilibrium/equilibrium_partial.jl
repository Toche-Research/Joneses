# Partial equilibrium (open economy): prices given.

"""Open economy: solve HJB and KFE once at the exogenous prices."""
struct PartialEquilibrium <: AbstractEquilibrium end

function solve_equilibrium(m::Model{<:Any,<:Any,<:Any,<:OpenEconomy}, hjb, kfe, ::PartialEquilibrium; policy=NoPolicy())
    S = StateSpace(m)
    p = prices(m.closure)
    warm = new_warm()
    sol, g, K, p = policy_block(policy, S, m.household, p, hjb, kfe; warm=warm)
    hist = [(iter=1, r=p.r, w=p.w, K_supply=K, K_demand=NaN, hjb_iterations=sol.iterations)]
    SteadyState(S, p, K, NaN, labor_supply(m, S), sol.V, sol.c, sol.s, g, sol.A,
                sol.iterations, sol.distance, sol.converged, hist, household_extras(warm))
end
