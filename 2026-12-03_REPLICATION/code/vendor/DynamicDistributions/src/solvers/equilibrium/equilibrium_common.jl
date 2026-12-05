# Stationary equilibrium: common types (SteadyState) and the household block (HJB + KFE).
# Variants: equilibrium_partial.jl, equilibrium_bisection_r.jl, equilibrium_relaxation_k.jl.
# Each variant adds methods solve_equilibrium(model, hjb, kfe, alg) for the closures it supports.


struct SteadyState
    state::StateSpace
    prices::Prices
    K::Float64               # aggregate asset supply ∫ a g
    K_demand::Float64        # capital demand at r (NaN in an open economy)
    L::Float64               # effective labor supply
    V::Matrix{Float64}
    c::Matrix{Float64}
    s::Matrix{Float64}
    g::Matrix{Float64}       # density: Σ g ωa ωz = 1
    A::SparseMatrixCSC{Float64,Int}
    hjb_iterations::Int
    hjb_distance::Float64
    converged::Bool
    history::Vector{NamedTuple}   # one entry per outer (equilibrium) iteration
    extras::Dict{String,Any}      # objects of the household block beyond V, c, g (e.g. the consumption CDF of the rank model)
end
SteadyState(S, p, K, KD, L, V, c, s, g, A, it, dist, conv, hist) =
    SteadyState(S, p, K, KD, L, V, c, s, g, A, it, dist, conv, hist, Dict{String,Any}())

# The generator returned with the solution is the population generator (mortality.jl): the household
# generator of the HJB solution plus death and rebirth, the one the Kolmogorov-forward equation uses
# (identical to the household generator without mortality).
function household_block(S, H, p, hjb, kfe; V0=nothing, warm=nothing)
    sol = solve_hjb(S, H, p, hjb; V0=V0)
    A = population_generator(S, sol.A, H.mortality)
    g = solve_kfe(S, A, kfe)
    A === sol.A || (sol = HJBSolution(sol.V, sol.c, sol.s, A, sol.iterations, sol.distance, sol.converged))
    return sol, g, asset_supply(S, g)
end

"""
    policy_block(policy, S, H, p, hjb, kfe; V0, transfer) -> (sol, g, K, p_with_budget)

The household block under a redistribution policy: `p` without a budget is completed by the policy's
budget (with the lump-sum transfer that balances its budget, found by a fixed point when the policy
raises revenue; `transfer[]` is the warm start and is updated). Without a policy it is `household_block`.
Methods for policies are in policies/policy_interface.jl.
"""
function policy_block(::NoPolicy, S, H, p, hjb, kfe; V0=nothing, transfer=Ref(0.0), warm=nothing)
    sol, g, K = household_block(S, H, p, hjb, kfe; V0=V0, warm=warm)
    return sol, g, K, p
end

"""
Warm-start store of the household block across equilibrium iterations (`warm[]`): `nothing`, or what
a household block with an inner fixed point keeps (the rank model: its consumption CDF). Its content is
returned in `SteadyState.extras` by `household_extras`.
"""
new_warm() = Ref{Any}(nothing)
household_extras(warm) = warm === nothing || warm[] === nothing ? Dict{String,Any}() : Dict{String,Any}("F" => warm[])
