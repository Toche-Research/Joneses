# Interface of redistribution policies. Every scheme lives in its own directory of src/policies/ and
# implements the methods below for its type; nothing outside src/policies/ needs to change to add one.
#
# One-time policies (AbstractOneTimePolicy) act once, at t = 0, on the distribution:
#   wealth_map(policy, S, m) -> f      f(a, j) is the post-policy wealth of a household with wealth a in
#                                      income state j; it may depend on the whole distribution m (e.g.
#                                      the rebate of a levy), but is then applied to every household,
#                                      so applying it is linear in the masses (used to follow groups).
# Budget policies (AbstractBudgetPolicy) change the household budget while they are in force:
#   budget(policy, S, transfer) -> AbstractBudget      the policy on state space S with lump-sum transfer
#   disposable_income(b::Budget, S, p) -> na×nz matrix  income net of taxes and transfers (drift = y - c)
#   raises_revenue(policy) -> Bool                      true if a lump-sum transfer must balance a revenue
#   revenue(b::Budget, S, p, m) -> Float64              revenue per household under masses m
#   transfer(b::Budget) -> Float64                      the lump-sum transfer in b
# Every policy:
#   describe(policy) -> String;  validate_policy!(problems, policy, sim)

"""Masses of the states of a steady state (vector of length na·nz, summing to one)."""
steady_state_mass(ss) = vec(ss.g) .* state_weights(ss.state)

"""Stationary probabilities of the income states (summing to one)."""
function income_probabilities(S::StateSpace)
    π = stationary_distribution(DiscretizedProcess(S.z, S.Λ, S.ωz)) .* S.ωz
    return π ./ sum(π)
end

describe(::NoPolicy) = "no policy"
validate_policy!(problems, ::NoPolicy, sim) = nothing
raises_revenue(::AbstractBudgetPolicy) = false
revenue(::AbstractBudget, S, p, m) = 0.0
transfer(::AbstractBudget) = 0.0
transfer(::NoBudget) = 0.0
revenue(::NoBudget, S, p, m) = 0.0

# ------------------------------------------------------------------------------- one-time policies
"""
    apply_once(policy, S, m) -> m′

Masses after a one-time policy: each state's mass moves to its post-policy wealth, split linearly
between the two neighbouring grid points (exact for mass, and for the mean inside the grid).
"""
apply_once(::NoPolicy, S::StateSpace, m::AbstractVector) = copy(m)
apply_once(p::AbstractOneTimePolicy, S::StateSpace, m::AbstractVector) = remap_states(S, m, wealth_map(p, S, m))
wealth_map(::NoPolicy, S, m) = (a, j) -> a

"""Move the mass of state (i, j) to wealth f(a_i, j), splitting it between neighbouring grid points."""
function remap_states(S::StateSpace, m::AbstractVector, f)
    m2 = zeros(length(m)); a = S.a; out = 0.0
    for j in 1:S.nz, i in 1:S.na
        k = i + (j - 1) * S.na
        m[k] == 0 && continue
        x0 = f(a[i], j)
        x = clamp(x0, a[1], a[end]); out = max(out, x0 - a[end], a[1] - x0)
        h = clamp(searchsortedlast(a, x), 1, S.na - 1)
        θ = (x - a[h]) / (a[h+1] - a[h])
        m2[h+(j-1)*S.na] += (1 - θ) * m[k]
        m2[h+1+(j-1)*S.na] += θ * m[k]
    end
    out > 1e-10 && @warn "one-time policy moves wealth outside the grid by up to $out; it was clamped to the grid (raise a_max or check the policy)"
    return m2
end

# ------------------------------------------------------------------------------- budget policies
"""
    policy_block(policy::AbstractBudgetPolicy, S, H, p, hjb, kfe; V0, transfer)

Household block with the policy's budget. When the policy raises revenue, the lump-sum transfer T
is the fixed point T = revenue(T) (the government budget balances in the steady state), iterated
from the warm start `transfer[]` until |revenue - T| ≤ 1e-11·|revenue|.
"""
function policy_block(pol::AbstractBudgetPolicy, S, H, p, hjb, kfe; V0=nothing, transfer=Ref(NaN), warm=nothing, maxit=200)
    if !raises_revenue(pol)
        pb = with_budget(p, budget(pol, S, 0.0))
        sol, g, K = household_block(S, H, pb, hjb, kfe; V0=V0, warm=warm)
        return sol, g, K, pb
    end
    T = isnan(transfer[]) ? 0.0 : transfer[]; V = V0; w8 = state_weights(S)
    local sol, g, K, pb
    for it in 1:maxit
        pb = with_budget(p, budget(pol, S, T))
        sol, g, K = household_block(S, H, pb, hjb, kfe; V0=V, warm=warm); V = sol.V
        R = revenue(pb.budget, S, pb, vec(g) .* w8)
        if abs(R - T) <= 1e-11 * abs(R)
            transfer[] = T
            return sol, g, K, pb
        end
        T = R
    end
    @warn "policy_block: the lump-sum transfer did not converge in $maxit iterations (last T = $T)"
    transfer[] = T
    return sol, g, K, pb
end
