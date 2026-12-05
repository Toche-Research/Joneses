# Bisection on the interest rate (closed economy: capital market; bond economy: bond market).

"""
    BisectionR(; rmin, rmax, r0, tol=1e-5, maxit=40)

Excess supply S(r) = K_supply(r) - K_demand(r). If S > tol: rmax = r, r = (r+rmin)/2;
if S < -tol: rmin = r, r = (r+rmax)/2 (exactly as in aiyagari_poisson_steadystate.m).
"""
struct BisectionR <: AbstractEquilibrium
    rmin::Float64
    rmax::Float64
    r0::Float64
    tol::Float64
    maxit::Int
end

BisectionR(; rmin, rmax, r0=0.5 * (rmin + rmax), tol=1e-5, maxit=40) = BisectionR(rmin, rmax, r0, tol, maxit)

"""
    solve_equilibrium(m, hjb, kfe, alg::BisectionR)

Works for every closure that defines its equations `asset_demand(closure, r, L)` and
`prices_at_interest_rate(closure, r, L)` (equations/): ClosedEconomy (capital market),
BondEconomy (bond market). A new market-clearing closure needs no change here.
"""
function solve_equilibrium(m::Model, hjb, kfe, alg::BisectionR; policy=NoPolicy())
    S = StateSpace(m); c = m.closure; L = labor_supply(m, S)
    rmin, rmax, r = alg.rmin, alg.rmax, alg.r0
    hist = NamedTuple[]
    V = nothing; local sol, g, K, KD, p; transfer = Ref(NaN); warm = new_warm()
    converged = false
    for it in 1:alg.maxit
        KD = asset_demand(c, r, L)
        p = prices_at_interest_rate(c, r, L)
        sol, g, K, p = policy_block(policy, S, m.household, p, hjb, kfe; V0=V, transfer=transfer, warm=warm)
        V = sol.V
        excess = K - KD
        push!(hist, (iter=it, r=r, w=p.w, K_supply=K, K_demand=KD, excess=excess, hjb_iterations=sol.iterations))
        @info @sprintf("BisectionR %2d: r = %.12f  asset supply = %.8f  asset demand = %.8f  excess = %+.3e", it, r, K, KD, excess)
        if excess > alg.tol
            rmax = r; r = 0.5 * (r + rmin)
        elseif excess < -alg.tol
            rmin = r; r = 0.5 * (r + rmax)
        else
            converged = true; break
        end
        if rmax - rmin < 1e-13 * max(1.0, abs(r))
            if abs(r - alg.rmax) < 1e-10 * max(1.0, abs(r))
                @warn "BisectionR: no equilibrium in [rmin, rmax]: asset supply is still below asset demand at rmax = $(alg.rmax). The equilibrium interest rate is above rmax; raise equilibrium.rmax (it must stay below ρ)."
            elseif abs(r - alg.rmin) < 1e-10 * max(1.0, abs(r))
                @warn "BisectionR: no equilibrium in [rmin, rmax]: asset supply still exceeds asset demand at rmin = $(alg.rmin). Lower equilibrium.rmin."
            else
                @warn "BisectionR: the interest-rate bracket has collapsed at r = $r with excess $excess > tol = $(alg.tol); the HJB/KFE tolerances cannot resolve this equilibrium tolerance (loosen equilibrium.tol or tighten hjb.tol)"
            end
            break
        end
    end
    converged || @warn "BisectionR did not converge in $(alg.maxit) iterations"
    SteadyState(S, p, K, KD, L, sol.V, sol.c, sol.s, g, sol.A,
                sol.iterations, sol.distance, converged && sol.converged, hist, household_extras(warm))
end
