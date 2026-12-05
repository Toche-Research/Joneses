# Damped fixed point on aggregate capital (closed economy).

"""
    RelaxationK(; K0, relax=0.99, tol=1e-5, maxit=100)

K ← relax·K + (1-relax)·K_supply(K) until |K - K_supply| < tol
(aiyagari_diffusion_equilibrium.m).
"""
struct RelaxationK <: AbstractEquilibrium
    K0::Float64
    relax::Float64
    tol::Float64
    maxit::Int
end

RelaxationK(; K0, relax=0.99, tol=1e-5, maxit=100) = RelaxationK(K0, relax, tol, maxit)

function solve_equilibrium(m::Model{<:Any,<:Any,<:Any,<:ClosedEconomy}, hjb, kfe, alg::RelaxationK; policy=NoPolicy())
    S = StateSpace(m); c = m.closure; L = labor_supply(m, S)
    K = alg.K0
    p = prices_at_capital(c, K, L)
    V = initial_value(S, m.household, p)
    hist = NamedTuple[]; local sol, g, Ks, peff; transfer = Ref(NaN); warm = new_warm()
    converged = false
    for it in 1:alg.maxit
        sol, g, Ks, peff = policy_block(policy, S, m.household, p, hjb, kfe; V0=V, transfer=transfer, warm=warm)
        V = sol.V
        push!(hist, (iter=it, r=p.r, w=p.w, K_supply=Ks, K_demand=K, excess=Ks - K, hjb_iterations=sol.iterations))
        @info @sprintf("RelaxationK %3d: K = %.10f  K_supply = %.10f  r = %.8f", it, K, Ks, p.r)
        if abs(K - Ks) < alg.tol
            converged = true; break
        end
        K = alg.relax * K + (1 - alg.relax) * Ks
        p = prices_at_capital(c, K, L)
    end
    converged || @warn "RelaxationK did not converge in $(alg.maxit) iterations"
    SteadyState(S, peff, Ks, K, L, sol.V, sol.c, sol.s, g, sol.A,
                sol.iterations, sol.distance, converged && sol.converged, hist, household_extras(warm))
end
