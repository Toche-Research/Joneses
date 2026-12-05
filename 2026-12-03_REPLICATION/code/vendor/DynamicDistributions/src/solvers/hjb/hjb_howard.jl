# Howard policy iteration (policy iteration with exact policy evaluation).

"""
    HowardHJB(; maxit=100, tol=1e-6, strict=true, warmup=0, Δ=1000.0)

Policy iteration: at each step the consumption policy is the upwind choice at the current V (policy
improvement), and V is then the value of following that policy forever (policy evaluation), the exact
solution of ρ̂V = u(c) + A(c)V. This is the implicit scheme with an infinite time step, so each step is
one Newton step on the discretized HJB equation (the Hamiltonian is piecewise linear in V_a), and
convergence is typically reached in fewer iterations than with a finite Δ; the price is robustness:
far from the solution the exact evaluation can overshoot (Achdou et al. 2022, numerical appendix),
so `warmup` iterations of the implicit scheme with step `Δ` can be taken first. Converged when
max|Vⁿ⁺¹ - Vⁿ| < tol, which the policy evaluation makes a check of the HJB equation itself.
"""
struct HowardHJB <: AbstractHJBSolver
    maxit::Int
    tol::Float64
    strict::Bool
    warmup::Int
    Δ::Float64
end

HowardHJB(; maxit=100, tol=1e-6, strict=true, warmup=0, Δ=1000.0) = HowardHJB(maxit, Float64(tol), strict, warmup, Float64(Δ))

function solve_hjb(S::StateSpace, H::Household, p::Prices, alg::HowardHJB; V0=nothing)
    V = V0 === nothing ? initial_value(S, H, p) : copy(V0)
    Az = income_generator(S)
    N = S.na * S.nz
    Id = sparse(1.0I, N, N)
    ρ̂ = discount_rate(H, p)
    local up, A
    dist = Inf; n = 0
    for outer n in 1:alg.maxit
        up = upwind(V, S, H.utility, p; y=drift_income(S, H, p))
        A = generator(S, up; Az=Az)
        Vnew = if n <= alg.warmup
            reshape(((1 / alg.Δ + ρ̂) * Id - A) \ (vec(up.u) .+ vec(V) ./ alg.Δ), S.na, S.nz)
        else
            reshape((ρ̂ * Id - A) \ vec(up.u), S.na, S.nz)      # value of the current policy
        end
        all(isfinite, Vnew) || error("HJB: non-finite value function at iteration $n")
        dist = maximum(abs, Vnew .- V)
        V = Vnew
        dist < alg.tol && break
    end
    converged = dist < alg.tol
    report_hjb(alg, n, dist, converged)
    HJBSolution(V, up.c, up.s, A, n, dist, converged)
end
