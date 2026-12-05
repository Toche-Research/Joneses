# Implicit upwind HJB scheme (Moll).

"""
    ImplicitHJB(; Δ=1000, maxit=100, tol=1e-6, strict=true)

Implicit upwind scheme: (1/Δ + ρ)Vⁿ⁺¹ - A(Vⁿ)Vⁿ⁺¹ = u(Vⁿ) + Vⁿ/Δ.
Converged when max|Vⁿ⁺¹ - Vⁿ| < tol. `strict`: error (not just warn) if not converged.
"""
struct ImplicitHJB <: AbstractHJBSolver
    Δ::Float64
    maxit::Int
    tol::Float64
    strict::Bool
end

ImplicitHJB(; Δ=1000.0, maxit=100, tol=1e-6, strict=true) = ImplicitHJB(Δ, maxit, tol, strict)

function solve_hjb(S::StateSpace, H::Household, p::Prices, alg::ImplicitHJB; V0=nothing)
    V = V0 === nothing ? initial_value(S, H, p) : copy(V0)
    Az = income_generator(S)
    N = S.na * S.nz
    Id = sparse(1.0I, N, N)
    local up, A
    dist = Inf; n = 0
    for outer n in 1:alg.maxit
        up = upwind(V, S, H.utility, p; y=drift_income(S, H, p))
        A = generator(S, up; Az=Az)
        B = (1 / alg.Δ + discount_rate(H, p)) * Id - A
        Vnew = reshape(B \ (vec(up.u) .+ vec(V) ./ alg.Δ), S.na, S.nz)
        all(isfinite, Vnew) || error("HJB: non-finite value function at iteration $n")
        dist = maximum(abs, Vnew .- V)
        V = Vnew
        dist < alg.tol && break
    end
    converged = dist < alg.tol
    report_hjb(alg, n, dist, converged)
    HJBSolution(V, up.c, up.s, A, n, dist, converged)
end
