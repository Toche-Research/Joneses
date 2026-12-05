# Explicit HJB scheme (independent check of the implicit one).

"""
    ExplicitHJB(; cfl=0.9, maxit=200_000, tol=1e-8, strict=true)

Explicit scheme Vⁿ⁺¹ = Vⁿ + Δ(u + AVⁿ - ρVⁿ), Δ = cfl·min(da)/max|s| each step.
Slow; useful as an independent check of ImplicitHJB.
"""
struct ExplicitHJB <: AbstractHJBSolver
    cfl::Float64
    maxit::Int
    tol::Float64
    strict::Bool
end

ExplicitHJB(; cfl=0.9, maxit=200_000, tol=1e-8, strict=true) = ExplicitHJB(cfl, maxit, tol, strict)

function solve_hjb(S::StateSpace, H::Household, p::Prices, alg::ExplicitHJB; V0=nothing)
    V = V0 === nothing ? initial_value(S, H, p) : copy(V0)
    Az = income_generator(S)
    damin = minimum(S.daf)
    local up, A
    dist = Inf; n = 0
    for outer n in 1:alg.maxit
        up = upwind(V, S, H.utility, p; y=drift_income(S, H, p))
        A = generator(S, up; Az=Az)
        rate = maximum(abs, up.s) / damin + maximum(abs, S.Λ) + discount_rate(H, p)
        Δ = alg.cfl / rate
        Vnew = V .+ Δ .* (up.u .+ reshape(A * vec(V), S.na, S.nz) .- discount_rate(H, p) .* V)
        dist = maximum(abs, Vnew .- V) / Δ      # residual of the stationary HJB
        V = Vnew
        dist < alg.tol && break
    end
    converged = dist < alg.tol
    report_hjb(alg, n, dist, converged)
    HJBSolution(V, up.c, up.s, A, n, dist, converged)
end
