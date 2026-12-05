# Implicit time stepping of the KFE to its fixed point.

"""
    TimeSteppingKFE(; dt=100.0, maxit=10_000, tol=1e-12, strict=true)

Iterate (I - dt·Aᵀ) mⁿ⁺¹ = mⁿ from the uniform distribution until max|mⁿ⁺¹ - mⁿ| < tol.
"""
struct TimeSteppingKFE <: AbstractKFESolver
    dt::Float64
    maxit::Int
    tol::Float64
    strict::Bool
end

TimeSteppingKFE(; dt=100.0, maxit=10_000, tol=1e-12, strict=true) = TimeSteppingKFE(dt, maxit, tol, strict)

function solve_kfe(S::StateSpace, A::SparseMatrixCSC, alg::TimeSteppingKFE)
    N = S.na * S.nz
    F = lu(sparse(1.0I, N, N) - alg.dt * sparse(A'))
    m = fill(1.0 / N, N)
    dist = Inf; n = 0
    for outer n in 1:alg.maxit
        mnew = F \ m
        dist = maximum(abs, mnew .- m)
        m = mnew
        dist < alg.tol && break
    end
    validate_convergence("TimeSteppingKFE", dist < alg.tol, n, dist, alg.tol, alg.strict)
    validate_mass(m)
    mass_to_density(S, m)
end
