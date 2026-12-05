# HJB solvers (stationary): ρV = max_c u(c) + V_a·s + (Λ-part)V. Common types and helpers.
# Variants: hjb_implicit.jl (Moll's implicit upwind scheme), hjb_explicit.jl (explicit time stepping).


struct HJBSolution
    V::Matrix{Float64}
    c::Matrix{Float64}
    s::Matrix{Float64}
    A::SparseMatrixCSC{Float64,Int}
    iterations::Int
    distance::Float64
    converged::Bool
end

"""Initial guess V₀ = u(y)/ρ̂ (value of consuming income forever)."""
initial_value(S::StateSpace, H::Household, p::Prices) =
    u.(Ref(H.utility), max.(drift_income(S, H, p), 1e-10)) ./ discount_rate(H, p)

report_hjb(alg, n, dist, converged) =
    validate_convergence("HJB ($(nameof(typeof(alg))))", converged, n, dist, alg.tol, alg.strict)
