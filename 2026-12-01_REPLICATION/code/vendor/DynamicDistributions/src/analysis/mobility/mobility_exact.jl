# Exact mobility measures from the generator of the joint (wealth, income) process.
# A is the generator (rows: from-state; (A f)_i = d/dt E[f(X_t) | X_0 = i]); m the stationary masses.
# E[f(X_T) | X_0] solves the backward equation u' = A u, u(0) = f, integrated by implicit Euler steps (exact as
# the step → 0; the factorization is computed once).

"""
    BackwardSolver(A; dt) -> callable (f, T) -> E[f(X_T) | X_0 = ·]
"""
struct BackwardSolver
    F::Any
    dt::Float64
end
BackwardSolver(A::AbstractMatrix; dt::Real=0.1) = BackwardSolver(lu(sparse(I, size(A)...) - dt * A), Float64(dt))

function (B::BackwardSolver)(f::AbstractVector, T::Real)
    n = round(Int, T / B.dt)
    abs(n * B.dt - T) < 1e-9 * max(1.0, T) || error("BackwardSolver: horizon $T is not a multiple of the step $(B.dt)")
    u = collect(Float64, f)
    for _ in 1:n; u = B.F \ u; end
    return u
end

"""
    transition_matrix(B, m, x, n, T) -> P (n × n)

Probability that a household in quantile group q of x today is in group q′ after T years, in the stationary
distribution (rows sum to 1, columns to 1 as well since the distribution is stationary).
"""
function transition_matrix(B::BackwardSolver, m::AbstractVector, x::AbstractVector, n::Int, T::Real)
    W = quantile_weights(x, m, n)
    U = hcat([B(W[:, q′], T) for q′ in 1:n]...)        # U[i, q′] = P(X_T in q′ | X_0 = i)
    P = zeros(n, n)
    for q in 1:n
        w = m .* W[:, q]
        P[q, :] = (w' * U) ./ sum(w)
    end
    return P
end

"""Shorrocks (1978) index (n - trace P)/(n - 1): 0 without mobility, 1 when the future is independent of today."""
shorrocks(P::AbstractMatrix) = (size(P, 1) - sum(P[i, i] for i in 1:size(P, 1))) / (size(P, 1) - 1)

"""
    rank_correlation(B, m, R, T) -> correlation between the rank today and the rank after T years

Correlation of mid-ranks (Spearman's correlation when there are no atoms): (E[R₀R_T] - μ²)/σ².
"""
function rank_correlation(B::BackwardSolver, m::AbstractVector, R::AbstractVector, T::Real)
    w = m ./ sum(m)
    μ = sum(w .* R); σ2 = sum(w .* R .^ 2) - μ^2
    u = B(R, T)
    return (sum(w .* R .* u) - μ^2) / σ2
end

"""Probability of ending in the top group after T years when starting in the bottom group (and vice versa)."""
corner_probabilities(P::AbstractMatrix) = (bottom_to_top=P[1, end], top_to_bottom=P[end, 1], stay_bottom=P[1, 1], stay_top=P[end, end])

"""
    mobility_summary(A, m, x; n=5, horizons=(1, 5, 10, 25), dt=0.1) -> Vector of NamedTuples

For each horizon: Shorrocks index of the n-group transition matrix, rank correlation, corner probabilities.
"""
function mobility_summary(A::AbstractMatrix, m::AbstractVector, x::AbstractVector; n::Int=5, horizons=(1, 5, 10, 25), dt::Real=0.1)
    B = BackwardSolver(A; dt=dt); R = state_ranks(x, m)
    out = NamedTuple[]
    for T in horizons
        P = transition_matrix(B, m, x, n, T)
        cp = corner_probabilities(P)
        push!(out, (T=Float64(T), shorrocks=shorrocks(P), rank_correlation=rank_correlation(B, m, R, T),
                    bottom_to_top=cp.bottom_to_top, top_to_bottom=cp.top_to_bottom, stay_bottom=cp.stay_bottom, stay_top=cp.stay_top))
    end
    return out
end
