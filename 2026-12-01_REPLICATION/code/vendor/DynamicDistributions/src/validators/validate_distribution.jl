# Checks on a distribution: masses non-negative (up to rounding) and summing to one.

function validate_mass(m::AbstractVector; rtol=1e-10)
    minimum(m) < -rtol * maximum(abs, m) && @warn "KFE: negative mass $(minimum(m)) (check generator)"
    return nothing
end

"""Stationarity residual ‖Aᵀm‖∞ relative to the largest flow max|A|·max(m); warn above `tol`."""
function validate_stationarity(A::AbstractMatrix, m::AbstractVector; tol=1e-8)
    res = maximum(abs, A' * m) / (maximum(abs, A) * maximum(abs, m))
    res > tol && @warn "KFE: stationarity residual ‖Aᵀm‖ = $res (relative) exceeds $tol"
    return res
end

function validate_distribution(S::StateSpace, g::AbstractMatrix; atol=1e-8)
    total = sum(g .* (S.ωa * S.ωz'))
    abs(total - 1) < atol || error("distribution does not integrate to one: Σ g ωa ωz = $total")
    minimum(g) >= -atol || error("distribution has negative density $(minimum(g))")
    return nothing
end

"""
    validate_upper_tail(S, g; threshold=1e-6) -> mass at a_max

With r < ρ the stationary wealth distribution is bounded (Achdou et al. 2022, Prop. 3), so a
large enough grid carries essentially no mass at a_max. Mass there means the grid is too small
(the state constraint at a_max is binding and distorts the solution): warn and return the mass.
"""
function validate_upper_tail(S::StateSpace, g::AbstractMatrix; threshold=1e-6)
    top = sum(g[end, :] .* S.ωz) * S.ωa[end]
    top > threshold && @warn @sprintf("%.3g of the population is at a_max = %.4g: the asset grid is too small (raise grid.amax)", top, S.a[end])
    return top
end

"""Masses along a transition path: total one and no negative mass at every date (warn otherwise)."""
function validate_path_masses(masses; tol=1e-10)
    tot = maximum(abs(sum(m) - 1) for m in masses)
    neg = minimum(minimum(m) for m in masses)
    tot > tol && @warn "Transition: total mass departs from one by $tot"
    neg < -tol && @warn "Transition: negative mass $neg along the path"
    return nothing
end
