# Moll's method: replace one equation of Aᵀm = 0 by a normalization.

"""
    FixedRowKFE(; i_fix=1)

Moll's method: replace row `i_fix` of Aᵀ by a unit row (pins the scale), solve, normalize.
"""
struct FixedRowKFE <: AbstractKFESolver
    i_fix::Int
end

FixedRowKFE(; i_fix=1) = FixedRowKFE(i_fix)

function _fixed_row_solve(A::SparseMatrixCSC, i_fix::Int)
    N = size(A, 1)
    AT = sparse(A')
    AT[i_fix, :] .= 0.0
    AT[i_fix, i_fix] = 1.0
    dropzeros!(AT)
    b = zeros(N); b[i_fix] = 0.1
    m = AT \ b
    return m ./ sum(m)
end

# The fixed row must belong to a state that carries mass: if the state i_fix is transient (or nearly
# so: e.g. (a̲, z₁) when few low-income households are constrained), fixing its mass makes the system
# ill-conditioned and the solution meaningless (negative masses). Moll's codes fix row 1 and do not
# check; here the solve is repeated with the row of the state of largest mass when that happens.
function solve_kfe(S::StateSpace, A::SparseMatrixCSC, alg::FixedRowKFE)
    m = try
        _fixed_row_solve(A, alg.i_fix)
    catch e
        e isa SingularException || rethrow()
        fill(NaN, size(A, 1))                   # exactly singular: state i_fix is transient
    end
    if !(all(isfinite, m)) || minimum(m) < -1e-10 || m[alg.i_fix] < 1e-10
        N = size(A, 1); F = lu(sparse(1.0I, N, N) - 1000.0 * sparse(A'))   # a rough stationary mass
        m0 = fill(1.0 / N, N); for _ in 1:50; m0 = F \ m0; end
        j = argmax(m0)
        @info "FixedRowKFE: state $(alg.i_fix) carries (almost) no mass; solving again with the row of state $j fixed"
        m = _fixed_row_solve(A, j)
    end
    validate_mass(m); validate_stationarity(A, m)
    mass_to_density(S, m)
end
