# The generator matrix A of the joint (a, z) process: THE single implementation.

"""
    drift_generator(S, sF, sB) -> sparse (na·nz)×(na·nz)

Generator of the asset drift: rate sF/daf to the next grid point, -sB/dab to the previous one.
"""
function drift_generator(S::StateSpace, sF::AbstractMatrix, sB::AbstractMatrix)
    na, nz = S.na, S.nz
    N = na * nz
    X = -sB ./ S.dab          # rate down  (≥ 0)
    Z = sF ./ S.daf           # rate up    (≥ 0)
    rows = Int[]; cols = Int[]; vals = Float64[]
    sizehint!(rows, 3N); sizehint!(cols, 3N); sizehint!(vals, 3N)
    for j in 1:nz, i in 1:na
        k = i + (j - 1) * na
        if i > 1 && X[i, j] != 0
            push!(rows, k); push!(cols, k - 1); push!(vals, X[i, j])
        end
        if i < na && Z[i, j] != 0
            push!(rows, k); push!(cols, k + 1); push!(vals, Z[i, j])
        end
        push!(rows, k); push!(cols, k); push!(vals, -(X[i, j] + Z[i, j]))
    end
    sparse(rows, cols, vals, N, N)
end

"""Generator of z on the joint grid: kron(Λ, I_na)."""
income_generator(S::StateSpace) = kron(S.Λ, sparse(1.0I, S.na, S.na))

"""Full generator A = drift + income switching. Rows sum to zero (checked)."""
function generator(S::StateSpace, up; Az=income_generator(S), check=true)
    A = drift_generator(S, up.sF, up.sB) + Az
    check && validate_generator(A)
    return A
end
