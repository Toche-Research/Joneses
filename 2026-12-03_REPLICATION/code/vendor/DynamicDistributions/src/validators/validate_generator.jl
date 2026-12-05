# A generator (intensity) matrix must have non-negative off-diagonal entries and rows summing to zero.

"""Rows sum to zero up to rounding relative to the row's own scale (rates can be ~1e6 on fine grids)."""
function validate_generator(A::AbstractMatrix; tol=1e-9)
    rs = vec(sum(A, dims=2)); scale = max.(1.0, abs.(diag(A)))
    err = maximum(abs.(rs) ./ scale)
    err < tol || error("Improper generator: max |row sum|/max(1,|diag|) = $err")
    I, J, V = findnz(A isa SparseMatrixCSC ? A : sparse(A))
    neg = minimum((V[k] for k in eachindex(V) if I[k] != J[k]); init=0.0)
    neg >= 0 || error("Improper generator: negative off-diagonal rate $neg (a forward-difference drift exceeding the diffusion term?)")
    return nothing
end
