# Checks on a Markov chain's intensity matrix.

function validate_intensity_matrix(z::AbstractVector, Λ::AbstractMatrix)
    nz = length(z)
    size(Λ) == (nz, nz) || error("MarkovChain: Λ must be $(nz)×$(nz)")
    maximum(abs.(sum(Λ, dims=2))) < 1e-12 || error("MarkovChain: rows of Λ must sum to zero")
    all(Λ[i, j] >= 0 for i in 1:nz, j in 1:nz if i != j) || error("MarkovChain: off-diagonal intensities must be ≥ 0")
    return nothing
end
