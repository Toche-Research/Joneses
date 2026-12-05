# The joint (a, z) state space built from an asset grid and a discretized income process.

"""
Built state space. Index convention: state k = i + (j-1)·na  (a fastest), as in Moll.

- `daf[i] = a[i+1]-a[i]` (forward step, daf[na] = daf[na-1])
- `dab[i] = a[i]-a[i-1]` (backward step, dab[1] = dab[2])
- `ωa` asset quadrature weights (rule set by the grid type); densities satisfy Σ g·ωa·ωz = 1.
"""
struct StateSpace
    a::Vector{Float64}
    daf::Vector{Float64}
    dab::Vector{Float64}
    ωa::Vector{Float64}
    z::Vector{Float64}
    ωz::Vector{Float64}
    Λ::SparseMatrixCSC{Float64,Int}
    na::Int
    nz::Int
end

function StateSpace(g::AbstractAssetGrid, d::DiscretizedProcess)
    a = asset_nodes(g); na = length(a)
    na >= 3 || error("asset grid needs at least 3 points, got $na")
    daf = similar(a); dab = similar(a)
    daf[1:na-1] = diff(a); daf[na] = daf[na-1]
    dab[2:na] = diff(a); dab[1] = dab[2]
    StateSpace(a, daf, dab, quadrature_weights(g, a, daf, dab), d.z, d.ωz, d.Λ, na, length(d.z))
end

"""Joint quadrature weight of every stacked state (length na·nz)."""
state_weights(S::StateSpace) = vec(S.ωa * S.ωz')

"""Integrate a function stored on the (na×nz) grid against density g."""
integrate(S::StateSpace, f::AbstractMatrix, g::AbstractMatrix) = sum(f .* g .* (S.ωa * S.ωz'))
