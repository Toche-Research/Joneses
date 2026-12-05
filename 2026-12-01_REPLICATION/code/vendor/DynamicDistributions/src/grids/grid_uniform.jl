# Uniform asset grid.

"""
    UniformGrid(; amin, amax, na)

Evenly spaced asset grid on [amin, amax]. Quadrature weight da at every node (Moll's uniform codes).
"""
struct UniformGrid <: AbstractAssetGrid
    amin::Float64
    amax::Float64
    na::Int
end
UniformGrid(; amin, amax, na) = UniformGrid(amin, amax, na)

asset_nodes(g::UniformGrid) = collect(range(g.amin, g.amax, length=g.na))
quadrature_weights(::UniformGrid, a, daf, dab) = fill(a[2] - a[1], length(a))
