# Power-spaced asset grid (dense near the borrowing limit).

"""
    PowerGrid(; amin, amax, na, power=2.0)

a_i = amin + (amax - amin)·x_i^power with x uniform on [0, 1] (Achdou et al. 2022 replication,
cont_true_dist.m). Quadrature: trapezoid rule with half cells at the ends (Moll's non-uniform code).
power = 1 reproduces UniformGrid exactly.
"""
struct PowerGrid <: AbstractAssetGrid
    amin::Float64
    amax::Float64
    na::Int
    power::Float64
end
PowerGrid(; amin, amax, na, power=2.0) = PowerGrid(amin, amax, na, power)

function asset_nodes(g::PowerGrid)
    a = g.amin .+ (g.amax - g.amin) .* range(0, 1, length=g.na) .^ g.power
    a[1] = g.amin; a[end] = g.amax
    return collect(a)
end
function quadrature_weights(g::PowerGrid, a, daf, dab)
    g.power == 1 && return fill(a[2] - a[1], length(a))
    ω = 0.5 .* (dab .+ daf)
    ω[1] = 0.5 * daf[1]; ω[end] = 0.5 * dab[end]
    return ω
end
