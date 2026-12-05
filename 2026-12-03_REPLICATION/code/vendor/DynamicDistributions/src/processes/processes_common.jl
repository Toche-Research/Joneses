# Income processes: common types and helpers.
#
# Every process is discretized into
#   z   :: Vector{Float64}       grid of productivity levels (length nz)
#   Λ   :: SparseMatrixCSC       nz×nz intensity matrix: off-diagonals ≥ 0, rows sum to 0
#   ωz  :: Vector{Float64}       weights in z: dz for diffusions (density in z), 1 for Markov chains
# The joint generator on the (a, z) grid is A = A_drift(a) + kron(Λ, I_na), states stacked with a fastest.
# Add a process: one file processes/process_<name>.jl defining a struct <: AbstractIncomeProcess and
# discretize(::YourProcess) -> DiscretizedProcess, plus one include line in processes/processes.jl.


struct DiscretizedProcess
    z::Vector{Float64}
    Λ::SparseMatrixCSC{Float64,Int}
    ωz::Vector{Float64}
end

# Tridiagonal generator of a 1-d diffusion with drift μ and variance s2 on a uniform grid,
# reflecting at both ends. `upwind=true` upwinds the drift (Moll's diffusion equilibrium
# code); `upwind=false` uses Moll's original (non-upwinded) scheme.
function diffusion_generator(μ::Vector, s2::Vector, dz::Float64, upwind::Bool)
    nz = length(μ)
    dz2 = dz^2
    if upwind
        lo = -min.(μ, 0) ./ dz .+ s2 ./ (2dz2)          # chi
        up = max.(μ, 0) ./ dz .+ s2 ./ (2dz2)           # zeta
    else
        lo = s2 ./ (2dz2)
        up = μ ./ dz .+ s2 ./ (2dz2)
    end
    ce = -(lo .+ up)
    ce[1] += lo[1]          # reflecting boundary: mass that would leave below stays
    ce[nz] += up[nz]        # reflecting boundary: mass that would leave above stays
    Λ = spdiagm(0 => ce, -1 => lo[2:nz], 1 => up[1:nz-1])
    return Λ
end

"""
    stationary_distribution(d::DiscretizedProcess) -> density p with Σ p ωz = 1
"""
function stationary_distribution(d::DiscretizedProcess)
    nz = length(d.z)
    M = Matrix(d.Λ')
    M[1, :] .= 1.0                       # replace one equation by normalization
    rhs = zeros(nz); rhs[1] = 1.0
    mass = M \ rhs                       # probability mass per grid point
    return mass ./ d.ωz                  # convert to density w.r.t. ωz
end

"""Mean productivity under the stationary distribution (= effective labor supply)."""
mean_productivity(d::DiscretizedProcess) = sum(d.z .* stationary_distribution(d) .* d.ωz)
