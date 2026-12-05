# Ornstein–Uhlenbeck process in levels.

"""
    OrnsteinUhlenbeck(; θ, σ, zmean, zmin, zmax, nz, upwind=true)

OU process in levels, dz = θ(zmean - z)dt + σ dW, on a uniform grid [zmin, zmax] with
reflecting boundaries (Moll, aiyagari_diffusion_equilibrium.m). θ = mean-reversion speed.
"""
struct OrnsteinUhlenbeck <: AbstractIncomeProcess
    θ::Float64
    σ::Float64
    zmean::Float64
    zmin::Float64
    zmax::Float64
    nz::Int
    upwind::Bool
end

OrnsteinUhlenbeck(; θ, σ, zmean=1.0, zmin, zmax, nz, upwind=true) =
    OrnsteinUhlenbeck(θ, σ, zmean, zmin, zmax, nz, upwind)

function discretize(p::OrnsteinUhlenbeck)
    z = collect(range(p.zmin, p.zmax, length=p.nz))
    dz = z[2] - z[1]
    μ = p.θ .* (p.zmean .- z)
    s2 = fill(p.σ^2, p.nz)
    DiscretizedProcess(z, diffusion_generator(μ, s2, dz, p.upwind), fill(dz, p.nz))
end
