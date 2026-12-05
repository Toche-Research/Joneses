# Log Ornstein–Uhlenbeck (geometric) process, written in levels.

"""
    LogOrnsteinUhlenbeck(; θ, σ, nz, nsd=2.33, normalize=true, upwind=false)

log z follows an OU process, d log z = -θ log z dt + σ dW, written in levels via Itô:
drift μ(z) = (-θ log z + σ²/2) z, variance σ² z². Grid: uniform in levels on
[exp(-nsd·sd), exp(nsd·sd)] with sd² = σ²/(2θ), divided by the lognormal mean when
`normalize` (Achdou et al. 2022 replication, cont_true_dist.m).
"""
struct LogOrnsteinUhlenbeck <: AbstractIncomeProcess
    θ::Float64
    σ::Float64
    nz::Int
    nsd::Float64
    normalize::Bool
    upwind::Bool
    dz_before_normalization::Bool
end

LogOrnsteinUhlenbeck(; θ, σ, nz, nsd=2.33, normalize=true, upwind=false, dz_before_normalization=false) =
    LogOrnsteinUhlenbeck(θ, σ, nz, nsd, normalize, upwind, dz_before_normalization)

function discretize(p::LogOrnsteinUhlenbeck)
    sd = sqrt(p.σ^2 / (2p.θ))
    z = collect(range(exp(-p.nsd * sd), exp(p.nsd * sd), length=p.nz))
    # cont_true_dist.m computes dz before dividing z by the lognormal mean, so its generator uses a
    # step exp(sd²/2) times the actual grid spacing; `dz_before_normalization=true` reproduces it
    # (and the stored C = 1.0259 of the replication package).
    dz_raw = z[2] - z[1]
    p.normalize && (z ./= exp(sd^2 / 2))
    dz = p.dz_before_normalization ? dz_raw : z[2] - z[1]
    μ = (-p.θ .* log.(z) .+ p.σ^2 / 2) .* z
    s2 = p.σ^2 .* z .^ 2
    DiscretizedProcess(z, diffusion_generator(μ, s2, dz, p.upwind), fill(z[2] - z[1], p.nz))
end
