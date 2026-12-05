# Relative CARA with a borrowing constraint, solved numerically in general equilibrium (DynamicDistributions).
# Utility u(c/C) = -exp(-η c/C)/η, i.e. CARA with coefficient η/Ĉ in detrended consumption ĉ, where Ĉ is aggregate
# detrended consumption (a fixed point). Relative consumption (θ = 1): the detrended discount rate is ρ.
# Income w(1 ± ψ/2), switching rate λ, Cobb–Douglas f(k) = k^α, depreciation δ, growth g; borrowing limit
# a ≥ -φ·Ĉ. The closed form (Toche 2003; no constraint) is the limit φ → ∞; with a finite limit the cross-section of
# wealth is stationary. Usage: julia --project=.. cara_constrained.jl
using DynamicDistributions, Printf, Logging
const DD = DynamicDistributions
global_logger(ConsoleLogger(stderr, Logging.Warn))
struct RelativeCARA <: DD.AbstractUtility; ηc::Float64; Ĉ::Float64; end   # u = -exp(-ηc (c - Ĉ))/ηc: normalized at c = Ĉ            # ηc = η/Ĉ
DD.u(U::RelativeCARA, c) = -exp(-U.ηc*(c - U.Ĉ))/U.ηc
DD.uprime(U::RelativeCARA, c) = exp(-U.ηc*(c - U.Ĉ))
DD.uprime_inv(U::RelativeCARA, x) = U.Ĉ - log(x)/U.ηc
DD.growth_curvature(::RelativeCARA) = 1.0
include(joinpath(@__DIR__, "..", "src", "joneses_model.jl"))           # closed form, for comparison
const ρ, η, ψ, λ, α, δ = 0.05, 20.0, 1/3, 0.10, 1/3, 0.05
function solve_constrained(g, φ; Ĉ0=1.4, amax=30.0, na=1500, tol=1e-5, maxit=60)
    Ĉ = Ĉ0; ss = nothing; out = nothing
    for it in 1:maxit
        H = Household(RelativeCARA(η/Ĉ, Ĉ), ρ)
        proc = TwoStateMarkov(z1=1 - ψ/2, z2=1 + ψ/2, λ12=λ, λ21=λ)
        grid = UniformGrid(amin=-φ*Ĉ, amax=amax, na=na)
        cl = ClosedEconomy(CobbDouglas(α=α, δ=δ, tfp=1.0), :stationary_mean, g)
        rmax = 0.999*(ρ + g)
        sim = Simulation("relative_cara", "relative CARA with a borrowing limit", Model(H, proc, grid, cl),
                         ImplicitHJB(Δ=100.0, maxit=3000, tol=(φ == 0 ? 1e-13 : 1e-10)), FixedRowKFE(), BisectionR(rmin=g + 0.002, rmax=rmax, r0=0.5*(g + rmax), tol=1e-4, maxit=60))
        ss = solve_steady_state(sim)
        S = DD.StateSpace(sim.model); m = vec(DD.state_mass(S, ss.g))
        up = DD.upwind(ss.V, S, H.utility, ss.prices); c = vec(up.c)
        Cn = sum(c .* m)
        top = sum(reshape(m, S.na, S.nz)[end, :]); atlim = sum(reshape(m, S.na, S.nz)[1, :])
        out = (r=ss.prices.r, K=ss.K, C=Cn, top=top, atlim=atlim, conv=ss.converged)
        abs(Cn - Ĉ) < tol && break
        Ĉ = 0.5*Ĉ + 0.5*Cn
    end
    Y = ss.K^α
    (; out..., Y=Y, s=(δ + g)*ss.K/Y, Φ=ρ + g - out.r)
end
mkpath(joinpath(@__DIR__, "out"))                                      # logs and text reports
mkpath(joinpath(@__DIR__, "out", "data"))                              # produced data
PHIS = length(ARGS) > 0 ? parse.(Float64, split(ARGS[1], ",")) : [0.0, 5.0, 10.0]
open(joinpath(@__DIR__, "out", "data", length(ARGS) > 0 ? "cara_constrained_$(ARGS[1]).csv" : "cara_constrained.csv"), "w") do io
    println(io, "g,phi,r,r_minus_g,Phi,K,C,saving_rate,mass_at_limit,mass_top")
    for g in (0.0, 0.01, 0.02, 0.03, 0.04)
        b = bgp_closed(Params(g=g))
        @printf(io, "%.3f,Inf,%.6f,%.6f,%.6f,%.5f,%.5f,%.5f,0,0\n", g, b.r, b.r - g, b.Φ, b.k, b.c, b.s)
        @printf("g=%.2f closed form:      r=%.4f r-g=%.4f Φ=%.4f k=%.3f s=%.4f\n", g, b.r, b.r - g, b.Φ, b.k, b.s)
        for φ in PHIS
            res = try solve_constrained(g, φ; Ĉ0=b.c) catch e; @warn "failed" g φ e; nothing end
            res === nothing && continue
            @printf(io, "%.3f,%.1f,%.6f,%.6f,%.6f,%.5f,%.5f,%.5f,%.5f,%.2e\n", g, φ, res.r, res.r - g, res.Φ, res.K, res.C, res.s, res.atlim, res.top)
            @printf("g=%.2f limit -%4.1f·C: r=%.4f r-g=%.4f Φ=%.4f k=%.3f s=%.4f at limit %.4f top %.1e conv %s\n", g, φ, res.r, res.r - g, res.Φ, res.K, res.s, res.atlim, res.top, res.conv)
            flush(stdout)
        end
    end
end
