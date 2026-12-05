# Keeping up with the Joneses with CRRA utility: closed economy with two-state Poisson income, borrowing limit a ≥ 0,
# Cobb–Douglas technology and labour-augmenting growth g, solved with DynamicDistributions (finite differences:
# implicit upwind HJB, KFE, bisection on r).
# Preferences u(c/C^θ) with CRRA γ. On a balanced growth path C grows at g and the detrended problem is the standard
# one with discount rate ρ̂ = ρ + (1-θ)(γ-1)g (θ = 0: ρ + (γ-1)g; θ = 1: ρ). The package detrends with
# ρ + (growth_curvature - 1)g, so the utility type below is CRRA with growth_curvature θ + (1-θ)γ, the inverse of the
# long-run elasticity of intertemporal substitution.
# Usage: julia --project=.. crra_sweep.jl <calibration> [amax] [na]   (calibration: moll | joneses)
using DynamicDistributions, Printf, Logging
const DD = DynamicDistributions
struct RelativeCRRA <: DD.AbstractUtility; γ::Float64; θ::Float64; end
DD.u(U::RelativeCRRA, c) = U.γ == 1 ? log(c) : c^(1 - U.γ)/(1 - U.γ)
DD.uprime(U::RelativeCRRA, c) = c^(-U.γ)
DD.uprime_inv(U::RelativeCRRA, x) = x^(-1/U.γ)
DD.growth_curvature(U::RelativeCRRA) = U.θ + (1 - U.θ)*U.γ
global_logger(ConsoleLogger(stderr, Logging.Warn))
cal = length(ARGS) > 0 ? ARGS[1] : "moll"
base = simulation_spec("aiyagari_poisson")
proc = cal == "moll" ? TwoStateMarkov(z1=1.0, z2=2.0, λ12=1/3, λ21=1/3) :     # income 1 or 2, spells of 3 years
                       TwoStateMarkov(z1=1.25, z2=1.75, λ12=0.1, λ21=0.1)       # gap 1/3 of the mean, spells of 10 years
ρ = 0.05
# Grid: wealth is in units of the model (TFP 0.1); the stationary distribution lives on [0, 1.7] or less (99.99th
# percentile), so the grid is a power grid on [0, 4] (points concentrated near the borrowing limit, where the
# consumption function has its kink). Doubling the points to 8000 changes r - g by at most 0.01 percentage point
# (out/data/_grid/). The mass at the top of the grid is reported.
amax = length(ARGS) > 1 ? parse(Float64, ARGS[2]) : 4.0
na = length(ARGS) > 2 ? parse(Int, ARGS[3]) : 4000
grid = PowerGrid(amin=0.0, amax=amax, na=na, power=2.0)
dat = joinpath(@__DIR__, "out", "data"); mkpath(dat)        # produced data (the run log stays in out/)
out = joinpath(dat, "crra_$(cal).csv")
open(out, "w") do io
    println(io, "calibration,theta,gamma,g,r,r_minus_g,rho_hat,gap,K_Y,saving_rate,gini_wealth,constrained,mass_top,p9999_wealth,converged")
end
tech = base.model.closure.technology
for γ in (2.0, 4.0), θ in (0.0, 0.5, 1.0), g in 0.0:0.005:0.04
    H = Household(RelativeCRRA(γ, θ), ρ)
    cl = ClosedEconomy(base.model.closure.technology, base.model.closure.labor, g)
    rmax = 0.99*(ρ + DD.growth_curvature(H.utility)*g)          # r < ρ̂ + g
    e = base.equilibrium
    sim = Simulation(base.name, base.description, Model(H, proc, grid, cl), base.hjb, base.kfe,
                     BisectionR(e.rmin, rmax, clamp(e.r0, e.rmin, rmax), e.tol, e.maxit))
    ss = try solve_steady_state(sim) catch e; @warn "failed" γ θ g e; continue end
    st = DD.policy_steady_state_statistics(ss)
    r = ss.prices.r; Y = output(tech, ss.K, ss.L); KY = ss.K/Y
    ρ̂ = ρ + (1 - θ)*(γ - 1)*g
    gap = ρ + (θ + (1 - θ)*γ)*g - r                       # representative-agent rate minus equilibrium rate
    S = DD.StateSpace(sim.model); m = vec(DD.state_mass(S, ss.g)); top = sum(reshape(m, S.na, S.nz)[end, :])
    p9999 = S.a[clamp(searchsortedfirst(cumsum(vec(sum(reshape(m, S.na, S.nz), dims=2)))/sum(m), 0.9999), 1, S.na)]   # 99.99th percentile of wealth
    open(out, "a") do io
        @printf(io, "%s,%.2f,%.1f,%.4f,%.6f,%.6f,%.6f,%.6f,%.5f,%.5f,%.5f,%.5f,%.2e,%.4f,%s\n", cal, θ, γ, g, r, r - g, ρ̂, gap, KY,
                (tech.δ + g)*KY, st["gini_Wealth"], st["constrained"], top, p9999, ss.converged)
    end
    @printf("%s γ=%.0f θ=%.1f g=%.3f: r=%.4f r-g=%.4f gap=%.4f K/Y=%.3f s=%.4f top mass %.1e\n", cal, γ, θ, g, r, r-g, gap, KY, (tech.δ+g)*KY, top)
    flush(stdout)
end
