# The wealth distribution of the CRRA economy of crra_sweep.jl (baseline calibration: income 1 or 2, spells of 3
# years, borrowing limit a ≥ 0), against trend growth, with standard preferences (θ = 0) and pure relative
# consumption (θ = 1), γ = 2. For each case: r - g, the precautionary gap Γ = ρ + κg - r, the wealth shares of the
# bottom 50%, top 10% and top 1%, the Gini of wealth, and the marginal propensity to consume out of wealth at the
# 99th and 99.9th percentiles and at a = 3.5 (above the support), against its limit (r - g) + Γ/γ for a household with no
# income risk; a household with that propensity sees its detrended wealth fall at the rate Γ/γ. Usage: julia --project=.. crra_wealth_distribution.jl [amax] [na]
# Writes out/data/crra_wealth_distribution_<amax>_na<na>.csv.
using DynamicDistributions, Printf, Logging
const DD = DynamicDistributions
struct RelativeCRRA <: DD.AbstractUtility; γ::Float64; θ::Float64; end
DD.u(U::RelativeCRRA, c) = U.γ == 1 ? log(c) : c^(1 - U.γ)/(1 - U.γ)
DD.uprime(U::RelativeCRRA, c) = c^(-U.γ)
DD.uprime_inv(U::RelativeCRRA, x) = x^(-1/U.γ)
DD.growth_curvature(U::RelativeCRRA) = U.θ + (1 - U.θ)*U.γ
global_logger(ConsoleLogger(stderr, Logging.Error))
const AMAX = length(ARGS) > 0 ? parse(Float64, ARGS[1]) : 4.0
const NA = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 4000
base = simulation_spec("aiyagari_poisson")
proc = TwoStateMarkov(z1=1.0, z2=2.0, λ12=1/3, λ21=1/3)
ρ, γ = 0.05, 2.0
grid = PowerGrid(amin=0.0, amax=AMAX, na=NA, power=2.0)   # as in crra_sweep.jl
tech = base.model.closure.technology
mkpath(joinpath(@__DIR__, "out"))                                        # logs and text reports
dat = joinpath(@__DIR__, "out", "data"); mkpath(dat)                     # produced data
out = joinpath(dat, @sprintf("crra_wealth_distribution_%d_na%d.csv", round(Int, AMAX), NA))
open(out, "w") do io
    println(io, "theta,gamma,g,amax,na,r,r_minus_g,gap,gap_over_gamma,mpc_limit,mpc_p99,mpc_p999,mpc_far,p9999_wealth,bottom50,top10,top1,gini,mass_top,converged")
end
for θ in (0.0, 1.0), g in (0.0, 0.01, 0.02, 0.03, 0.04)
    H = Household(RelativeCRRA(γ, θ), ρ)
    cl = ClosedEconomy(tech, base.model.closure.labor, g)
    κ = DD.growth_curvature(H.utility)
    rmax = 0.99*(ρ + κ*g)
    e = base.equilibrium
    sim = Simulation(base.name, base.description, Model(H, proc, grid, cl), base.hjb, base.kfe,
                     BisectionR(e.rmin, rmax, clamp(e.r0, e.rmin, rmax), e.tol, e.maxit))
    ss = try solve_steady_state(sim) catch err; @warn "failed" θ g err; continue end
    st = DD.policy_steady_state_statistics(ss)
    S = ss.state; m = reshape(DD.steady_state_mass(ss), S.na, S.nz); a = S.a
    cma = cumsum(vec(sum(m, dims=2)))
    slope(k) = sum(((ss.c[k+1, j] - ss.c[k-1, j])/(a[k+1] - a[k-1]))*(sum(m[k, :]) > 0 ? m[k, j]/sum(m[k, :]) : 0.5) for j in 1:S.nz)
    mpc_at(p) = slope(clamp(searchsortedfirst(cma, p), 2, S.na - 1))
    kfar = clamp(searchsortedfirst(a, 0.875*a[end]), 2, S.na - 1)              # a = 3.5: above the support (99.99th percentile ≤ 1.5)
    p9999 = a[clamp(searchsortedfirst(cma, 0.9999), 1, S.na)]
    r = ss.prices.r; Γ = ρ + κ*g - r
    lim = (r - g) + Γ/γ                                                        # MPC of a household with no income risk
    open(out, "a") do io
        @printf(io, "%.1f,%.1f,%.3f,%.0f,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.5f,%.5f,%.5f,%.5f,%.2e,%s\n", θ, γ, g, AMAX, NA, r, r - g, Γ,
                Γ/γ, lim, mpc_at(0.99), mpc_at(0.999), slope(kfar), p9999, st["bottom50_share_Wealth"], st["top10_share_Wealth"],
                st["top1_share_Wealth"], st["gini_Wealth"], sum(m[end, :]), ss.converged)
    end
    @printf("θ=%.0f g=%.2f r-g=%.4f Γ=%.4f limit MPC=%.4f mpc99=%.4f mpc999=%.4f mpc(far)=%.4f p99.99=%.3f b50=%.3f t10=%.3f t1=%.4f gini=%.3f top mass %.1e\n",
            θ, g, r - g, Γ, lim, mpc_at(0.99), mpc_at(0.999), slope(kfar), p9999, st["bottom50_share_Wealth"], st["top10_share_Wealth"], st["top1_share_Wealth"],
            st["gini_Wealth"], sum(m[end, :]))
    flush(stdout)
end
