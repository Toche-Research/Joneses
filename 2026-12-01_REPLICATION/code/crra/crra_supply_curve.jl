# Check of the regularity assumed in Remark 1 of the paper: is stationary household wealth per unit of wage,
# k^s(ρ̂, r - g), increasing in the return at a given detrended discount rate? For each of the six isoelastic economies
# of the baseline calibration (γ = 2, 4; θ = 0, 1/2, 1) and each growth rate of Table 3 (g = 0, 0.5, ..., 4%), the
# household problem of crra_sweep.jl (same income process, borrowing limit, grid and technology) is solved in partial
# equilibrium at a grid of interest rates around the equilibrium rate of out/data/crra_moll.csv, and the stationary
# wealth of households is divided by the wage at that rate. Varying r at a given g varies the return r - g with
# ρ̂ = ρ + (1-θ)(γ-1)g held fixed, which is the derivative k^s_m of the remark.
# The rates run from 3 percentage points below the equilibrium rate (not below r - g = 0.5%) to 60% of the way from the
# equilibrium rate to the representative-agent rate ρ + κg, above which wealth diverges and the grid truncates it; the
# mass at the top of the grid is reported.
# Usage: julia --project=.. crra_supply_curve.jl [na] [nr]
# Writes out/data/crra_supply_curve.csv (one row per economy, g and r) and prints, for each economy and g, whether the
# curve is strictly increasing over the rates computed.
using DynamicDistributions, Printf, Logging
const DD = DynamicDistributions
global_logger(ConsoleLogger(stderr, Logging.Error))
struct RelativeCRRA <: DD.AbstractUtility; γ::Float64; θ::Float64; end          # as in crra_sweep.jl
DD.u(U::RelativeCRRA, c) = U.γ == 1 ? log(c) : c^(1 - U.γ)/(1 - U.γ)
DD.uprime(U::RelativeCRRA, c) = c^(-U.γ)
DD.uprime_inv(U::RelativeCRRA, x) = x^(-1/U.γ)
DD.growth_curvature(U::RelativeCRRA) = U.θ + (1 - U.θ)*U.γ
const ρ = 0.05
na = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 4000
nr = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 9
base = simulation_spec("aiyagari_poisson")
proc = TwoStateMarkov(z1=1.0, z2=2.0, λ12=1/3, λ21=1/3)
grid = PowerGrid(amin=0.0, amax=4.0, na=na, power=2.0)
dat = joinpath(@__DIR__, "out", "data")
eq = Dict{Tuple{Float64,Float64,Float64},Float64}()                               # equilibrium r of crra_sweep.jl
for l in readlines(joinpath(dat, "crra_moll.csv"))[2:end]
    f = split(l, ","); eq[(parse(Float64, f[3]), parse(Float64, f[2]), parse(Float64, f[4]))] = parse(Float64, f[5])
end
out = joinpath(dat, "crra_supply_curve.csv")
open(out, "w") do io; println(io, "gamma,theta,g,r_equilibrium,r,r_minus_g,wealth,wage,wealth_per_wage,capital_demand_per_wage,mass_top,hjb_converged"); end
nfail = 0
for γ in (2.0, 4.0), θ in (0.0, 0.5, 1.0), g in 0.0:0.005:0.04
    H = Household(RelativeCRRA(γ, θ), ρ); κ = DD.growth_curvature(H.utility)
    cl = ClosedEconomy(base.model.closure.technology, base.model.closure.labor, g)
    sim = Simulation(base.name, base.description, Model(H, proc, grid, cl), base.hjb, base.kfe, base.equilibrium)
    S = DD.StateSpace(sim.model); L = DD.labor_supply(sim.model, S)
    rs = eq[(γ, θ, g)]; rlo = max(g + 0.005, rs - 0.03); rhi = rs + 0.6*(ρ + κ*g - rs)
    rgrid = sort(unique(vcat(collect(range(rlo, rs, length=(nr + 1) ÷ 2)), collect(range(rs, rhi, length=(nr + 1) ÷ 2)))))
    ks = Float64[]
    for r in rgrid
        p = DD.prices_at_interest_rate(cl, r, L)                                  # the household block of the bisection on r
        sol, gd, W, p = DD.policy_block(DD.NoPolicy(), S, H, p, sim.hjb, sim.kfe; V0=nothing, transfer=Ref(NaN), warm=DD.new_warm())
        m = vec(DD.state_mass(S, gd)); top = sum(reshape(m, S.na, S.nz)[end, :])/sum(m)
        Kd = DD.asset_demand(cl, r, L)
        push!(ks, W/p.w)
        open(out, "a") do io
            @printf(io, "%.1f,%.2f,%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.2e,%s\n", γ, θ, g, rs, r, r - g, W, p.w, W/p.w, Kd/p.w, top, sol.converged)
        end
    end
    inc = all(diff(ks) .> 0); global nfail += inc ? 0 : 1
    @printf("γ=%.0f θ=%.1f g=%.3f: r from %.4f to %.4f (equilibrium %.4f), wealth per wage from %.3f to %.3f, %s\n", γ, θ, g,
            rgrid[1], rgrid[end], rs, ks[1], ks[end], inc ? "strictly increasing" : "NOT monotone"); flush(stdout)
end
@printf("economies and growth rates at which the curve is not strictly increasing: %d of 54\n", nfail)
