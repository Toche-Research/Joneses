# The wealth distribution of the relative-CARA economy with a borrowing limit, against trend growth.
# Same model and calibration as cara_constrained.jl (Toche 2003, exponential utility over c/C, two income states,
# Cobb–Douglas, borrowing limit a ≥ -φĈ), solved in general equilibrium with DynamicDistributions. For each (g, φ):
# r - g, Φ = ρ + g - r, the saving rate, the wealth shares of the bottom 50%, top 10% and top 1%, the Gini of wealth,
# the marginal propensity to consume out of wealth at the 99th and 99.9th percentiles (slope of c in a, weighted by
# the income-state mix there), and checks: the largest c/Ĉ among populated states against the cap implied by the
# floor on the marginal value of wealth, the gap of the outer loop on Ĉ, the mass at the top of the grid.
# In the closed form (no limit) the marginal propensity to consume equals r - g exactly.
# Usage: julia --project=.. cara_wealth_distribution.jl [amax] [na] [phi list, e.g. 0,5]
# Writes out/data/cara_wealth_distribution_<amax>_na<na>_phi<list>.csv.
using DynamicDistributions, Printf, Logging
const DD = DynamicDistributions
global_logger(ConsoleLogger(stderr, Logging.Error))
struct RelativeCARA <: DD.AbstractUtility; ηc::Float64; Ĉ::Float64; end   # u = -exp(-ηc (c - Ĉ))/ηc, ηc = η/Ĉ
# Normalization point: the field Ĉ of RelativeCARA is the consumption at which u' = 1. It is set at CREF times average
# consumption, which rescales utility without changing policies; CREF = 1.5 keeps u' above the floor of 1e-10 that the
# upwind scheme puts on the marginal value of wealth for c/Ĉ up to CREF + log(1e10)/η = 2.65 (with CREF = 1 the cap,
# 2.15, was reached at the very top of the distribution). Values scale by exp(η(CREF - 1)), and so does the HJB
# tolerance (1e-12 in the units of CREF = 1; a larger CREF puts the tolerance below machine precision).
const CREF = 1.5
DD.u(U::RelativeCARA, c) = -exp(-U.ηc*(c - U.Ĉ))/U.ηc
DD.uprime(U::RelativeCARA, c) = exp(-U.ηc*(c - U.Ĉ))
DD.uprime_inv(U::RelativeCARA, x) = U.Ĉ - log(x)/U.ηc
DD.growth_curvature(::RelativeCARA) = 1.0
include(joinpath(@__DIR__, "..", "src", "joneses_model.jl"))           # closed form: initial guess for Ĉ
const ρ, η, ψ, λ, α, δ = 0.05, 20.0, 1/3, 0.10, 1/3, 0.05
const AMAX = length(ARGS) > 0 ? parse(Float64, ARGS[1]) : 80.0
const NA = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 4000
const PHIS = length(ARGS) > 2 ? parse.(Float64, split(ARGS[3], ",")) : [0.0, 5.0]
const GS = length(ARGS) > 3 ? parse.(Float64, split(ARGS[4], ",")) : [0.0, 0.01, 0.02, 0.03, 0.04]

function shares(a, m)
    o = sortperm(a); a, m = a[o], m[o]
    cm = cumsum(m); W = sum(a .* m)
    share_below(p) = (k = searchsortedfirst(cm, p); (sum(a[1:k-1] .* m[1:k-1]) + a[k]*(p - (k > 1 ? cm[k-1] : 0.0)))/W)
    gini = 1 - 2*sum(m .* ((cumsum(a .* m) .- a .* m ./ 2)/W))         # Lorenz-curve formula, works with debts
    (b50=share_below(0.5), t10=1 - share_below(0.9), t1=1 - share_below(0.99), gini=gini)
end

function solve(g, φ; Ĉ0, tol=1e-5, maxit=60)
    Ĉ = Ĉ0; ss = nothing; S = nothing; Cgap = NaN
    for it in 1:maxit
        H = Household(RelativeCARA(η/Ĉ, CREF*Ĉ), ρ)
        proc = TwoStateMarkov(z1=1 - ψ/2, z2=1 + ψ/2, λ12=λ, λ21=λ)
        grid = UniformGrid(amin=-φ*Ĉ, amax=AMAX, na=NA)
        cl = ClosedEconomy(CobbDouglas(α=α, δ=δ, tfp=1.0), :stationary_mean, g)
        rmax = 0.999*(ρ + g)
        sim = Simulation("relative_cara", "relative CARA with a borrowing limit", Model(H, proc, grid, cl),
                         ImplicitHJB(Δ=100.0, maxit=3000, tol=(φ == 0 ? 1e-12 : 1e-10)*exp(η*(CREF - 1))), FixedRowKFE(),
                         BisectionR(rmin=g + 0.002, rmax=rmax, r0=0.5*(g + rmax), tol=1e-5, maxit=80))
        ss = solve_steady_state(sim)
        S = ss.state
        m = reshape(DD.steady_state_mass(ss), S.na, S.nz)
        Cn = sum(ss.c .* m); Cgap = abs(Cn - Ĉ)
        Cgap < tol && break
        Ĉ = 0.5*Ĉ + 0.5*Cn
    end
    m = reshape(DD.steady_state_mass(ss), S.na, S.nz); a = S.a
    sh = shares(repeat(a, S.nz), vec(m))
    # MPC out of wealth at the 99th and 99.9th percentiles of wealth, weighted by the income-state mix there
    ma = vec(sum(m, dims=2)); cma = cumsum(ma)
    function mpc_at(p)
        k = clamp(searchsortedfirst(cma, p), 2, S.na - 1)
        sum(((ss.c[k+1, j] - ss.c[k-1, j])/(a[k+1] - a[k-1]))*m[k, j] for j in 1:S.nz)/sum(m[k, :])
    end
    # largest consumption relative to Ĉ among populated states, against the cap c/Ĉ ≤ 1 + log(1e10)/η implied by the
    # floor of 1e-10 on the marginal value of wealth in the upwind scheme
    pop = m .> 1e-12
    cmax = maximum(ss.c[pop])/Ĉ                                          # Ĉ here is average consumption (loop variable)
    cmax_grid = maximum(ss.c)/Ĉ                                          # over the whole grid (forward differences reach the top)
    (r=ss.prices.r, Φ=ρ + g - ss.prices.r, s=(δ + g)*ss.K/ss.K^α, mpc99=mpc_at(0.99), mpc999=mpc_at(0.999),
     cmax=cmax, cmax_grid=cmax_grid, Cgap=Cgap, mass_top=sum(m[end, :]), mass_lim=sum(m[1, :]),
     conv=ss.converged, sh...)
end

mkpath(joinpath(@__DIR__, "out"))                                      # logs and text reports
mkpath(joinpath(@__DIR__, "out", "data"))                              # produced data
open(joinpath(@__DIR__, "out", "data", @sprintf("cara_wealth_distribution_%d_na%d_phi%s.csv", round(Int, AMAX), NA, join(string.(round.(Int, PHIS)), "-"))), "w") do io
    println(io, "g,phi,amax,na,r,r_minus_g,Phi,saving_rate,mpc_p99,mpc_p999,bottom50,top10,top1,gini,c_over_C_max,c_over_C_max_grid,c_cap,C_gap,mass_at_limit,mass_top,converged")
    for φ in PHIS, g in GS
        b = bgp_closed(Params(g=g))
        t = @elapsed res = try solve(g, φ; Ĉ0=b.c) catch e; println("FAILED g=$g φ=$φ: ", sprint(showerror, e)[1:min(end,300)]); nothing end
        res === nothing && continue
        @printf(io, "%.3f,%.1f,%.0f,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.5f,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f,%.2e,%.5f,%.2e,%s\n", g, φ, AMAX, NA,
                res.r, res.r - g, res.Φ, res.s, res.mpc99, res.mpc999, res.b50, res.t10, res.t1, res.gini,
                res.cmax, res.cmax_grid, CREF + log(1e10)/η, res.Cgap, res.mass_lim, res.mass_top, res.conv)
        @printf("g=%.2f φ=%.0f r-g=%.4f Φ=%.4f mpc99=%.4f mpc999=%.4f b50=%.3f t10=%.3f t1=%.4f gini=%.3f cmax/C=%.3f Cgap=%.1e top-mass %.1e conv %s (%.0fs)\n",
                g, φ, res.r - g, res.Φ, res.mpc99, res.mpc999, res.b50, res.t10, res.t1, res.gini, res.cmax, res.Cgap, res.mass_top, res.conv, t)
        flush(stdout); flush(io)
    end
end
