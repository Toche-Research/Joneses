# First-order responses of the isoelastic economy to news about TREND GROWTH, the component the model panels of the
# paper leave out. Companion of crra_transition_linear.jl (news about the level of technology) and of
# crra_transition_reference_linear.jl (the same with a reference stock); it changes neither of them and reuses their
# functions (steady, jacobians, residual_jacobian, linear_irf, residual_jacobian_ref, linear_irf_ref).
#
# The shock. News at t = 0 that trend growth is higher by one percentage point and that the deviation decays at the
# rate λ: g_t - g* = 0.01 exp(-λ t). Its effect on the level of technology is 0.01 (1 - exp(-λ t))/λ, so λ indexes the
# persistence of the shock, from a near-permanent rise in trend growth (λ = 0.03, half-life 23 years) to a burst of
# growth that is close to a level jump (λ = 2, half-life four months). The linearized economy is time invariant, so
# the response to news arriving at t_k is the response below shifted by k steps, exactly as for the level news.
# make_trend_lp.py combines these responses with the level-news responses on disk and fits the weight and the
# persistence of the trend component to the data's projection of growth on its own shock.
#
# For each economy (γ, θ): the steady state at g = 2% (crra_sweep setup) and the Jacobians of the household block,
# computed once; for each λ on the grid and for each reference speed ν in `nus` (ν = Inf: the reference is current
# average consumption, the paper's baseline), the first-order paths of K̂ and Ĉ, and from them, on the fine time grid,
# the log GDP deviation x = log A + α dK̂/K̂ and the national saving rate deviation ds = -dĈ/Ŷ + (Ĉ/Ŷ) α dK̂/K̂, in points
# per one-point initial rise in trend growth. For ν = Inf and θ > 0 the economy with term (iv) switched off is also
# written ("noku"), as for Figure 3.
#
# The responses are computed "from and back to" the steady state (linear_irf), so the shock must have died out well
# before the horizon: with T = 200 and λ ≥ 0.03, exp(-λT) ≤ 0.25%. A truly permanent rise in trend growth is the
# nonlinear experiment of crra_transition.jl (Table H.1 of the working paper, panel B) and is used here only as a check: the year-0 change in
# the saving rate for λ = 0.03 is printed beside it.
#
# Usage: julia --project=.. crra_transition_trend_linear.jl [dt] [T] [cases] [nus] [lams] [na]
#   defaults: dt = 0.0625, T = 200, cases = all six (γ ∈ {2, 4}, θ ∈ {0, 1/2, 1}), nus = Inf (and, for θ = 1, the
#   speeds of Figure 4(c), see below), lams = 0.03,0.05,0.07,0.1,0.15,0.2,0.3,0.5,1,2, na = 4000.
#   cases: "all" or a comma list such as "2:1,4:1"; nus: "default" or a comma list such as "Inf,0.005,0.001".
# Writes out/linear/F_trend_<γ>-<θ>_nu<ν>_dt<dt>_T<T>_<ku|noku>_{x,s}_<nt>x<nλ>.bin (raw Float64, column-major,
# column j = λ_j) and out/data/linear/trend_lambdas.csv (the λ grid), and prints the checks.
# Memory: with dt = 1/16 and T = 200 (nt = 3200) the Jacobians take about 1 GB and the LU factor about 0.4 GB per
# economy, and memory is not returned between economies: on a machine with 8 GB, run one case per process (the cases
# argument), as the published run did.
include(joinpath(@__DIR__, "crra_transition_reference.jl"))
global_logger(ConsoleLogger(stderr, Logging.Warn))
dt = length(ARGS) > 0 ? parse(Float64, ARGS[1]) : 0.0625
T = length(ARGS) > 1 ? parse(Float64, ARGS[2]) : 200.0
cases = length(ARGS) > 2 && ARGS[3] != "all" ? [Tuple(parse.(Float64, split(c, ":"))) for c in split(ARGS[3], ",")] :
        [(γ, θ) for γ in (2.0, 4.0) for θ in (0.0, 0.5, 1.0)]
NUS_REF = [Inf, 3.0, 1.0, 0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.035, 0.025, 0.015, 0.01, 0.005, 0.002, 0.001]   # reference_fits.csv
nus_arg = length(ARGS) > 3 && ARGS[4] != "default" ? parse.(Float64, split(ARGS[4], ",")) : nothing
lams = length(ARGS) > 4 ? parse.(Float64, split(ARGS[5], ",")) : [0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0]
na = length(ARGS) > 5 ? parse(Int, ARGS[6]) : 4000
nt = round(Int, T/dt); t = collect(0:nt-1) .* dt; nl = length(lams)
minimum(lams)*T >= 5.0 || @warn "exp(-λ T) is not small for the slowest λ: the shock has not died out by the horizon" minimum(lams) T
out = joinpath(@__DIR__, "out", "linear"); mkpath(out)
dat = joinpath(@__DIR__, "out", "data", "linear"); mkpath(dat)
open(joinpath(dat, "trend_lambdas.csv"), "w") do io
    println(io, "j,lambda,halflife_growth")
    for (j, λ) in enumerate(lams); @printf(io, "%d,%.6g,%.6g\n", j, λ, log(2)/λ); end
end
α = TECH.α
dG = zeros(nt, nl); for (j, λ) in enumerate(lams); dG[:, j] .= 0.01 .* exp.(-λ .* t); end
logA = vcat(zeros(1, nl), cumsum(dG .* dt, dims=1)[1:end-1, :])      # same convention as crra_transition_linear.jl
spy = round(Int, 1/dt)
function write_paths(ss, dK, dC, tag)
    x = logA .+ α .* dK ./ ss.K
    ds = -dC ./ ss.Y .+ (ss.C/ss.Y) .* α .* dK ./ ss.K
    write(joinpath(out, "F_trend_$(tag)_x_$(nt)x$(nl).bin"), 100 .* x)
    write(joinpath(out, "F_trend_$(tag)_s_$(nt)x$(nl).bin"), 100 .* ds)
    # year-0 annual-average saving response (news on the first day of year 0), points per point of growth
    100 .* vec(sum(ds[1:spy, :], dims=1)) ./ spy
end
for (γ, θ) in cases
    t0 = time()
    ss = steady(γ, θ, 0.02, "moll"; na=na)
    J = jacobians(ss, nt, dt; inputs=(:r, :w, :ω, :ρh, :g))
    tj = time() - t0
    nus = nus_arg === nothing ? (θ == 1.0 ? NUS_REF : [Inf]) : nus_arg
    for ν in nus
        t1 = time()
        if isinf(ν)
            for ku in (true, false)
                (θ == 0 && !ku) && continue
                Fac = lu(residual_jacobian(J, ss, nt, dt; keepingup=ku))
                dK, dC = linear_irf(ss, J, Fac, dG)
                tag = @sprintf("%g-%g_nuInf_dt%g_T%d_%s", γ, θ, dt, round(Int, T), ku ? "ku" : "noku")
                y0 = write_paths(ss, dK, dC, tag)
                @printf("  γ=%g θ=%g ν=Inf %s: year-0 saving response per point of growth, λ = %s: %s\n", γ, θ,
                        ku ? "ku  " : "noku", join(lams, "/"), join([@sprintf("%.3f", v) for v in y0], " "))
                if ku
                    # check: ν = Inf through the reference functions gives the same paths
                    Fr = lu(residual_jacobian_ref(J, ss, nt, dt, Inf)); rK, rC = linear_irf_ref(ss, J, Fr, dG, Inf, dt)
                    @printf("  check ν=Inf: max |reference − baseline| = %.2e (K), %.2e (C)\n", maximum(abs, rK .- dK), maximum(abs, rC .- dC))
                end
            end
        else
            Fac = lu(residual_jacobian_ref(J, ss, nt, dt, ν))
            dK, dC = linear_irf_ref(ss, J, Fac, dG, ν, dt)
            tag = @sprintf("%g-%g_nu%g_dt%g_T%d_ku", γ, θ, ν, dt, round(Int, T))
            y0 = write_paths(ss, dK, dC, tag)
            @printf("  γ=%g θ=%g ν=%g: year-0 saving response per point of growth, λ = %s: %s (%.0f s)\n", γ, θ, ν,
                    join(lams, "/"), join([@sprintf("%.3f", v) for v in y0], " "), time() - t1)
        end
        flush(stdout); GC.gc()                                     # free the LU factors before the next speed
    end
    @printf("γ=%g θ=%g dt=%g T=%g: done in %.0f s (Jacobian %.0f s). Compare the λ = %g column with the year-0 change of Table H.1 of the working paper, panel B (permanent rise of one point, nonlinear).\n",
            γ, θ, dt, T, time() - t0, tj, minimum(lams)); flush(stdout)
end
