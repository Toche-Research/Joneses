# First-order (linearized) general-equilibrium responses of the isoelastic economy to news about trend growth, used to
# build model annual data on which the local projections of the paper are run (make_transition_lp.py).
# For each economy (γ, θ), steady state at g = 2% (crra_sweep setup), time step dt and horizon T:
#   - Jacobians of the household block (crra_transition.jl), including the trend-growth input;
#   - responses of K̂ and Ĉ to a unit-level impulse of trend growth at each fine time step m (∫ dg dt = 0.01 over step m),
#     news arriving at t_m, with and without the keeping-up term (weight on average consumption frozen);
#   - the paths, on the fine time grid, of the log GDP deviation x = log A + α dK̂/K̂ (A: cumulated trend-growth
#     deviation) and of the national saving rate s = 1 - Ĉ/Ŷ, ds = -dĈ/Ŷ + (Ĉ/Ŷ) α dK̂/K̂, in points per one-point level
#     impulse. Column m is the response to news at t = 0 of an impulse at t_m (anticipated); the response to news
#     arriving at t_k is the response to news at 0 shifted by k steps (time invariance of the linearized economy).
# Check (dt = 0.25, T = 200): the linear response to the path of crra_transition.jl experiment (b) against its nonlinear
# solution. Usage: julia --project=.. crra_transition_linear.jl [dt] [T] [cases] [na]
# Writes out/linear/F_<γ>-<θ>_dt<dt>_T<T>_<ku|noku>_{x,s}_<nt>x<Mmax>.bin (raw Float64, column-major).
include(joinpath(@__DIR__, "crra_transition.jl"))
global_logger(ConsoleLogger(stderr, Logging.Warn))
dt = length(ARGS) > 0 ? parse(Float64, ARGS[1]) : 0.0625
T = length(ARGS) > 1 ? parse(Float64, ARGS[2]) : 100.0
cases = length(ARGS) > 2 && ARGS[3] != "all" ? [Tuple(parse.(Float64, split(c, ":"))) for c in split(ARGS[3], ",")] :
        [(γ, θ) for γ in (2.0, 4.0) for θ in (0.0, 0.5, 1.0)]
na = length(ARGS) > 3 ? parse(Int, ARGS[4]) : 4000
nt = round(Int, T/dt); t = collect(0:nt-1) .* dt
Mmax = round(Int, min(25.0, T/4)/dt)          # impulses during the first 25 years
H = round(Int, T - min(25.0, T/4) - 15)        # years kept after the impulse window
out = joinpath(@__DIR__, "out", "linear"); mkpath(out)                          # logs and the .bin intermediates
dat = joinpath(@__DIR__, "out", "data", "linear"); mkpath(dat)                  # produced data
α = TECH.α
"""Annual averages (years 0..H) of each column of the fine-grid path X (nt × m)."""
annualize(X) = vcat([sum(X[(t .>= h - 1e-9) .& (t .< h + 1 - 1e-9), :], dims=1) ./ round(Int, 1/dt) for h in 0:H]...)
for (γ, θ) in cases
    t0 = time()
    ss = steady(γ, θ, 0.02, "moll"; na=na)
    J = jacobians(ss, nt, dt; inputs=(:r, :w, :ω, :ρh, :g))
    tj = time() - t0
    for ku in (true, false)
        (θ == 0 && !ku) && continue                                  # θ = 0: no keeping-up term
        Fac = lu(residual_jacobian(J, ss, nt, dt; keepingup=ku))
        dG = zeros(nt, Mmax); for m in 1:Mmax; dG[m, m] = 0.01/dt; end
        dK, dC = linear_irf(ss, J, Fac, dG)
        logA = vcat(zeros(1, Mmax), cumsum(dG .* dt, dims=1)[1:end-1, :])
        x = logA .+ α .* dK ./ ss.K
        ds = -dC ./ ss.Y .+ (ss.C/ss.Y) .* α .* dK ./ ss.K
        # fine-grid responses (rows: time step n; columns: impulse step m, news at t = 0 about the impulse at t_m),
        # log GDP deviation and saving rate deviation in points per one-point level impulse; raw Float64, column-major
        tag = @sprintf("%g-%g_dt%g_T%d_%s", γ, θ, dt, round(Int, T), ku ? "ku" : "noku")
        write(joinpath(out, "F_$(tag)_x_$(nt)x$(Mmax).bin"), 100 .* x)
        write(joinpath(out, "F_$(tag)_s_$(nt)x$(Mmax).bin"), 100 .* ds)
        # check against the nonlinear solution of experiment (b) (news at t = 0, g = 2% + 0.01 β_h on [h, h+1))
        if dt == 0.25 && T == 200.0 && ku
            gLP = lp_growth_path(); dg = reshape(gLP.(t) .- 0.02, nt, 1)
            lK, lC = linear_irf(ss, J, Fac, dg)
            lds = -lC ./ ss.Y .+ (ss.C/ss.Y) .* α .* lK ./ ss.K
            la = vec(annualize(lds))[1:11]
            P = [split(l, ",") for l in readlines(joinpath(@__DIR__, "out", "data", "transitions", "paths_moll_na4000_T200_dt0.25.csv"))[2:end]]
            P = vcat(P, [split(l, ",") for l in readlines(joinpath(@__DIR__, "out", "data", "transitions", "paths_moll_na4000_T200_dt0.25_4-1.csv"))[2:end]])
            rows = [p for p in P if p[1] == "lp" && parse(Float64, p[2]) == γ && parse(Float64, p[3]) == θ]
            sn = [parse(Float64, p[10]) for p in rows]; tn = [parse(Float64, p[4]) for p in rows]
            na_ = [sum(sn[(tn .>= h - 1e-9) .& (tn .< h + 1 - 1e-9)])/4 - ss.s for h in 0:10]
            @printf("  check γ=%g θ=%g: max |linear - nonlinear| annual saving, years 0..10 = %.4f pp (nonlinear year 0 %.3f, linear %.3f)\n",
                    γ, θ, 100*maximum(abs.(la .- na_)), 100*na_[1], 100*la[1])
            open(joinpath(dat, "check_linear_vs_nonlinear.csv"), "a") do io
                @printf(io, "%g,%g,%.6f,%.6f,%.6f\n", γ, θ, 100*maximum(abs.(la .- na_)), 100*na_[1], 100*la[1])
            end
        end
    end
    @printf("γ=%g θ=%g dt=%g T=%g: done in %.0f s (Jacobian %.0f s)\n", γ, θ, dt, T, time() - t0, tj); flush(stdout)
end
