# Check of the first-order approximation used for the local projections on model data (make_transition_lp.py): the
# nonlinear perfect-foresight transition after news of a permanent jump in the level of technology (sz points, on the
# first time step, at the start of year 0) against the linear response of crra_transition_linear.jl, annual averages of
# the saving rate in years 0..10, per point of news. Usage: julia --project=.. crra_transition_newscheck.jl [cases]
# Writes out/data/linear/check_news_nonlinear.csv.
include(joinpath(@__DIR__, "crra_transition.jl"))
global_logger(ConsoleLogger(stderr, Logging.Warn))
cases = length(ARGS) > 0 ? [Tuple(parse.(Float64, split(c, ":"))) for c in split(ARGS[1], ",")] : [(2.0, 1.0), (4.0, 1.0)]
dt, T = 0.0625, 100.0; nt = round(Int, T/dt); t = collect(0:nt-1) .* dt; spy = round(Int, 1/dt)
annual(x) = [sum(x[(h*spy+1):((h+1)*spy)])/spy for h in 0:10]
dat = joinpath(@__DIR__, "out", "data", "linear"); mkpath(dat)        # produced data (logs stay in out/linear/)
out = joinpath(dat, "check_news_nonlinear.csv")
isfile(out) || open(io -> println(io, "gamma,theta,size,h,nonlinear,linear,gap"), out, "w")
for (γ, θ) in cases
    t0 = time()
    ss = steady(γ, θ, 0.02, "moll"; na=4000)
    J = jacobians(ss, nt, dt; inputs=(:r, :w, :ω, :ρh, :g))
    Fac = lu(residual_jacobian(J, ss, nt, dt))
    dg = zeros(nt, 1); dg[1, 1] = 0.01/dt                      # one-point level jump on the first step
    lK, lC = linear_irf(ss, J, Fac, dg)
    lin = annual(vec(100 .* (-lC ./ ss.Y .+ (ss.C/ss.Y) .* TECH.α .* lK ./ ss.K)))
    for sz in (1.0, 3.0)
        gfun(x) = x < dt - 1e-12 ? 0.02 + sz*0.01/dt : 0.02
        tr = transition(ss, ss, gfun; T=T, dt=dt, J=J, verbose=false)
        nl = annual(100 .* (tr.s .- ss.s)) ./ sz
        open(out, "a") do io
            for h in 0:10; @printf(io, "%g,%g,%g,%d,%.6f,%.6f,%.2e\n", γ, θ, sz, h, nl[h+1], lin[h+1], tr.gap); end
        end
        @printf("γ=%g θ=%g size %g: max |nonlinear - linear| per point of news, years 0..10 = %.4f (year 0: %.3f vs %.3f; gap %.1e; %.0f s)\n",
                γ, θ, sz, maximum(abs.(nl .- lin)), nl[1], lin[1], tr.gap, time() - t0); flush(stdout)
    end
end
