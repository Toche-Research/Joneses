# Convergence in the time step of the two formulations of the keeping-up term (utility weight ω_t, the default, and the
# equivalent time-varying discount rate) in experiment (b) of crra_transition.jl, θ = 1. The two are equivalent in
# continuous time and differ at order Δt. Horizon T = 100 (checked against T = 200 at Δt = 0.25).
# Usage: julia --project=.. crra_transition_dtcheck.jl [na]. Writes out/data/transitions/dtcheck_na<na>.csv.
include(joinpath(@__DIR__, "crra_transition.jl"))
global_logger(ConsoleLogger(stderr, Logging.Warn))
na = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 4000
gLP = lp_growth_path()
dat = joinpath(@__DIR__, "out", "data", "transitions"); mkpath(dat)   # produced data (logs stay in out/transitions/)
io = open(joinpath(dat, "dtcheck_na$(na).csv"), "w")
println(io, "gamma,theta,T,dt,form,h,ds_pp,gap,seconds")
for (γ, θ) in ((4.0, 1.0), (2.0, 1.0))
    ss = steady(γ, θ, 0.02, "moll"; na=na)
    for (T, dt) in ((200.0, 0.25), (100.0, 0.25), (100.0, 0.125), (100.0, 0.0625))
        J = jacobians(ss, round(Int, T/dt), dt)
        for form in (:weight, :discount)
            (T == 200.0 && form == :discount) && continue
            t1 = time()
            tr = transition(ss, ss, gLP; T=T, dt=dt, J=J, form=form, verbose=false)
            sa = annual(tr, tr.s; H=10)
            for h in 0:10; @printf(io, "%.1f,%.1f,%g,%g,%s,%d,%.6f,%.1e,%.0f\n", γ, θ, T, dt, form, h, 100*(sa[h+1] - ss.s), tr.gap, time() - t1); end
            flush(io)
            @printf("γ=%.0f θ=%.1f T=%g dt=%g %-8s (gap %.1e): %s\n", γ, θ, T, dt, form, tr.gap, join([@sprintf("%.3f", 100*(x - ss.s)) for x in sa], " ")); flush(stdout)
        end
        J = nothing; GC.gc()
    end
end
close(io)
