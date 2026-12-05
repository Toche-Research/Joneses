# Contribution of the keeping-up term (iv) of the Euler equation to the transitions of crra_transition.jl: the same
# experiments with the utility weight ω_t frozen at one (households ignore the movement of average consumption relative
# to trend; the steady states are unchanged).
# Usage: julia --project=.. crra_transition_keepingup.jl [na] [cases] [experiments], e.g. 4000 4:1 lp
# (short separate runs). Writes out/data/transitions/keepingup_na<na>[_<cases>_<experiments>].csv (annual averages of s - s0,
# years 0..30, percentage points).
include(joinpath(@__DIR__, "crra_transition.jl"))
global_logger(ConsoleLogger(stderr, Logging.Warn))
na = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 4000
gLP = lp_growth_path()
cases = length(ARGS) > 1 ? [Tuple(parse.(Float64, split(c, ":"))) for c in split(ARGS[2], ",")] : [(2.0, 1.0), (4.0, 1.0), (2.0, 0.5), (4.0, 0.5)]
exps = length(ARGS) > 2 ? split(ARGS[3], ",") : ["lp", "permanent"]
suffix = length(ARGS) > 1 ? "_" * replace(ARGS[2], ":" => "-", "," => "_") * "_" * join(exps, "_") : ""
dat = joinpath(@__DIR__, "out", "data", "transitions"); mkpath(dat)   # produced data (logs stay in out/transitions/)
io = open(joinpath(dat, "keepingup_na$(na)$(suffix).csv"), "w")
println(io, "experiment,gamma,theta,keepingup,h,ds_pp,gap")
for (γ, θ) in cases
    ss2 = steady(γ, θ, 0.02, "moll"; na=na); ss3 = "permanent" in exps ? steady(γ, θ, 0.03, "moll"; na=na) : ss2
    for (ex, gfun, ssT) in (("lp", gLP, ss2), ("permanent", t -> 0.03, ss3))
        ex in exps || continue
        J = jacobians(ssT, 800, 0.25)
        for ku in (true, false)
            tr = transition(ss2, ssT, gfun; T=200.0, dt=0.25, J=J, keepingup=ku, verbose=false)
            sa = annual(tr, tr.s; H=30)
            for h in 0:30; @printf(io, "%s,%.1f,%.1f,%s,%d,%.6f,%.1e\n", ex, γ, θ, ku, h, 100*(sa[h+1] - ss2.s), tr.gap); end
            flush(io)
            @printf("%s γ=%.0f θ=%.1f keeping up=%s (gap %.1e): %s\n", ex, γ, θ, ku, tr.gap, join([@sprintf("%.3f", 100*(x - ss2.s)) for x in sa[1:11]], " ")); flush(stdout)
        end
    end
end
close(io)
